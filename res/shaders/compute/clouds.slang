import cloud_common;

#define CLOUD_QUALITY 2

static const float CLOUD_PI = 3.14159265359;

// Fonction de phase de Henyey-Greenstein (diffusion anisotrope dans les gouttelettes d'eau)
float HenyeyGreenstein(float cosTheta, float g) {
    float g2 = g * g;
    return (1.0 - g2) / (4.0 * CLOUD_PI * pow(max(0.0001, 1.0 + g2 - 2.0 * g * cosTheta), 1.5));
}

// Double lobe Henyey-Greenstein (Sébastien Hillaire - Frostbite SIGGRAPH 2016) :
// combine le fort "silver lining" vers le soleil (g0 > 0) et la rétrodiffusion blanche (g1 < 0)
float dualLobeHG(float cosTheta, float g0, float g1, float w) {
    return lerp(HenyeyGreenstein(cosTheta, g0), HenyeyGreenstein(cosTheta, g1), w);
}

// Raymarching secondaire vers le soleil pour l'épaisseur optique d'auto-ombrage
float sampleSunOpticalDepth(float3 p, float3 sunDir, float time) {
    const float stepOffsets[4] = { 6.0, 18.0, 42.0, 85.0 };
    const float stepWeights[4] = { 8.0, 16.0, 30.0, 46.0 };

    float opticalDepth = 0.0;
    [unroll]
    for (int j = 0; j < 4; ++j) {
        float3 sunSamplePos = p + sunDir * stepOffsets[j];
        opticalDepth += sampleCloudDensity(sunSamplePos, time, true) * stepWeights[j];
    }
    return opticalDepth * 0.11;
}

float4 calculateClouds(float3 rayOrigin, float3 rayDir, float3 sunDir, float3 sunColor, float3 skyHorizonColor, float time, float nightFactor, int mipLevel) {
    if (rayDir.y <= 0.005 || mipLevel > 0) return float4(0.0);

    // Origine bornée sous la couche nuageuse sphérique
    float3 origin = float3(rayOrigin.x, clamp(rayOrigin.y, -50.0, CLOUD_H_MIN - 5.0), rayOrigin.z);

    // Intersection avec la coquille sphérique atmosphérique (rayon fini jusqu'à l'horizon)
    float t_min = max(0.0, intersectCloudSphere(origin, rayDir, CLOUD_H_MIN));
    float t_max = intersectCloudSphere(origin, rayDir, CLOUD_H_MAX);
    if (t_max <= t_min) return float4(0.0);

    float rayLength = t_max - t_min;

    #if CLOUD_QUALITY == 1
        int steps = clamp(int(ceil(rayLength / 22.0)), 20, 36);
    #elif CLOUD_QUALITY == 2
        int steps = clamp(int(ceil(rayLength / 15.0)), 28, 52);
    #else
        int steps = clamp(int(ceil(rayLength / 10.0)), 40, 72);
    #endif

    float stepSize = rayLength / float(steps);

    float3 accumulatedColor = float3(0.0);
    float transmittance = 1.0;

    float cosTheta = dot(rayDir, sunDir);
    float horizonFade = smoothstep(0.005, 0.06, rayDir.y);

    const float extinctionCoeff = 0.16;

    for (int i = 0; i < steps; ++i) {
        if (transmittance < 0.01) break;

        float t = t_min + (float(i) + 0.5) * stepSize;
        float3 p = origin + rayDir * t;

        float density = sampleCloudDensity(p, time, false) * horizonFade;

        if (density > 0.001) {
            float alt = cloudShellAltitude(p);
            float h = saturate((alt - CLOUD_H_MIN) / (CLOUD_H_MAX - CLOUD_H_MIN));

            // 1. Épaisseur optique vers l'astre actif (soleil le jour, lune la nuit)
            float3 activeLightDir = (sunDir.y >= 0.0) ? sunDir : -sunDir;
            float sunOpticalDepth = sampleSunOpticalDepth(p, activeLightDir, time);

            // 2. Effet "Powder Sugar" (Schneider 2015) : donne du relief dans les bourgeonnements denses
            //    tout en préservant l'éclat des bords fins ("silver lining") à contre-jour
            float powder = 1.0 - exp(-density * 22.0);
            float powderTerm = lerp(1.0, saturate(powder * 2.0), saturate(-cosTheta * 0.5 + 0.5));

            // 3. Approximation Multi-Scattering à 3 octaves (Wrenninge / Frostbite 2016)
            float multiScatter = 0.0;
            float a = 1.0;
            float b = 1.0;
            float c = 1.0;
            [unroll]
            for (int ms = 0; ms < 3; ++ms) {
                float phase = dualLobeHG(cosTheta, 0.72 * b, -0.30 * b, 0.35);
                multiScatter += c * exp(-sunOpticalDepth * a) * phase;
                a *= 0.45;
                b *= 0.50;
                c *= 0.55;
            }

            // 4. Éclairage ambiant vertical (ciel bleu au sommet, rebond atmosphérique plus sombre à la base)
            float3 skyAmbientTop = lerp(float3(0.42, 0.58, 0.82), skyHorizonColor, 0.35);
            float3 skyAmbientBottom = float3(0.16, 0.21, 0.30);
            float3 dayAmbient = lerp(skyAmbientBottom, skyAmbientTop, h) * (0.45 + 0.55 * exp(-sunOpticalDepth * 0.35));

            float3 directSun = sunColor * multiScatter * powderTerm * 3.0;
            float3 dayRadiance = directSun + dayAmbient;

            // Éclairage nocturne (clair de lune + ciel étoilé)
            float moonCosTheta = dot(rayDir, -sunDir);
            float moonPhase = dualLobeHG(moonCosTheta, 0.60, -0.25, 0.65);
            float3 nightRadiance = float3(0.012, 0.020, 0.042) * lerp(0.5, 1.2, h)
                                 + float3(0.18, 0.22, 0.35) * moonPhase * exp(-sunOpticalDepth * 0.6);

            float3 stepRadiance = lerp(dayRadiance, nightRadiance, nightFactor);

            // 5. Perspective aérienne atmosphérique sur les nuages lointains vers l'horizon
            float aerialPerspective = 1.0 - exp(-t * 0.00045);
            float3 hazeColor = lerp(skyHorizonColor, float3(0.004, 0.008, 0.018), nightFactor);
            stepRadiance = lerp(stepRadiance, hazeColor, aerialPerspective * 0.75);

            // 6. Intégration analytique exacte de Beer-Lambert sur le segment (Hillaire 2016)
            float sigmaE = density * extinctionCoeff;
            float stepTransmittance = exp(-sigmaE * stepSize);
            float3 stepIntegral = stepRadiance * (1.0 - stepTransmittance);

            accumulatedColor += transmittance * stepIntegral;
            transmittance *= stepTransmittance;
        }
    }

    return float4(accumulatedColor, 1.0 - transmittance);
}
