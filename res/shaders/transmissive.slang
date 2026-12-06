#include "compute/cloud_common.slang"
#include "rt_common.slang"

struct VSInput {
    [[vk::location(0)]] float3 inPos;
    [[vk::location(1)]] float3 inNormal;
    [[vk::location(2)]] float2 inTexCoord;
    [[vk::location(5)]] float4 inTangent;
};

struct VSOutput {
    float4 pos : SV_Position;
    float3 fragPos;
    float3 fragNormal;
    float2 fragTexCoord;
    float4 fragTangent;
};

struct ModelPushConstants {
    float4x4 model;
    float4x4 prevModel;
    uint albedoTextureIndex;
    uint rmTextureIndex;
    uint normalTextureIndex;
    float normalScale;
    float4 baseColor;
    float4 emissiveColor; // .rgb = emission, .w = IOR
    float metallicFactor;
    float roughnessFactor;
    float transmissionFactor;
    uint activeAttributes;
};

[vk::push_constant] ModelPushConstants push;

// Set 2 : pyramide gaussienne HDR de l'arrière-plan + viewZ des opaques
[vk::binding(0, 2)] Sampler2D inBackgroundHDR;
[vk::binding(1, 2)] Texture2D<float> inViewZ;

static const float EPSILON = 0.001f;
static const int MAX_ACTIVE_LIGHTS = 10;

[shader("vertex")]
VSOutput vertMain(VSInput input) {
    VSOutput output;

    float4 worldPos = mul(push.model, float4(input.inPos, 1.0));
    float4 viewPos = mul(camera.view, worldPos);
    output.pos = mul(camera.proj, viewPos);

    output.fragPos = worldPos.xyz;

    // Matrice normale exacte (cofacteurs) pour gérer les échelles non uniformes
    float3x3 model3x3 = (float3x3)push.model;
    float det;
    float3x3 normalMat = computeNormalMatrix(model3x3, det);
    float3 transformedN = mul(normalMat, input.inNormal);
    if (det < 0.0) {
        transformedN = -transformedN;
    }
    output.fragNormal = (dot(transformedN, transformedN) > 1e-10)
        ? normalize(transformedN)
        : float3(0.0, 1.0, 0.0);

    float3 transformedT = mul(model3x3, input.inTangent.xyz);
    float tangentSign = (det < 0.0) ? -input.inTangent.w : input.inTangent.w;
    output.fragTangent = (dot(transformedT, transformedT) > 1e-10 && abs(input.inTangent.w) > 0.5)
        ? float4(normalize(transformedT), tangentSign)
        : float4(0.0, 0.0, 0.0, 0.0);

    output.fragTexCoord = input.inTexCoord;

    return output;
}

float3 fresnelSchlick(float cosTheta, float3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

float DistributionGGX(float3 N, float3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float NdotH2 = NdotH * NdotH;
    float denom = (NdotH2 * (a2 - 1.0) + 1.0);
    denom = PI * denom * denom;
    return a2 / max(denom, 0.0001);
}

float GeometrySchlickGGX(float NdotV, float roughness) {
    float r = (roughness + 1.0);
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 0.0001);
}

float GeometrySmith(float3 N, float3 V, float3 L, float roughness) {
    float NdotV = max(dot(N, V), 0.0);
    float NdotL = max(dot(N, L), 0.0);
    return GeometrySchlickGGX(NdotV, roughness) * GeometrySchlickGGX(NdotL, roughness);
}

float calculateCloudShadow(float3 P, float3 sunDir, float time) {
    if (sunDir.y <= 0.01) return 1.0;

    float t0 = intersectCloudSphere(P, sunDir, 125.0);
    float t1 = intersectCloudSphere(P, sunDir, 170.0);
    if (t0 <= 0.0 || t1 <= 0.0) return 1.0;

    float d0 = sampleCloudDensity(P + sunDir * t0, time, true);
    float d1 = sampleCloudDensity(P + sunDir * t1, time, true);

    return exp(-(d0 + d1) * 3.5);
}

float3 shadow_intensity(float3 P, float3 N, float3 lightDir, float maxDist) {
    float3 lightTransmissionColor = float3(1.0);
    float bias = 0.005;
    float3 currentOrigin = P + N * bias;
    float3 dir = normalize(lightDir);

    for (int depth = 0; depth < 8; ++depth) {
        RayDesc shadowRayDesc;
        shadowRayDesc.Origin = currentOrigin;
        shadowRayDesc.Direction = dir;
        shadowRayDesc.TMin = (depth == 0) ? 0.02 : 0.001;
        shadowRayDesc.TMax = maxDist;

        RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_CULL_BACK_FACING_TRIANGLES> sq;
        let rayFlags = RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_CULL_BACK_FACING_TRIANGLES;
        sq.TraceRayInline(accelerationStructure, rayFlags, 0xFF, shadowRayDesc);

        while (sq.Proceed()) {}

        if (sq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            uint instanceID = sq.CommittedRayInstanceCustomIndex() + sq.CommittedGeometryIndex();
            InstanceData inst = instanceDataBuffer[instanceID];

            lightTransmissionColor *= inst.transmission;
            if (all(lightTransmissionColor < 0.001)) {
                lightTransmissionColor = float3(0.0);
                break;
            }

            float hitT = sq.CommittedRayT();
            currentOrigin = currentOrigin + dir * (hitT + EPSILON);
            maxDist -= (hitT + EPSILON);
            if (maxDist <= EPSILON) {
                break;
            }
        } else {
            break;
        }
    }

    return 1.0 - lightTransmissionColor;
}

float3 applyNormalMap(float3 Ng, float4 fragTangent, float3 worldPos, float2 uv, uint normalTexIdx, float normalScale) {
    float3 dp1 = ddx(worldPos);
    float3 dp2 = ddy(worldPos);
    float2 duv1 = ddx(uv);
    float2 duv2 = ddy(uv);

    float3 mapN = globalTextures[normalTexIdx].Sample(uv).xyz * 2.0 - 1.0;
    mapN.xy *= normalScale;
    float mLenSq = dot(mapN, mapN);
    mapN = (mLenSq > 1e-10) ? (mapN * rsqrt(mLenSq)) : float3(0.0, 0.0, 1.0);

    if (dot(fragTangent.xyz, fragTangent.xyz) > 0.25 && abs(fragTangent.w) > 0.5) {
        float3 tOrtho = fragTangent.xyz - dot(fragTangent.xyz, Ng) * Ng;
        if (dot(tOrtho, tOrtho) > 1e-8) {
            float3 T = normalize(tOrtho);
            float3 B = cross(Ng, T) * fragTangent.w;
            float3 mappedN = T * mapN.x + B * mapN.y + Ng * mapN.z;
            if (dot(mappedN, mappedN) > 1e-10) {
                return normalize(mappedN);
            }
        }
    }

    float det = duv1.x * duv2.y - duv1.y * duv2.x;
    if (abs(det) > 1e-8) {
        float invDet = 1.0 / det;
        float3 rawT = (dp1 * duv2.y - dp2 * duv1.y) * invDet;
        float3 rawB = (dp1 * duv2.x - dp2 * duv1.x) * invDet;
        float3 tOrtho = rawT - dot(rawT, Ng) * Ng;
        if (dot(tOrtho, tOrtho) > 1e-8) {
            float3 T = normalize(tOrtho);
            float signB = (dot(cross(Ng, T), rawB) < 0.0) ? -1.0 : 1.0;
            float3 B = cross(Ng, T) * signB;
            float3 mappedN = T * mapN.x + B * mapN.y + Ng * mapN.z;
            if (dot(mappedN, mappedN) > 1e-10) {
                return normalize(mappedN);
            }
        }
    }

    return Ng;
}

void computeDirectTransmissiveLighting(
    float3 P,
    float3 N,
    float3 Ng,
    float3 V,
    float3 albedo,
    float metallic,
    float roughness,
    float transmission,
    float3 F0,
    inout uint seed,
    out float3 outDirectDiffuse,
    out float3 outDirectSpecular)
{
    outDirectDiffuse = float3(0.0);
    outDirectSpecular = float3(0.0);

    int topIdx[MAX_ACTIVE_LIGHTS];
    float topScore[MAX_ACTIVE_LIGHTS];
    float topCloudShadow[MAX_ACTIVE_LIGHTS];
    for (int k = 0; k < MAX_ACTIVE_LIGHTS; ++k) {
        topIdx[k] = -1;
        topScore[k] = -1.0;
        topCloudShadow[k] = 1.0;
    }

    // Inclure i = 0 (soleil principal) car les objets transmissifs ne passent pas par composition.slang
    for (uint i = 0u; i < camera.lightCount; ++i) {
        Light light = lightsBuffer[i];
        float3 L;
        float NdotL;
        float atten = 1.0;
        float cShadow = 1.0;

        if (light.isSun == 1) {
            L = normalize(light.posOrDir.xyz);
            NdotL = max(dot(N, L), 0.0);
            cShadow = (NdotL > 0.001) ? calculateCloudShadow(P, L, camera.time) : 1.0;
            atten = cShadow;
        } else {
            float3 toLight = light.posOrDir.xyz - P;
            float dist = length(toLight);
            if (light.range > 0.0 && dist > light.range) continue;
            L = toLight / max(dist, 0.0001);
            NdotL = max(dot(N, L), 0.0);
            atten = 1.0 / max(dist * dist, light.colorAndRadius.w * light.colorAndRadius.w);
        }

        float score = dot(light.colorAndRadius.rgb, float3(0.2126, 0.7152, 0.0722)) * atten * NdotL;
        if (score > topScore[MAX_ACTIVE_LIGHTS - 1]) {
            int insertPos = MAX_ACTIVE_LIGHTS - 1;
            while (insertPos > 0 && score > topScore[insertPos - 1]) {
                topScore[insertPos] = topScore[insertPos - 1];
                topIdx[insertPos] = topIdx[insertPos - 1];
                topCloudShadow[insertPos] = topCloudShadow[insertPos - 1];
                insertPos--;
            }
            topScore[insertPos] = score;
            topIdx[insertPos] = int(i);
            topCloudShadow[insertPos] = cShadow;
        }
    }

    for (int k = 0; k < MAX_ACTIVE_LIGHTS; ++k) {
        if (topIdx[k] == -1) continue;
        Light light = lightsBuffer[topIdx[k]];

        float3 L;
        float attenuation;
        float coneAngle;
        float maxDist;

        if (light.isSun == 1) {
            L = normalize(light.posOrDir.xyz);
            float cloudShadow = topCloudShadow[k];
            attenuation = cloudShadow;
            coneAngle = lerp(0.20f, light.colorAndRadius.w, cloudShadow);
            maxDist = 10000.0;
        } else {
            float3 toLight = light.posOrDir.xyz - P;
            float dist = length(toLight);
            L = toLight / max(dist, 0.0001);
            float radius = light.colorAndRadius.w;
            attenuation = 1.0 / max(dist * dist, radius * radius);
            coneAngle = (radius > 0.0) ? asin(clamp(radius / max(dist, 0.001), 0.0, 1.0)) : 0.0;
            maxDist = dist - radius - 0.02;
        }

        float3 L_sample = sampleCone(L, coneAngle, seed);
        float3 shadowColor = float3(0.0);
        if (dot(N, L_sample) <= 0.001 || dot(Ng, L_sample) <= 0.001) {
            shadowColor = float3(1.0);
        } else if (maxDist > 0.1) {
            shadowColor = shadow_intensity(P, Ng, L_sample, maxDist);
        }

        float NdotL = max(dot(N, L), 0.0);
        if (any(shadowColor < 0.999999) && NdotL > 0.0 && attenuation > 0.000001) {
            float3 H = normalize(V + L);
            float3 radiance = light.colorAndRadius.rgb * (1.0 - shadowColor) * attenuation;

            float3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
            float NDF = DistributionGGX(N, H, roughness);
            float G = GeometrySmith(N, V, L, roughness);

            float3 specular = (NDF * G * F) / max(4.0 * max(dot(N, V), 0.0) * NdotL, 0.001);
            float3 kD = (float3(1.0) - F) * (1.0 - metallic) * (1.0 - transmission);

            outDirectDiffuse += (kD * albedo / PI) * NdotL * radiance;
            outDirectSpecular += specular * NdotL * radiance;
        }
    }
}

[shader("fragment")]
float4 fragMain(VSOutput vertIn, bool isFrontFace : SV_IsFrontFace) : SV_TARGET0 {
    float3 P = vertIn.fragPos;
    float3 V = normalize(camera.camPos.xyz - P);

    float3 albedo = ((push.activeAttributes & 1u) != 0u)
        ? globalTextures[push.albedoTextureIndex].Sample(vertIn.fragTexCoord).rgb
        : push.baseColor.rgb;

    float metallic = push.metallicFactor;
    float roughness = push.roughnessFactor;
    if ((push.activeAttributes & 2u) != 0u) {
        float3 rmSample = globalTextures[push.rmTextureIndex].Sample(vertIn.fragTexCoord).xyz;
        metallic *= rmSample.z;
        roughness *= rmSample.y;
    }
    metallic = clamp(metallic, 0.0, 1.0);
    roughness = clamp(roughness, 0.02, 1.0);
    float transmission = clamp(push.transmissionFactor, 0.0, 1.0);
    float ior = max(push.emissiveColor.w, 1.0);

    float3 Ng = ((push.activeAttributes & 4u) != 0u)
        ? normalize(vertIn.fragNormal)
        : float3(0.0, 1.0, 0.0);
    if (!isFrontFace) {
        Ng = -Ng;
    }
    float4 tangentForFace = isFrontFace
        ? vertIn.fragTangent
        : float4(vertIn.fragTangent.xyz, -vertIn.fragTangent.w);
    float3 N = ((push.activeAttributes & 4u) != 0u && (push.activeAttributes & 8u) != 0u)
        ? applyNormalMap(Ng, tangentForFace, P, vertIn.fragTexCoord, push.normalTextureIndex, push.normalScale)
        : Ng;

    float NdotV = max(dot(N, V), 0.001);
    float dielectricF0 = pow((ior - 1.0) / (ior + 1.0), 2.0);
    float3 F0 = lerp(float3(dielectricF0), albedo, metallic);
    float3 F = fresnelSchlickRoughness(NdotV, F0, roughness);

    // Réfraction screen-space douce et bornée par la profondeur réelle de l'arrière-plan
    uint bgWidth, bgHeight, bgMips;
    inBackgroundHDR.GetDimensions(0u, bgWidth, bgHeight, bgMips);
    float2 invBgSize = 1.0 / float2(max(bgWidth, 1u), max(bgHeight, 1u));
    float2 screenUV = clamp(vertIn.pos.xy * invBgSize, float2(0.001), float2(0.999));

    uint vzWidth, vzHeight;
    inViewZ.GetDimensions(vzWidth, vzHeight);
    int2 screenVzPixel = clamp(int2(screenUV * float2(vzWidth, vzHeight)), int2(0, 0), int2(int(vzWidth) - 1, int(vzHeight) - 1));
    float screenViewZ = inViewZ.Load(int3(screenVzPixel, 0)).r;
    float fragViewZ = mul(camera.view, float4(P, 1.0)).z;

    float bgDist = (screenViewZ <= 0.0) ? max(0.0, (-screenViewZ) - (-fragViewZ)) : 2.0;
    float effectiveThickness = min(0.05, bgDist * 0.25) * (1.0 - roughness * 0.70);

    float3 R_refract = refract(-V, N, 1.0 / ior);
    float2 refractedUV = screenUV;
    if (dot(R_refract, R_refract) > 0.0001 && effectiveThickness > 0.0001) {
        float3 refractedWorld = P + normalize(R_refract) * effectiveThickness;
        float4 refractedClip = mul(camera.proj, mul(camera.view, float4(refractedWorld, 1.0)));
        if (refractedClip.w > 0.0001) {
            float2 projUV = (refractedClip.xy / refractedClip.w) * 0.5 + 0.5;
            float2 borderDist = min(screenUV, 1.0 - screenUV);
            float edgeFade = smoothstep(0.0, 0.06, min(borderDist.x, borderDist.y));
            refractedUV = lerp(screenUV, projUV, edgeFade);
        }
    }
    refractedUV = clamp(refractedUV, float2(0.001), float2(0.999));

    // Garde anti-fuite douce pour éviter qu'un objet opaque au premier plan soit copié
    int2 vzPixel = clamp(int2(refractedUV * float2(vzWidth, vzHeight)), int2(0, 0), int2(int(vzWidth) - 1, int(vzHeight) - 1));
    float sampleViewZ = inViewZ.Load(int3(vzPixel, 0)).r;
    if (sampleViewZ <= 0.0 && sampleViewZ > fragViewZ + 0.02) {
        float2 midUV = lerp(screenUV, refractedUV, 0.35);
        int2 midPixel = clamp(int2(midUV * float2(vzWidth, vzHeight)), int2(0, 0), int2(int(vzWidth) - 1, int(vzHeight) - 1));
        float midViewZ = inViewZ.Load(int3(midPixel, 0)).r;
        refractedUV = (midViewZ <= 0.0 && midViewZ > fragViewZ + 0.02) ? screenUV : midUV;
    }

    // Flou dépendant de la roughness : pyramide gaussienne + disque de Vogel 12 taps anti-fuite
    float maxMip = float(max(int(bgMips) - 1, 0));
    float blurFactor = pow(roughness, 0.70);
    float lod = clamp(blurFactor * maxMip, 0.0, maxMip);

    float3 bgColor;
    if (roughness <= 0.03) {
        bgColor = inBackgroundHDR.SampleLevel(refractedUV, 0.0).rgb;
    } else {
        float ign = frac(52.9829189 * frac(dot(vertIn.pos.xy, float2(0.06711056, 0.00583715))));
        float baseAngle = ign * 2.0 * PI;
        float aspect = float(max(bgWidth, 1u)) / float(max(bgHeight, 1u));
        float diskRadius = 0.022 * blurFactor;

        float3 accumColor = float3(0.0);
        float weightSum = 0.0;
        const int TAP_COUNT = 12;
        const float GOLDEN_ANGLE = 2.39996323;

        [unroll]
        for (int t = 0; t < TAP_COUNT; ++t) {
            float r = sqrt((float(t) + 0.5) / float(TAP_COUNT)) * diskRadius;
            float theta = baseAngle + float(t) * GOLDEN_ANGLE;
            float2 offset = float2(cos(theta) / aspect, sin(theta)) * r;
            float2 tapUV = clamp(refractedUV + offset, float2(0.001), float2(0.999));

            int2 tapVzPixel = clamp(int2(tapUV * float2(vzWidth, vzHeight)), int2(0, 0), int2(int(vzWidth) - 1, int(vzHeight) - 1));
            float tapViewZ = inViewZ.Load(int3(tapVzPixel, 0)).r;
            if (tapViewZ <= 0.0 && tapViewZ > fragViewZ + 0.02) {
                continue;
            }

            accumColor += inBackgroundHDR.SampleLevel(tapUV, lod).rgb;
            weightSum += 1.0;
        }

        bgColor = (weightSum > 0.0)
            ? (accumColor / weightSum)
            : inBackgroundHDR.SampleLevel(refractedUV, lod).rgb;
    }

    float3 kEnter = (float3(1.0) - F) * (1.0 - metallic);
    float3 kTransmit = kEnter * transmission;
    float3 transmittedColor = bgColor * albedo * kTransmit;

    // Éclairage direct + environnement sur la surface transmissive elle-même
    uint seed = init_rand(uint(vertIn.pos.x), uint(vertIn.pos.y), camera.frameCounter);
    float3 directDiffuse = float3(0.0);
    float3 directSpecular = float3(0.0);
    if ((push.activeAttributes & 4u) != 0u) {
        computeDirectTransmissiveLighting(
            P, N, Ng, V, albedo, metallic, roughness, transmission, F0, seed,
            directDiffuse, directSpecular);
    } else {
        directDiffuse = albedo * (1.0 - transmission);
    }

    uint skyW, skyH, skyMips;
    prefilteredSkyMap.GetDimensions(0u, skyW, skyH, skyMips);
    float skyMaxMip = float(max(int(skyMips) - 1, 0));

    float3 R_refl = reflect(-V, N);
    float3 envSpecular = prefilteredSkyMap.SampleLevel(R_refl, roughness * skyMaxMip).rgb * F;
    float3 envDiffuse = prefilteredSkyMap.SampleLevel(N, skyMaxMip).rgb * albedo * kEnter * (1.0 - transmission) * 0.5;

    float3 finalColor = transmittedColor + directDiffuse + directSpecular + envDiffuse + envSpecular + push.emissiveColor.rgb;
    return float4(finalColor, 1.0);
}
