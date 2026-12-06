#include "../rt_common.slang"

// Set 2 : Entrées G-Buffer et sorties Réflexions
[vk::binding(0, 2)] Texture2D<float>  inDepth;
[vk::binding(1, 2)] Texture2D<float4> inAlbedoMetallic;
[vk::binding(2, 2)] Texture2D<float4> inNormalSkyVis;
[vk::binding(3, 2)] Texture2D<float4> inRoughness;
[vk::binding(4, 2)] RWTexture2D<float4> outReflection;
[vk::binding(5, 2)] RWTexture2D<float4> outRayLength;

static const float ROUGHNESS_CUTOFF = 0.72;

// Exécution en demi-résolution (1 rayon par bloc 2x2 avec cycle temporel sur 4 frames)
// Le denoiser FidelityFX reconstruit la pleine résolution 4K temporellement.
[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID) {
    uint width, height;
    outReflection.GetDimensions(width, height);
    uint2 screenSize = uint2(width, height);

    int2 blockOrigin = int2(0, 0);
    int2 samplePixel = int2(0, 0);
    float depth = 1.0;

    if (camera.fullResReflections != 0) {
        samplePixel = int2(dispatchThreadId.xy);
        if (samplePixel.x >= int(width) || samplePixel.y >= int(height)) return;

        depth = inDepth.Load(int3(samplePixel, 0)).r;
        if (depth >= 1.0) {
            outReflection[samplePixel] = float4(0.0, 0.0, 0.0, 1.0);
            outRayLength[samplePixel] = float4(10000.0, 0.0, 0.0, 0.0);
            return;
        }
    } else {
        blockOrigin = int2(dispatchThreadId.xy) * 2;
        if (blockOrigin.x >= int(width) || blockOrigin.y >= int(height)) return;

        // Sous-pixel sélectionné selon la frame (cycle 2x2 : (0,0), (1,0), (0,1), (1,1))
        int2 subOffset = int2(int(camera.frameCounter & 1u), int((camera.frameCounter >> 1u) & 1u));
        samplePixel = min(blockOrigin + subOffset, int2(screenSize) - 1);

        depth = inDepth.Load(int3(samplePixel, 0)).r;

        // Si le sous-pixel choisi tombe sur le ciel, chercher un pixel géométrique dans le bloc 2x2
        if (depth >= 1.0) {
            bool found = false;
            [unroll]
            for (int dy = 0; dy < 2 && !found; ++dy) {
                [unroll]
                for (int dx = 0; dx < 2 && !found; ++dx) {
                    int2 candidate = min(blockOrigin + int2(dx, dy), int2(screenSize) - 1);
                    float d = inDepth.Load(int3(candidate, 0)).r;
                    if (d < 1.0) {
                        samplePixel = candidate;
                        depth = d;
                        found = true;
                    }
                }
            }
            if (!found) {
                [unroll]
                for (int dy = 0; dy < 2; ++dy) {
                    [unroll]
                    for (int dx = 0; dx < 2; ++dx) {
                        int2 p = blockOrigin + int2(dx, dy);
                        if (p.x < int(width) && p.y < int(height)) {
                            outReflection[p] = float4(0.0, 0.0, 0.0, 1.0);
                            outRayLength[p] = float4(10000.0, 0.0, 0.0, 0.0);
                        }
                    }
                }
                return;
            }
        }
    }

    float4 normalSkyVis = inNormalSkyVis.Load(int3(samplePixel, 0));
    float3 N = normalize(normalSkyVis.xyz * 2.0 - 1.0);
    float skyVisibility = normalSkyVis.w;
    float4 albedoMetallic = inAlbedoMetallic.Load(int3(samplePixel, 0));
    float3 albedo = albedoMetallic.rgb;
    float metallic = albedoMetallic.a;
    float roughness = inRoughness.Load(int3(samplePixel, 0)).r;

    float3 P = reconstructWorldPos(samplePixel, depth, screenSize);
    float3 V = normalize(camera.camPos.xyz - P);

    // Calcul du Fresnel AVANT de lancer un rayon pour pouvoir court-circuiter si négligeable
    float3 F0 = lerp(float3(0.04), albedo, metallic);
    float3 F_env = fresnelSchlickRoughness(max(dot(N, V), 0.0), F0, roughness);
    float maxF = max(F_env.r, max(F_env.g, F_env.b));

    float3 resultRadiance = float3(0.0);
    float outDist = 10000.0;

    if (maxF > 0.005) {
        if (roughness > ROUGHNESS_CUTOFF) {
            // Surface très mate : pas de rayon spéculaire divergent ;
            // repli modulé par skyVisibility pour ne PAS laisser fuiter le ciel en intérieur fermé !
            float3 R_mirror = reflect(-V, N);
            float3 skyFallback = prefilteredSkyMap.SampleLevel(R_mirror, roughness * 5.0).rgb;
            resultRadiance = skyFallback * skyVisibility * F_env;
            outDist = 10000.0;
        } else {
            uint seed = init_rand(uint(samplePixel.x), uint(samplePixel.y), camera.frameCounter);
            float3 T, B;
            getTangentSpace(N, T, B);

            float2 Xi = float2(next_rand(seed), next_rand(seed));
            float3 H_local = ImportanceSampleGGX(Xi, max(roughness, 0.01));
            float3 H = orient_to_world(H_local, N, T, B);
            float3 L = normalize(reflect(-V, H));

            if (dot(N, L) > 0.001) {
                RayDesc ray;
                ray.Origin = P + N * 0.05;
                ray.Direction = L;
                ray.TMin = 0.01;
                ray.TMax = 1e4;

                RayQuery<RAY_FLAG_FORCE_OPAQUE> rq;
                rq.TraceRayInline(accelerationStructure, RAY_FLAG_FORCE_OPAQUE, 0xFF, ray);
                while (rq.Proceed()) {}

                float3 sampleColor = float3(0.0);
                if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
                    uint instanceID = rq.CommittedRayInstanceCustomIndex() + rq.CommittedGeometryIndex();
                    uint primIndex = rq.CommittedPrimitiveIndex();
                    float2 bary = rq.CommittedTriangleBarycentrics();

                    outDist = rq.CommittedRayT();
                    float3 hitPos = ray.Origin + outDist * ray.Direction;

                    InstanceData inst = instanceDataBuffer[instanceID];
                    float2 uv = ((inst.activeAttributes & (1u | 8u)) != 0u)
                        ? intersection_uv(instanceID, primIndex, bary)
                        : float2(0.0);
                    float3 hitAlbedo;
                    if ((inst.activeAttributes & 1u) != 0u) {
                        hitAlbedo = globalTextures[inst.materialID].SampleLevel(uv, 0).rgb;
                    } else {
                        hitAlbedo = inst.baseColor.rgb;
                    }

                    if ((inst.activeAttributes & 4u) != 0u) {
                        float3 hitNg;
                        float3 hitN = intersection_shading_normal(instanceID, primIndex, bary, rq.CommittedObjectToWorld3x4(), uv, 1.0, hitNg);
                        if (dot(hitNg, ray.Direction) > 0.0) {
                            hitNg = -hitNg;
                            hitN = -hitN;
                        }
                        sampleColor = shadeReflectionHit(hitPos, hitN, hitNg, hitAlbedo, inst.metallic, inst.emissiveColor.rgb);
                    } else {
                        sampleColor = hitAlbedo + inst.emissiveColor.rgb;
                    }
                } else {
                    float lod = roughness * 5.0;
                    sampleColor = prefilteredSkyMap.SampleLevel(ray.Direction, lod).rgb;
                    outDist = 10000.0;
                }

                float3 F_hit = fresnelSchlickRoughness(max(dot(H, V), 0.0), F0, roughness);
                resultRadiance = sampleColor * F_hit;

                // Anti-firefly
                float max_radiance = 100.0;
                float lum = dot(resultRadiance, float3(0.2126, 0.7152, 0.0722));
                if (lum > max_radiance) {
                    resultRadiance *= max_radiance / max(lum, 0.001);
                }
            }
        }
    }

    if (camera.fullResReflections != 0) {
        outReflection[samplePixel] = float4(resultRadiance, 1.0);
        outRayLength[samplePixel] = float4(outDist, 0.0, 0.0, 0.0);
    } else {
        // Écriture dans le bloc 2x2 (les pixels de ciel restent à 0)
        [unroll]
        for (int dy = 0; dy < 2; ++dy) {
            [unroll]
            for (int dx = 0; dx < 2; ++dx) {
                int2 p = blockOrigin + int2(dx, dy);
                if (p.x < int(width) && p.y < int(height)) {
                    float d = inDepth.Load(int3(p, 0)).r;
                    if (d < 1.0) {
                        outReflection[p] = float4(resultRadiance, 1.0);
                        outRayLength[p] = float4(outDist, 0.0, 0.0, 0.0);
                    } else {
                        outReflection[p] = float4(0.0, 0.0, 0.0, 1.0);
                        outRayLength[p] = float4(10000.0, 0.0, 0.0, 0.0);
                    }
                }
            }
        }
    }
}
