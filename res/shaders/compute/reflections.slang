struct CameraUBO {
    float4x4 view;
    float4x4 proj;
    float4x4 prevViewProj;
    float4 camPos;
    float time;
    float4 sunDir;
    float4 sunColor;
    uint enableReflections;
    uint enableRtao;
    uint lightCount;
    uint frameCounter;
    float4x4 invViewProj;
};

struct Light {
    float4 posOrDir;
    float4 colorAndRadius;
    uint isSun;
    float range;
    float2 _padding;
};

struct InstanceData {
    float *vertexBuffer;
    uint *indexBuffer;
    float4 baseColor;
    float4 emissiveColor;
    float metallic;
    float roughness;
    float transmission;
    uint materialID;
    uint activeAttributes;
    uint vertexStrideWords;
    uint uvOffsetWords;
    uint normalOffsetWords;
};

// Set 0 : Ressources globales scène (partagées avec pbr.slang)
[vk::binding(0, 0)] ConstantBuffer<CameraUBO> camera;
[vk::binding(1, 0)] RaytracingAccelerationStructure accelerationStructure;
[vk::binding(2, 0)] StructuredBuffer<InstanceData> instanceDataBuffer;
[vk::binding(3, 0)] SamplerCube prefilteredSkyMap;
[vk::binding(4, 0)] StructuredBuffer<Light> lightsBuffer;

// Set 1 : Textures bindless
[vk::binding(1, 1)] Sampler2D globalTextures[100];

// Set 2 : Entrées G-Buffer et sorties Réflexions
[vk::binding(0, 2)] Texture2D<float>  inDepth;
[vk::binding(1, 2)] Texture2D<float4> inAlbedoMetallic;
[vk::binding(2, 2)] Texture2D<float4> inNormalSkyVis;
[vk::binding(3, 2)] Texture2D<float4> inRoughness;
[vk::binding(4, 2)] RWTexture2D<float4> outReflection;
[vk::binding(5, 2)] RWTexture2D<float4> outRayLength;

static const float PI = 3.14159265359;
static const float ROUGHNESS_CUTOFF = 0.72;

uint pcg_hash(uint seed) {
    uint state = seed * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float next_rand(inout uint seed) {
    seed = pcg_hash(seed);
    return float(seed) / 4294967296.0;
}

uint init_rand(uint x, uint y, uint frameCounter) {
    uint seed = x + y * 1973u + frameCounter * 9277u;
    seed = (seed ^ 61u) ^ (seed >> 16u);
    seed *= 9u;
    seed = seed ^ (seed >> 4u);
    seed *= 0x27d4eb2du;
    seed = seed ^ (seed >> 15u);
    return seed;
}

float3 fresnelSchlickRoughness(float cosTheta, float3 F0, float roughness) {
    return F0 + (max(float3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

void getTangentSpace(float3 N, out float3 T, out float3 B) {
    float3 up = abs(N.z) < 0.999 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    T = normalize(cross(up, N));
    B = cross(N, T);
}

float3 orient_to_world(float3 H_local, float3 N, float3 T, float3 B) {
    return H_local.x * T + H_local.y * B + H_local.z * N;
}

float3 ImportanceSampleGGX(float2 Xi, float roughness) {
    float alpha = roughness * roughness;
    float alpha2 = alpha * alpha;
    float phi = 2.0 * PI * Xi.x;
    float cosTheta = sqrt(max((1.0 - Xi.y) / (1.0 + (alpha2 - 1.0) * Xi.y), 0.0));
    float sinTheta = sqrt(max(1.0 - cosTheta * cosTheta, 0.0));
    return float3(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta);
}

float2 intersection_uv(uint instanceID, uint primIndex, float2 barycentric) {
    InstanceData inst = instanceDataBuffer[instanceID];
    uint i0 = inst.indexBuffer[primIndex * 3 + 0];
    uint i1 = inst.indexBuffer[primIndex * 3 + 1];
    uint i2 = inst.indexBuffer[primIndex * 3 + 2];

    uint base0 = i0 * inst.vertexStrideWords + inst.uvOffsetWords;
    uint base1 = i1 * inst.vertexStrideWords + inst.uvOffsetWords;
    uint base2 = i2 * inst.vertexStrideWords + inst.uvOffsetWords;

    float2 uv0 = float2(inst.vertexBuffer[base0], inst.vertexBuffer[base0 + 1]);
    float2 uv1 = float2(inst.vertexBuffer[base1], inst.vertexBuffer[base1 + 1]);
    float2 uv2 = float2(inst.vertexBuffer[base2], inst.vertexBuffer[base2 + 1]);

    float3 bary = float3(1.0 - barycentric.x - barycentric.y, barycentric.x, barycentric.y);
    return uv0 * bary.x + uv1 * bary.y + uv2 * bary.z;
}

float3 intersection_normal(uint instanceID, uint primIndex, float2 barycentric) {
    InstanceData inst = instanceDataBuffer[instanceID];
    uint i0 = inst.indexBuffer[primIndex * 3 + 0];
    uint i1 = inst.indexBuffer[primIndex * 3 + 1];
    uint i2 = inst.indexBuffer[primIndex * 3 + 2];

    uint base0 = i0 * inst.vertexStrideWords + inst.normalOffsetWords;
    uint base1 = i1 * inst.vertexStrideWords + inst.normalOffsetWords;
    uint base2 = i2 * inst.vertexStrideWords + inst.normalOffsetWords;

    float3 n0 = float3(inst.vertexBuffer[base0], inst.vertexBuffer[base0 + 1], inst.vertexBuffer[base0 + 2]);
    float3 n1 = float3(inst.vertexBuffer[base1], inst.vertexBuffer[base1 + 1], inst.vertexBuffer[base1 + 2]);
    float3 n2 = float3(inst.vertexBuffer[base2], inst.vertexBuffer[base2 + 1], inst.vertexBuffer[base2 + 2]);

    float3 bary = float3(1.0 - barycentric.x - barycentric.y, barycentric.x, barycentric.y);
    return normalize(n0 * bary.x + n1 * bary.y + n2 * bary.z);
}

// Ombre rapide 1-hit pour les surfaces vues dans un reflet (sans boucle multi-rebonds)
float traceSimpleShadow(float3 P, float3 N, float3 L, float maxDist) {
    if (dot(N, L) <= 0.001 || maxDist <= 0.1) return 1.0;

    RayDesc ray;
    ray.Origin = P + N * 0.02;
    ray.Direction = L;
    ray.TMin = 0.05;
    ray.TMax = maxDist;

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> sq;
    sq.TraceRayInline(
        accelerationStructure,
        RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES,
        0xFF,
        ray
    );
    while (sq.Proceed()) {}

    return (sq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 1.0 : 0.0;
}

// Shading allégé au point d'impact du reflet : émissif complet + lumière dominante (1 rayon d'ombre) + ambiant
// (pas de RTAO secondaire, pas de calculateCloudShadow, pas de boucle sur 10 lumières)
float3 shadeReflectionHit(float3 P, float3 N, float3 albedo, float metallic, float3 emissive) {
    int bestIdx = -1;
    float bestScore = 0.0;
    float3 bestL = float3(0.0, 1.0, 0.0);
    float bestAtten = 0.0;
    float bestMaxDist = 10000.0;

    for (uint i = 0; i < camera.lightCount; ++i) {
        Light light = lightsBuffer[i];
        float3 L;
        float atten;
        float maxDist;

        if (light.isSun == 1) {
            L = normalize(light.posOrDir.xyz);
            atten = 1.0;
            maxDist = 10000.0;
        } else {
            float3 toLight = light.posOrDir.xyz - P;
            float dist = length(toLight);
            if (light.range > 0.0 && dist > light.range) continue;
            L = toLight / max(dist, 0.0001);
            float radius = light.colorAndRadius.w;
            atten = 1.0 / max(dist * dist, radius * radius);
            maxDist = dist - radius - 0.02;
        }

        float NdotL = max(dot(N, L), 0.0);
        if (NdotL <= 0.001) continue;

        float score = dot(light.colorAndRadius.rgb, float3(0.2126, 0.7152, 0.0722)) * atten * NdotL;
        if (score > bestScore) {
            bestScore = score;
            bestIdx = int(i);
            bestL = L;
            bestAtten = atten;
            bestMaxDist = maxDist;
        }
    }

    float3 direct = float3(0.0);
    if (bestIdx != -1) {
        Light light = lightsBuffer[bestIdx];
        float occluded = traceSimpleShadow(P, N, bestL, bestMaxDist);
        float NdotL = max(dot(N, bestL), 0.0);
        float3 kD = (1.0 - metallic) * (albedo / PI);
        direct = kD * light.colorAndRadius.rgb * bestAtten * NdotL * (1.0 - occluded);
    }

    float3 irradiance = prefilteredSkyMap.SampleLevel(N, 5.0).rgb;
    float3 ambient = (1.0 - metallic) * albedo * irradiance * 0.5;

    return direct + ambient + emissive;
}

float3 reconstructWorldPos(int2 pixel, float depth, uint2 screenSize) {
    float2 uv = (float2(pixel) + 0.5) / float2(screenSize);
    float2 ndc = uv * 2.0 - 1.0;
    float4 worldPos = mul(camera.invViewProj, float4(ndc, depth, 1.0));
    return worldPos.xyz / worldPos.w;
}

// Exécution en demi-résolution (1 rayon par bloc 2x2 avec cycle temporel sur 4 frames)
// Le denoiser FidelityFX reconstruit la pleine résolution 4K temporellement.
[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID) {
    uint width, height;
    outReflection.GetDimensions(width, height);
    uint2 screenSize = uint2(width, height);

    int2 blockOrigin = int2(dispatchThreadId.xy) * 2;
    if (blockOrigin.x >= int(width) || blockOrigin.y >= int(height)) return;

    // Sous-pixel sélectionné selon la frame (cycle 2x2 : (0,0), (1,0), (0,1), (1,1))
    int2 subOffset = int2(int(camera.frameCounter & 1u), int((camera.frameCounter >> 1u) & 1u));
    int2 samplePixel = min(blockOrigin + subOffset, int2(screenSize) - 1);

    float depth = inDepth.Load(int3(samplePixel, 0)).r;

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

    if (camera.enableReflections != 0 && maxF > 0.005) {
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
                    float3 hitAlbedo;
                    if ((inst.activeAttributes & 1u) != 0u) {
                        float2 uv = intersection_uv(instanceID, primIndex, bary);
                        hitAlbedo = globalTextures[inst.materialID].SampleLevel(uv, 0).rgb;
                    } else {
                        hitAlbedo = inst.baseColor.rgb;
                    }

                    if ((inst.activeAttributes & 4u) != 0u) {
                        float3 hitN = intersection_normal(instanceID, primIndex, bary);
                        sampleColor = shadeReflectionHit(hitPos, hitN, hitAlbedo, inst.metallic, inst.emissiveColor.rgb);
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
