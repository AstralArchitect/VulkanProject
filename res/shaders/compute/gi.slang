#include "../rt_common.slang"
#include "NRD.hlsli"

[vk::binding(0, 2)] Texture2D<float> inDepth;
[vk::binding(1, 2)] Texture2D<float4> inNormal;
[vk::binding(2, 2)] Texture2D<float4> inRoughness;
[vk::binding(3, 2)] RWTexture2D<float4> outRawDiffuseGI;
[vk::binding(4, 2)] RWTexture2D<float> outViewZ;
[vk::binding(5, 2)] RWTexture2D<float4> outNormalRoughness;
[vk::binding(6, 2)] Texture2D<float4> inDirectColor;
[vk::binding(7, 2)] RWTexture2D<float> outShadowPenumbra;
[vk::binding(8, 2)] RWTexture2D<float4> outShadowTranslucency;

static const float rtaoMaxDist = 50.0;
static const float SHADOW_EPSILON = 0.001;

float3 calculate_gi(float3 P, float3 N, inout uint seed, out float hitDist) {
    float3 T, B;
    getTangentSpace(N, T, B);

    float2 u = float2(next_rand(seed), next_rand(seed));
    float3 localDir = sampleCosineHemisphere(u);
    float3 dir = normalize(orient_to_world(localDir, N, T, B));

    float distToCam = length(camera.camPos.xyz - P);
    float bias = clamp(distToCam * 0.0001, 0.002, 0.02);

    RayDesc ray;
    ray.Origin = P + N * bias;
    ray.Direction = dir;
    ray.TMin = 0.0001;
    ray.TMax = rtaoMaxDist;

    let rayFlags = RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_FORCE_OPAQUE;
    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_FORCE_OPAQUE> rq;

    rq.TraceRayInline(accelerationStructure, rayFlags, 0xFF, ray);

    while (rq.Proceed()) {}

    float3 resultRadiance;
    if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        uint instanceID = rq.CommittedRayInstanceCustomIndex() + rq.CommittedGeometryIndex();
        uint primIndex = rq.CommittedPrimitiveIndex();
        float2 bary = rq.CommittedTriangleBarycentrics();

        hitDist = rq.CommittedRayT();
        float3 hitPos = ray.Origin + hitDist * ray.Direction;

        InstanceData inst = instanceDataBuffer[instanceID];
        float2 uv = ((inst.activeAttributes & (1u | 8u)) != 0u)
            ? intersection_uv(instanceID, primIndex, bary)
            : float2(0.0);

        float3 hitAlbedo;
        if ((inst.activeAttributes & 1u) != 0u) {
            hitAlbedo = globalTextures[inst.materialID].SampleLevel(uv, 3.0).rgb;
        } else {
            hitAlbedo = inst.baseColor.rgb;
        }

        if ((inst.activeAttributes & 4u) != 0u) {
            float3 hitNg;
            float3 hitN = intersection_shading_normal(instanceID, primIndex, bary, rq.CommittedObjectToWorld3x4(), uv, 2.0, hitNg);
            if (dot(hitNg, ray.Direction) > 0.0) {
                hitNg = -hitNg;
                hitN = -hitN;
            }
            resultRadiance = shadeReflectionHit(hitPos, hitN, hitNg, hitAlbedo, inst.metallic, inst.emissiveColor.rgb);
        } else {
            resultRadiance = hitAlbedo + inst.emissiveColor.rgb;
        }
    } else {
        hitDist = NRD_FP16_MAX;
        uint skyW, skyH, skyMips;
        prefilteredSkyMap.GetDimensions(0u, skyW, skyH, skyMips);
        float skyMip = min(2.0, float(max(int(skyMips) - 1, 0)));
        resultRadiance = prefilteredSkyMap.SampleLevel(dir, skyMip).rgb;
    }

    // Anti-firefly (strict sur la GI diffuse 1 spp, y compris près du disque solaire HDR)
    float max_radiance = 10.0;
    float lum = dot(resultRadiance, float3(0.2126, 0.7152, 0.0722));
    if (lum > max_radiance) {
        resultRadiance *= max_radiance / max(lum, 0.001);
    }

    return resultRadiance;
}

void tracePrimarySunShadow(float3 P, float3 N, float3 L, float coneAngle, inout uint seed, out float distToOccluder, out float3 transmissionColor) {
    // Règle NRD SIGMA : NoL <= 0 => distanceToOccluder = 0
    if (dot(N, L) <= 0.001) {
        distToOccluder = 0.0;
        transmissionColor = float3(0.0);
        return;
    }

    float3 dir = sampleCone(L, coneAngle, seed);
    if (dot(N, dir) <= 0.001) {
        distToOccluder = 0.0;
        transmissionColor = float3(0.0);
        return;
    }

    transmissionColor = float3(1.0);
    distToOccluder = NRD_FP16_MAX;

    float3 currentOrigin = P + N * 0.005;
    float maxDist = 10000.0;
    float accumulatedDist = 0.0;
    bool hitRecorded = false;

    for (int step = 0; step < 8; ++step) {
        RayDesc shadowRay;
        shadowRay.Origin = currentOrigin;
        shadowRay.Direction = dir;
        shadowRay.TMin = (step == 0) ? 0.05 : 0.001;
        shadowRay.TMax = maxDist;

        RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_CULL_BACK_FACING_TRIANGLES> sq;
        let rayFlags = RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_CULL_BACK_FACING_TRIANGLES;

        sq.TraceRayInline(accelerationStructure, rayFlags, 0xFF, shadowRay);
        while (sq.Proceed()) {}

        if (sq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            float hitT = sq.CommittedRayT();
            if (!hitRecorded) {
                distToOccluder = accumulatedDist + hitT;
                hitRecorded = true;
            }

            uint instanceID = sq.CommittedRayInstanceCustomIndex() + sq.CommittedGeometryIndex();
            InstanceData inst = instanceDataBuffer[instanceID];

            transmissionColor *= inst.transmission;
            if (all(transmissionColor < 0.001)) {
                transmissionColor = float3(0.0);
                break;
            }

            float advance = hitT + SHADOW_EPSILON;
            currentOrigin += dir * advance;
            accumulatedDist += advance;
            maxDist -= advance;
            if (maxDist <= SHADOW_EPSILON) {
                break;
            }
        } else {
            break;
        }
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId: SV_DispatchThreadID) {
    uint width, height;
    outRawDiffuseGI.GetDimensions(width, height);
    uint2 pixel = dispatchThreadId.xy;
    if (pixel.x >= width || pixel.y >= height) return;

    float depth = inDepth.Load(int3(pixel, 0)).r;
    if (depth >= 1.0) {
        outViewZ[pixel] = NRD_INF;
        outNormalRoughness[pixel] = float4(0.0, 0.0, 0.0, 0.0);
        outRawDiffuseGI[pixel] = float4(0.0, 0.0, 0.0, 0.0);
        outShadowPenumbra[pixel] = NRD_FP16_MAX;
        outShadowTranslucency[pixel] = float4(1.0, 1.0, 1.0, 1.0);
        return;
    }

    float3 P = reconstructWorldPos(int2(pixel), depth, uint2(width, height));
    float3 N = normalize(inNormal.Load(int3(pixel, 0)).rgb * 2.0 - 1.0);
    float4 roughData = inRoughness.Load(int3(pixel, 0));
    float roughness = roughData.r;
    float isPbr = roughData.a;
    float viewZ = mul(camera.view, float4(P, 1.0)).z;
    outViewZ[pixel] = viewZ;
    outNormalRoughness[pixel] = NRD_FrontEnd_PackNormalAndRoughness(N, roughness, 0.0);

    uint seed = init_rand(pixel.x, pixel.y, camera.frameCounter);

    // 1. GI diffuse (NRD REBLUR_DIFFUSE)
    float3 radiance = float3(0.0);
    float hitDist = NRD_FP16_MAX;
    if (isPbr > 0.5) {
        radiance = calculate_gi(P, N, seed, hitDist);
    }

    // Paramètres par défaut de nrd::ReblurHitDistanceParameters (A=3.0, B=0.1, C=20.0)
    // Pour du diffus, NRD attend roughness = 1.0 dans cette fonction !
    float normHitDist = REBLUR_FrontEnd_GetNormHitDist(hitDist, viewZ, float3(3.0, 0.1, 20.0), 1.0);
    outRawDiffuseGI[pixel] = REBLUR_FrontEnd_PackRadianceAndNormHitDist(radiance, normHitDist, true);

    // 2. Ombres de la lumière directionnelle principale (Soleil / Lune -> NRD SIGMA_SHADOW_TRANSLUCENCY)
    if (camera.lightCount > 0 && lightsBuffer[0].isSun == 1 && isPbr > 0.5) {
        Light primaryLight = lightsBuffer[0];
        float3 L = normalize(primaryLight.posOrDir.xyz);
        float cloudShadow = inDirectColor.Load(int3(pixel, 0)).a;
        float coneAngle = lerp(0.20, primaryLight.colorAndRadius.w, cloudShadow);

        float distToOccluder = NRD_FP16_MAX;
        float3 transmissionColor = float3(1.0);
        tracePrimarySunShadow(P, N, L, coneAngle, seed, distToOccluder, transmissionColor);

        float tanHalfAngle = tan(min(coneAngle, 1.5));
        outShadowPenumbra[pixel] = SIGMA_FrontEnd_PackPenumbra(distToOccluder, tanHalfAngle);
        outShadowTranslucency[pixel] = SIGMA_FrontEnd_PackTranslucency(distToOccluder, transmissionColor);
    } else {
        outShadowPenumbra[pixel] = NRD_FP16_MAX;
        outShadowTranslucency[pixel] = float4(1.0, 1.0, 1.0, 1.0);
    }
}
