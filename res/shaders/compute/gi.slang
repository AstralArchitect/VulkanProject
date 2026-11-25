#include "../rt_common.slang"
#include "NRD.hlsli"

[vk::binding(0, 2)] Texture2D<float> inDepth;
[vk::binding(1, 2)] Texture2D<float4> inNormal;
[vk::binding(2, 2)] Texture2D<float4> inRoughness;
[vk::binding(3, 2)] RWTexture2D<float4> outRawDiffuseGI;
[vk::binding(4, 2)] RWTexture2D<float> outViewZ;
[vk::binding(5, 2)] RWTexture2D<float4> outNormalRoughness;

static const float rtaoMaxDist = 50.0;

float3 calculate_gi(float3 P, float3 N, inout uint seed, out float hitDist) {
    float3 T, B;
    getTangentSpace(N, T, B);

    float2 u = float2(next_rand(seed), next_rand(seed));
    float3 localDir = sampleCosineHemisphere(u);
    float3 dir = normalize(orient_to_world(localDir, N, T, B));

    RayDesc ray;
    ray.Origin = P + N * 0.05;
    ray.Direction = dir;
    ray.TMin = 0.01;
    ray.TMax = rtaoMaxDist;

    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_CULL_BACK_FACING_TRIANGLES> rq;
    let rayFlags = RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_CULL_BACK_FACING_TRIANGLES;

    rq.TraceRayInline(accelerationStructure, rayFlags, 0xFF, ray);

    while (rq.Proceed()) {}

    if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        uint instanceID = rq.CommittedRayInstanceCustomIndex() + rq.CommittedGeometryIndex();
        uint primIndex = rq.CommittedPrimitiveIndex();
        float2 bary = rq.CommittedTriangleBarycentrics();

        hitDist = rq.CommittedRayT();
        float3 hitPos = ray.Origin + hitDist * ray.Direction;

        InstanceData inst = instanceDataBuffer[instanceID];

        float3 hitAlbedo;
        if ((inst.activeAttributes & 1u) != 0u) {
            float2 uv = intersection_uv(instanceID, primIndex, bary);
            // Passe le mip à 3.0 ou 4.0 si tes textures ont des mipmaps (meilleur cache + moins de bruit)
            hitAlbedo = globalTextures[inst.materialID].SampleLevel(uv, 0).rgb;
        } else {
            hitAlbedo = inst.baseColor.rgb;
        }

        float3 hitColor;
        if ((inst.activeAttributes & 4u) != 0u) {
            float3 hitN = intersection_normal(instanceID, primIndex, bary);
            if (dot(hitN, ray.Direction) > 0.0) {
                hitN = -hitN;
            }
            hitColor = shadeReflectionHit(hitPos, hitN, hitAlbedo, inst.metallic, inst.emissiveColor.rgb);
        } else {
            hitColor = hitAlbedo + inst.emissiveColor.rgb;
        }

        // Anti-firefly (plus strict que sur les reflets car la GI diffuse à 1 spp est très sensible)
        float max_radiance = 10.0;
        float lum = dot(hitColor, float3(0.2126, 0.7152, 0.0722));
        if (lum > max_radiance) {
            hitColor *= max_radiance / max(lum, 0.001);
        }

        return hitColor;
    }

    hitDist = NRD_FP16_MAX;
    return prefilteredSkyMap.SampleLevel(dir, 5.0).rgb;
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
        return;
    }

    float3 P = reconstructWorldPos(int2(pixel), depth, uint2(width, height));
    float3 N = normalize(inNormal.Load(int3(pixel, 0)).rgb * 2.0 - 1.0);
    float roughness = inRoughness.Load(int3(pixel, 0)).r;
    float viewZ = mul(camera.view, float4(P, 1.0)).z;
    outViewZ[pixel] = viewZ;
    outNormalRoughness[pixel] = NRD_FrontEnd_PackNormalAndRoughness(N, roughness, 0.0);

    float3 radiance = float3(0.0);
    float hitDist = NRD_FP16_MAX;
    if (camera.enableRtao != 0) {
        uint seed = init_rand(pixel.x, pixel.y, camera.frameCounter);
        radiance = calculate_gi(P, N, seed, hitDist);
    }

    // Paramètres par défaut de nrd::ReblurHitDistanceParameters (A=3.0, B=0.1, C=20.0)
    // Pour du diffus, NRD attend roughness = 1.0 dans cette fonction !
    float normHitDist = REBLUR_FrontEnd_GetNormHitDist(hitDist, viewZ, float3(3.0, 0.1, 20.0), 1.0);
    outRawDiffuseGI[pixel] = REBLUR_FrontEnd_PackRadianceAndNormHitDist(radiance, normHitDist, true);
}