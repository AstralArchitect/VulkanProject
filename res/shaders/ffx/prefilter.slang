[[vk::binding(0, 0)]] Texture2D<float4> g_InputRadiance; // Current-frame raw specular radiance
[[vk::binding(1, 0)]] Texture2D<float>  g_InputVariance; // Reprojected Variance
[[vk::binding(2, 0)]] Texture2D<float4> g_InputNormal;
[[vk::binding(3, 0)]] Texture2D<float>  g_InputDepth;
[[vk::binding(4, 0)]] Texture2D<float4> g_InputRoughness;

[[vk::binding(5, 0)]] Texture2D<float4> g_InputAverageRadiance;

[[vk::binding(6, 0)]] RWTexture2D<float4> g_OutputRadiance;
[[vk::binding(7, 0)]] RWTexture2D<float>  g_OutputVariance;

[[vk::binding(8, 0)]] SamplerState g_LinearSampler;

struct FFXConstants {
    float4x4 invViewProjection;
    float4x4 projection;
    float4x4 invProjection;
    float4x4 prevViewProjection;
    uint2    renderSize;
    float    temporalStabilityFactor;
    int      maxSamples;
};
[[vk::binding(9, 0)]] ConstantBuffer<FFXConstants> cb;

#define min16float float
#define min16float2 float2
#define min16float3 float3
#define min16float4 float4

int2 FFX_ClampPixel(int2 pixel, uint2 screen_size) {
    return clamp(pixel, int2(0, 0), int2(screen_size) - int2(1, 1));
}

void FFX_DNSR_Reflections_LoadNeighborhood(int2 pixel, out float3 radiance, out float variance, out float3 normal, out float depth, uint2 screen_size) {
    int2 clampedPixel = FFX_ClampPixel(pixel, screen_size);
    radiance = g_InputRadiance.Load(int3(clampedPixel, 0)).rgb;
    variance = g_InputVariance.Load(int3(clampedPixel, 0)).r;

    float3 decodedNormal = g_InputNormal.Load(int3(clampedPixel, 0)).xyz * 2.0 - 1.0;
    float lenSq = dot(decodedNormal, decodedNormal);
    normal = (lenSq > 1.0e-5) ? (decodedNormal * rsqrt(lenSq)) : float3(0.0, 1.0, 0.0);

    float rawDepth = g_InputDepth.Load(int3(clampedPixel, 0)).r;
    if (rawDepth >= 1.0) {
        depth = 1.0e5;
    } else {
        float4 clipPos = float4(0.0, 0.0, rawDepth, 1.0);
        float4 viewPos = mul(cb.invProjection, clipPos);
        depth = abs(viewPos.z / viewPos.w);
    }
}

float FFX_DNSR_Reflections_LoadRoughness(int2 pixel) {
    float4 r = g_InputRoughness.Load(int3(FFX_ClampPixel(pixel, cb.renderSize), 0));
    return (r.a < 0.5) ? 1.0 : r.r;
}

bool FFX_DNSR_Reflections_IsGlossyReflection(float roughness) {
    return roughness <= 0.72;
}

bool FFX_DNSR_Reflections_IsMirrorReflection(float roughness) {
    return roughness < 0.005;
}

float3 FFX_DNSR_Reflections_SampleAverageRadiance(float2 uv) {
    return g_InputAverageRadiance.SampleLevel(g_LinearSampler, uv, 0).rgb;
}

void FFX_DNSR_Reflections_StorePrefilteredReflections(int2 pixel, float3 radiance, float variance) {
    if (pixel.x >= 0 && pixel.y >= 0 && pixel.x < int(cb.renderSize.x) && pixel.y < int(cb.renderSize.y)) {
        g_OutputRadiance[pixel] = float4(radiance, 1.0);
        g_OutputVariance[pixel] = variance;
    }
}

#include "Include/ffx-reflection-dnsr/ffx_denoiser_reflections_prefilter.h"

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID) {
    FFX_DNSR_Reflections_Prefilter(
        dispatchThreadId.xy,
        groupThreadId.xy,
        cb.renderSize
    );
}
