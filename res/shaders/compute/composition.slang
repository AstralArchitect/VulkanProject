#include "NRD.hlsli"

[vk::binding(0, 0)] Texture2D<float4> inDirectColor;
[vk::binding(1, 0)] Texture2D<float4> inReflection;
[vk::binding(2, 0)] Texture2D<float4> inNormal;
[vk::binding(3, 0)] Texture2D<float> inDepth;

[[vk::binding(4, 0)]] RWTexture2D<float4> outFinalImage;
[vk::binding(5, 0)] Texture2D<float4> inRoughness;
[vk::binding(6, 0)] Texture2D<float4> inDiffuseGI;
[vk::binding(7, 0)] Texture2D<float4> inAlbedoMetallic;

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
[vk::binding(8, 0)] ConstantBuffer<CameraUBO> camera;

struct PushConstants {
    uint flags; // bit 0: isMenuOpen, bit 1: enableReflections
};
[vk::push_constant] PushConstants push;

float luminance(float3 color)
{
    return dot(color, float3(0.2126, 0.7152, 0.0722));
}

float3 fresnelSchlickRoughness(float cosTheta, float3 F0, float roughness)
{
    return F0 + (max(float3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

float3 reconstructWorldPos(int2 pixel, float depth, uint2 screenSize)
{
    float2 uv = (float2(pixel) + 0.5) / float2(screenSize);
    float2 ndc = uv * 2.0 - 1.0;
    float4 worldPos = mul(camera.invViewProj, float4(ndc, depth, 1.0));
    return worldPos.xyz / worldPos.w;
}

float3 computeIndirectDiffuse(int2 pixel, float depth, float3 N, float roughness, uint2 screenSize)
{
    if (depth >= 1.0 || camera.enableRtao == 0)
    {
        return float3(0.0);
    }

    float4 packedGI = inDiffuseGI.Load(int3(pixel, 0));
    float3 giRadiance = REBLUR_BackEnd_UnpackRadianceAndNormHitDist(packedGI).rgb;
    float4 albedoMetallic = inAlbedoMetallic.Load(int3(pixel, 0));
    float3 albedo = albedoMetallic.rgb;
    float metallic = albedoMetallic.a;

    float3 P = reconstructWorldPos(pixel, depth, screenSize);
    float3 V = normalize(camera.camPos.xyz - P);
    float3 F0 = lerp(float3(0.04), albedo, metallic);
    float3 F = fresnelSchlickRoughness(max(dot(N, V), 0.0), F0, roughness);
    float3 kD = (1.0 - F) * (1.0 - metallic);
    return kD * albedo * giRadiance;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 threadId : SV_DispatchThreadID)
{
    int2 texCoords = int2(threadId.xy);

    uint width, height;
    outFinalImage.GetDimensions(width, height);
    if (int(texCoords.x) >= int(width) || int(texCoords.y) >= int(height)) return;

    bool enableReflections = (push.flags & 2u) != 0u;
    bool isMenuOpen = (push.flags & 1u) != 0u;
    float3 color = float3(0.0);

    // Si le menu ImGui est ouvert (TAB), appliquer un effet de flou cinématographique + assombrissement de l'arrière-plan
    if (isMenuOpen)
    {
        float3 blurredBg = float3(0.0);
        float totalBlurWeight = 0.0;
        int blurRadius = 8;
        uint2 screenSize = uint2(width, height);
        for (int dy = -blurRadius; dy <= blurRadius; dy += 2)
        {
            int y = clamp(texCoords.y + dy, 0, int(height) - 1);
            for (int dx = -blurRadius; dx <= blurRadius; dx += 2)
            {
                int x = clamp(texCoords.x + dx, 0, int(width) - 1);
                float distSq = float(dx * dx + dy * dy);
                float w = exp(-distSq / 32.0);

                int2 samplePixel = int2(x, y);
                float3 dCol = inDirectColor.Load(int3(samplePixel, 0)).rgb;
                float3 rCol = enableReflections ? inReflection.Load(int3(samplePixel, 0)).rgb : float3(0.0);
                float sDepth = inDepth.Load(int3(samplePixel, 0)).r;
                float3 giCol = float3(0.0);
                if (sDepth < 1.0)
                {
                    float3 sNorm = _NRD_SafeNormalize(inNormal.Load(int3(samplePixel, 0)).rgb * 2.0 - 1.0);
                    float sRough = inRoughness.Load(int3(samplePixel, 0)).r;
                    giCol = computeIndirectDiffuse(samplePixel, sDepth, sNorm, sRough, screenSize);
                }

                blurredBg += (dCol + giCol + rCol) * w;
                totalBlurWeight += w;
            }
        }
        if (totalBlurWeight > 0.0)
        {
            color = (blurredBg / totalBlurWeight) * 0.45;
        }
    }
    else
    {
        float4 directColor = inDirectColor.Load(int3(texCoords, 0));
        float roughness = inRoughness.Load(int3(texCoords, 0)).r;
        float centerDepth = inDepth.Load(int3(texCoords, 0)).r;
        float3 centerNormal = _NRD_SafeNormalize(inNormal.Load(int3(texCoords, 0)).rgb * 2.0 - 1.0);

        float3 indirectDiffuse = computeIndirectDiffuse(texCoords, centerDepth, centerNormal, roughness, uint2(width, height));
        float3 finalReflection = float3(0.0);

        if (enableReflections)
        {
            float4 reflection = inReflection.Load(int3(texCoords, 0));
            finalReflection = reflection.rgb;

            // Flou bilatéral léger 5x5 max (au lieu de 17x17) pour lisser les zones rugueuses sans plomber la 4K
            if (roughness > 0.05 && centerDepth < 1.0)
            {
                int intRadius = (roughness > 0.25) ? 2 : 1;
                float sigma = max(0.75, float(intRadius) * 0.75);
                float twoSigmaSq = 2.0 * sigma * sigma;

                float3 blurredReflection = float3(0.0);
                float totalWeight = 0.0;

                for (int dy = -intRadius; dy <= intRadius; ++dy)
                {
                    int y = clamp(texCoords.y + dy, 0, int(height) - 1);

                    for (int dx = -intRadius; dx <= intRadius; ++dx)
                    {
                        int x = clamp(texCoords.x + dx, 0, int(width) - 1);

                        float distSq = float(dx * dx + dy * dy);
                        float spatialWeight = exp(-distSq / twoSigmaSq);

                        float3 sampleRefl = inReflection.Load(int3(x, y, 0)).rgb;
                        float3 sampleNorm = inNormal.Load(int3(x, y, 0)).rgb * 2.0 - 1.0;
                        float sampleDepth = inDepth.Load(int3(x, y, 0)).r;

                        float normalPower = lerp(6.0, 0.5, roughness);
                        float normalWeight = pow(max(0.0, dot(centerNormal, sampleNorm)), normalPower);

                        float depthDiff = abs(centerDepth - sampleDepth);
                        float depthFactor = lerp(80.0, 10.0, roughness);
                        float depthWeight = exp(-depthDiff * depthFactor);

                        float w = spatialWeight * normalWeight * depthWeight;

                        blurredReflection += sampleRefl * w;
                        totalWeight += w;
                    }
                }

                if (totalWeight > 0.0)
                {
                    blurredReflection /= totalWeight;
                }

                float blendFactor = saturate(roughness / 0.6);
                finalReflection = lerp(reflection.rgb, blurredReflection, blendFactor);
            }
        }

        // Composition finale
        color = directColor.rgb + indirectDiffuse + finalReflection;
    }

    // Tonemapping de base (Reinhard) + Gamma correction
    color = color / (color + float3(1.0));
    color = pow(color, float3(1.0 / 2.2));

    outFinalImage[texCoords] = float4(color, 1.0);
}
