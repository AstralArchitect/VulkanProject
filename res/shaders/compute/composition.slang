[vk::binding(0, 0)] Texture2D<float4> inDirectColor;
[vk::binding(1, 0)] Texture2D<float4> inReflection;
[vk::binding(2, 0)] Texture2D<float4> inNormal;
[vk::binding(3, 0)] Texture2D<float> inDepth;

[[vk::binding(4, 0)]] RWTexture2D<float4> outFinalImage;
[vk::binding(5, 0)] Texture2D<float4> inRoughness;

struct PushConstants {
    uint flags; // bit 0: isMenuOpen, bit 1: enableReflections
};
[vk::push_constant] PushConstants push;

float luminance(float3 color)
{
    return dot(color, float3(0.2126, 0.7152, 0.0722));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 threadId : SV_DispatchThreadID)
{
    int2 texCoords = int2(threadId.xy);
    
    uint width, height;
    outFinalImage.GetDimensions(width, height);
    if (int(texCoords.x) >= int(width) || int(texCoords.y) >= int(height)) return;

    float4 directColor = inDirectColor.Load(int3(texCoords, 0));
    bool enableReflections = (push.flags & 2u) != 0u;
    bool isMenuOpen = (push.flags & 1u) != 0u;

    float3 finalReflection = float3(0.0);

    if (enableReflections)
    {
        float4 reflection = inReflection.Load(int3(texCoords, 0));
        float roughness = inRoughness.Load(int3(texCoords, 0)).r;
        float centerDepth = inDepth.Load(int3(texCoords, 0)).r;
        float3 centerNormal = inNormal.Load(int3(texCoords, 0)).rgb * 2.0 - 1.0;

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
    float3 color = directColor.rgb + finalReflection;

    // Si le menu ImGui est ouvert (TAB), appliquer un effet de flou cinématographique + assombrissement de l'arrière-plan
    if (isMenuOpen)
    {
        float3 blurredBg = float3(0.0);
        float totalBlurWeight = 0.0;
        int blurRadius = 8;
        for (int dy = -blurRadius; dy <= blurRadius; dy += 2)
        {
            int y = clamp(texCoords.y + dy, 0, int(height) - 1);
            for (int dx = -blurRadius; dx <= blurRadius; dx += 2)
            {
                int x = clamp(texCoords.x + dx, 0, int(width) - 1);
                float distSq = float(dx * dx + dy * dy);
                float w = exp(-distSq / 32.0);

                float3 dCol = inDirectColor.Load(int3(x, y, 0)).rgb;
                float3 rCol = enableReflections ? inReflection.Load(int3(x, y, 0)).rgb : float3(0.0);
                blurredBg += (dCol + rCol) * w;
                totalBlurWeight += w;
            }
        }
        if (totalBlurWeight > 0.0)
        {
            color = (blurredBg / totalBlurWeight) * 0.45;
        }
    }

    // Tonemapping de base (Reinhard) + Gamma correction
    color = color / (color + float3(1.0));
    color = pow(color, float3(1.0 / 2.2));

    outFinalImage[texCoords] = float4(color, 1.0);
}