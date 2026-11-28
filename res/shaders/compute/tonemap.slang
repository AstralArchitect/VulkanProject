[vk::binding(0, 0)] Sampler2D inSceneHDR;
[vk::binding(1, 0)] RWTexture2D<float4> outSwapchain;

struct PushConstants {
    uint isMenuOpen;
};
[vk::push_constant] PushConstants push;

// Filtrage bicubique Catmull-Rom 5 taps avec clamp anti-ringing HDR
// (nettement plus piqué que le bilinéaire lors d'un upscale 1080p -> 4K en mode Modulaire)
float3 sampleCatmullRom5Tap(float2 uv, float2 texSize)
{
    float2 invTexSize = 1.0 / texSize;
    float2 samplePos = uv * texSize;
    float2 texPos1 = floor(samplePos - 0.5) + 0.5;
    float2 f = samplePos - texPos1;

    float2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    float2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    float2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    float2 w3 = f * f * (-0.5 + 0.5 * f);

    float2 w12 = w1 + w2;
    float2 offset12 = w2 / max(w12, float2(1e-5));

    float2 minUV = 0.5 * invTexSize;
    float2 maxUV = 1.0 - minUV;
    float2 texPos0  = clamp((texPos1 - 1.0) * invTexSize, minUV, maxUV);
    float2 texPos3  = clamp((texPos1 + 2.0) * invTexSize, minUV, maxUV);
    float2 texPos12 = clamp((texPos1 + offset12) * invTexSize, minUV, maxUV);

    float3 s0 = inSceneHDR.SampleLevel(float2(texPos12.x, texPos0.y),  0.0).rgb;
    float3 s1 = inSceneHDR.SampleLevel(float2(texPos0.x,  texPos12.y), 0.0).rgb;
    float3 s2 = inSceneHDR.SampleLevel(float2(texPos12.x, texPos12.y), 0.0).rgb;
    float3 s3 = inSceneHDR.SampleLevel(float2(texPos3.x,  texPos12.y), 0.0).rgb;
    float3 s4 = inSceneHDR.SampleLevel(float2(texPos12.x, texPos3.y),  0.0).rgb;

    float wt0 = w12.x * w0.y;
    float wt1 = w0.x  * w12.y;
    float wt2 = w12.x * w12.y;
    float wt3 = w3.x  * w12.y;
    float wt4 = w12.x * w3.y;

    float weightSum = wt0 + wt1 + wt2 + wt3 + wt4;
    float3 result = (s0 * wt0 + s1 * wt1 + s2 * wt2 + s3 * wt3 + s4 * wt4) / max(weightSum, 1e-5);

    float3 minC = min(s2, min(min(s0, s1), min(s3, s4)));
    float3 maxC = max(s2, max(max(s0, s1), max(s3, s4)));
    return clamp(result, max(minC, float3(0.0)), maxC);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 threadId : SV_DispatchThreadID)
{
    int2 texCoords = int2(threadId.xy);

    uint width, height;
    outSwapchain.GetDimensions(width, height);
    if (texCoords.x >= int(width) || texCoords.y >= int(height)) return;

    uint srcWidth, srcHeight, srcMips;
    inSceneHDR.GetDimensions(0u, srcWidth, srcHeight, srcMips);
    bool isUpscaling = (srcWidth < width) || (srcHeight < height);

    float2 uv = (float2(texCoords) + 0.5) / float2(width, height);
    float3 color = float3(0.0);

    if (push.isMenuOpen != 0u)
    {
        float3 blurredBg = float3(0.0);
        float totalBlurWeight = 0.0;
        int blurRadius = 8;
        float2 invScreenSize = 1.0 / float2(width, height);

        for (int dy = -blurRadius; dy <= blurRadius; dy += 2)
        {
            for (int dx = -blurRadius; dx <= blurRadius; dx += 2)
            {
                float distSq = float(dx * dx + dy * dy);
                float w = exp(-distSq / 32.0);
                float2 sampleUV = clamp(uv + float2(dx, dy) * invScreenSize, float2(0.0001), float2(0.9999));

                blurredBg += inSceneHDR.SampleLevel(sampleUV, 0.0).rgb * w;
                totalBlurWeight += w;
            }
        }

        if (totalBlurWeight > 0.0)
        {
            color = (blurredBg / totalBlurWeight) * 0.45;
        }
    }
    else if (isUpscaling)
    {
        color = sampleCatmullRom5Tap(uv, float2(srcWidth, srcHeight));
    }
    else
    {
        color = inSceneHDR.SampleLevel(uv, 0.0).rgb;
    }

    // Tonemapping Reinhard + Gamma correction
    color = max(color, float3(0.0));
    color = color / (color + float3(1.0));
    color = pow(color, float3(1.0 / 2.2));

    outSwapchain[texCoords] = float4(color, 1.0);
}
