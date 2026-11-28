[vk::binding(0, 0)] Sampler2D inSrcMip;
[vk::binding(1, 0)] RWTexture2D<float4> outDstMip;

struct PushConstants {
    uint dstWidth;
    uint dstHeight;
    uint isVertical;
};
[vk::push_constant] PushConstants push;

static const float kWeights[5] = {
    0.20416369, // offset 0
    0.18017382, // offset +-1
    0.12383154, // offset +-2
    0.06628225, // offset +-3
    0.02763055  // offset +-4
};

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId : SV_DispatchThreadID)
{
    uint2 pixel = threadId.xy;
    if (pixel.x >= push.dstWidth || pixel.y >= push.dstHeight) {
        return;
    }

    uint srcWidth, srcHeight;
    inSrcMip.GetDimensions(srcWidth, srcHeight);
    float2 invSrcSize = 1.0 / float2(max(srcWidth, 1u), max(srcHeight, 1u));
    float2 uv = (float2(pixel) + 0.5) / float2(push.dstWidth, push.dstHeight);

    float2 stepDir = (push.isVertical != 0u)
        ? float2(0.0, invSrcSize.y)
        : float2(invSrcSize.x, 0.0);

    float3 sum = inSrcMip.SampleLevel(uv, 0.0).rgb * kWeights[0];

    [unroll]
    for (int i = 1; i <= 4; ++i) {
        float2 offset = stepDir * float(i);
        float2 uvPos = clamp(uv + offset, float2(0.0005), float2(0.9995));
        float2 uvNeg = clamp(uv - offset, float2(0.0005), float2(0.9995));
        sum += (inSrcMip.SampleLevel(uvPos, 0.0).rgb + inSrcMip.SampleLevel(uvNeg, 0.0).rgb) * kWeights[i];
    }

    outDstMip[pixel] = float4(sum, 1.0);
}
