[vk::binding(0, 0)] Texture2D<float> inDepth;
[vk::binding(1, 0)] Texture2D<float4> inMotionVectors;
[vk::binding(2, 0)] RWTexture2D<float> outDepth;
[vk::binding(3, 0)] RWTexture2D<float2> outMotionVectors;

struct PushConstants {
    uint width;
    uint height;
};
[vk::push_constant] PushConstants push;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId : SV_DispatchThreadID)
{
    if (threadId.x >= push.width || threadId.y >= push.height) {
        return;
    }

    const int2 pixel = int2(threadId.xy);
    outDepth[pixel] = inDepth.Load(int3(pixel, 0)).r;

    // The G-Buffer stores currentUV - previousUV. FSR reprojects with
    // currentUV + motionVector, so provide current -> previous instead.
    const float2 motion = inMotionVectors.Load(int3(pixel, 0)).rg;
    outMotionVectors[pixel] = -motion;
}
