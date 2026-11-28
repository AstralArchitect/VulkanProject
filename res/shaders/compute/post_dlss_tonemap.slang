[vk::binding(0, 0)] Texture2D<float4> inDlssOutput;   // HDR upscalé et débruité @ displayExtent
[vk::binding(1, 0)] RWTexture2D<float4> outFinalImage; // Swapchain @ displayExtent

struct PushConstants {
    uint flags; // bit 0: isMenuOpen
};
[vk::push_constant] PushConstants push;

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 threadId : SV_DispatchThreadID)
{
    int2 texCoords = int2(threadId.xy);
    uint width, height;
    outFinalImage.GetDimensions(width, height);
    if (texCoords.x >= int(width) || texCoords.y >= int(height)) return;

    bool isMenuOpen = (push.flags & 1u) != 0u;
    float3 color = float3(0.0);

    if (isMenuOpen) {
        float3 blurred = float3(0.0);
        float totalW = 0.0;
        for (int dy = -8; dy <= 8; dy += 2) {
            int y = clamp(texCoords.y + dy, 0, int(height) - 1);
            for (int dx = -8; dx <= 8; dx += 2) {
                int x = clamp(texCoords.x + dx, 0, int(width) - 1);
                float w = exp(-float(dx * dx + dy * dy) / 32.0);
                blurred += max(inDlssOutput.Load(int3(x, y, 0)).rgb, float3(0.0)) * w;
                totalW += w;
            }
        }
        color = (totalW > 0.0) ? (blurred / totalW) * 0.45 : float3(0.0);
    } else {
        color = max(inDlssOutput.Load(int3(texCoords, 0)).rgb, float3(0.0));
    }

    // Tonemapping Reinhard + Gamma (identique à composition.slang)
    color = color / (color + float3(1.0));
    color = pow(color, float3(1.0 / 2.2));
    outFinalImage[texCoords] = float4(color, 1.0);
}
