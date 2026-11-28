#include "NRD.hlsli"

static const float PI = 3.14159265359;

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
    uint lightCount;
    uint frameCounter;
    float4x4 invViewProj;
    float4x4 projNoJitter;
    float4x4 invViewProjNoJitter;
    float2 jitterOffset;
    uint fullResReflections;
    uint _padDlss;
};
[vk::binding(8, 0)] ConstantBuffer<CameraUBO> camera;

[vk::binding(9, 0)] Texture2D<float4> inSunShadow;

struct Light {
    float4 posOrDir;
    float4 colorAndRadius;
    uint isSun;
    float range;
    float2 _padding;
};
[vk::binding(10, 0)] StructuredBuffer<Light> lightsBuffer;

struct PushConstants {
    uint flags; // bit 0: isMenuOpen, bit 2: useRawSunShadow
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

float DistributionGGX(float3 N, float3 H, float roughness)
{
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float NdotH2 = NdotH * NdotH;
    float denom = (NdotH2 * (a2 - 1.0) + 1.0);
    denom = PI * denom * denom;
    return a2 / max(denom, 0.0001);
}

float GeometrySchlickGGX(float NdotV, float roughness)
{
    float r = (roughness + 1.0);
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 0.0001);
}

float GeometrySmith(float3 N, float3 V, float3 L, float roughness)
{
    float NdotV = max(dot(N, V), 0.0);
    float NdotL = max(dot(N, L), 0.0);
    return GeometrySchlickGGX(NdotV, roughness) * GeometrySchlickGGX(NdotL, roughness);
}

float3 reconstructWorldPos(int2 pixel, float depth, uint2 screenSize)
{
    float2 uv = (float2(pixel) + 0.5) / float2(screenSize);
    float2 ndc = uv * 2.0 - 1.0;
    float4 worldPos = mul(camera.invViewProj, float4(ndc, depth, 1.0));
    return worldPos.xyz / worldPos.w;
}

void computeDeferredLighting(
    int2 pixel,
    float depth,
    float3 N,
    float roughness,
    float isPbr,
    float cloudShadow,
    uint2 screenSize,
    bool useRawSunShadow,
    out float3 outSunDirect,
    out float3 outIndirectDiffuse)
{
    outSunDirect = float3(0.0);
    outIndirectDiffuse = float3(0.0);

    if (depth >= 1.0 || isPbr < 0.5)
    {
        return;
    }

    float4 albedoMetallic = inAlbedoMetallic.Load(int3(pixel, 0));
    float3 albedo = albedoMetallic.rgb;
    float metallic = albedoMetallic.a;

    float3 P = reconstructWorldPos(pixel, depth, screenSize);
    float3 V = normalize(camera.camPos.xyz - P);
    float3 F0 = lerp(float3(0.04), albedo, metallic);

    // 1. Éclairage direct Soleil / Lune modulé par l'ombre débruitée NRD SIGMA
    if (camera.lightCount > 0 && lightsBuffer[0].isSun == 1)
    {
        Light light = lightsBuffer[0];
        float3 L = normalize(light.posOrDir.xyz);
        float NdotL = max(dot(N, L), 0.0);
        if (NdotL > 0.0 && max(albedo.r, max(albedo.g, albedo.b)) * cloudShadow > 0.000001)
        {
            float4 rawShadow = inSunShadow.Load(int3(pixel, 0));
            float3 sunVisibility = useRawSunShadow
                ? rawShadow.yzw
                : SIGMA_BackEnd_UnpackShadow(rawShadow).yzw;

            float3 radiance = light.colorAndRadius.rgb * sunVisibility * cloudShadow;
            float3 H = normalize(V + L);
            float3 F = fresnelSchlickRoughness(max(dot(H, V), 0.0), F0, roughness);
            float NDF = DistributionGGX(N, H, roughness);
            float G = GeometrySmith(N, V, L, roughness);

            float3 specular = (NDF * G * F) / max(4.0 * max(dot(N, V), 0.0) * NdotL, 0.001);
            float3 kD = (float3(1.0) - F) * (1.0 - metallic);

            outSunDirect = ((kD * albedo / PI) * NdotL + specular * NdotL) * radiance;
        }
    }

    // 2. GI diffuse débruitée NRD REBLUR
    {
        float4 packedGI = inDiffuseGI.Load(int3(pixel, 0));
        float3 giRadiance = REBLUR_BackEnd_UnpackRadianceAndNormHitDist(packedGI).rgb;
        float3 F_amb = fresnelSchlickRoughness(max(dot(N, V), 0.0), F0, roughness);
        float3 kD_amb = (float3(1.0) - F_amb) * (1.0 - metallic);
        outIndirectDiffuse = kD_amb * albedo * giRadiance;
    }
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 threadId : SV_DispatchThreadID)
{
    int2 texCoords = int2(threadId.xy);

    uint width, height;
    outFinalImage.GetDimensions(width, height);
    if (int(texCoords.x) >= int(width) || int(texCoords.y) >= int(height)) return;

    bool useRawSunShadow = (push.flags & 4u) != 0u;
    uint2 screenSize = uint2(width, height);

    float4 directColor = inDirectColor.Load(int3(texCoords, 0));
    float4 roughData = inRoughness.Load(int3(texCoords, 0));
    float roughness = roughData.r;
    float isPbr = roughData.a;
    float centerDepth = inDepth.Load(int3(texCoords, 0)).r;
    float3 centerNormal = _NRD_SafeNormalize(inNormal.Load(int3(texCoords, 0)).rgb * 2.0 - 1.0);

    float3 sunDirect = float3(0.0);
    float3 indirectDiffuse = float3(0.0);
    computeDeferredLighting(
        texCoords, centerDepth, centerNormal, roughness, isPbr, directColor.a,
        screenSize, useRawSunShadow, sunDirect, indirectDiffuse);

    float3 finalReflection = float3(0.0);

    if (centerDepth < 1.0)
    {
        finalReflection = inReflection.Load(int3(texCoords, 0)).rgb;
    }

    // Composition HDR linéaire des opaques (le tonemapping et le flou menu sont faits dans tonemap.slang)
    float3 color = directColor.rgb + sunDirect + indirectDiffuse + finalReflection;

    outFinalImage[texCoords] = float4(color, 1.0);
}
