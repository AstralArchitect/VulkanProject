#include "NRD.hlsli"

static const float PI = 3.14159265359;

// Entrées (toutes à renderExtent)
[vk::binding(0, 0)] Texture2D<float4> inDirectColor;          // rgb = local + emissive, a = cloudShadow
[vk::binding(1, 0)] Texture2D<float4> inRawSpecular;          // sortie brute de reflections.slang
[vk::binding(2, 0)] Texture2D<float4> inNormal;               // xyz*0.5+0.5
[vk::binding(3, 0)] Texture2D<float>  inDepth;                // hardware depth [0..1]
[vk::binding(4, 0)] Texture2D<float4> inRoughness;            // r = roughness, a = isPbr (1 ou 0)
[vk::binding(5, 0)] Texture2D<float4> inRawDiffuseGI;         // packé REBLUR YCoCg + normHitDist
[vk::binding(6, 0)] Texture2D<float4> inAlbedoMetallic;       // rgb = albedo, a = metallic
[vk::binding(7, 0)] Texture2D<float4> inRawSunShadow;         // rawShadowTranslucency (linéaire .yzw)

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

struct Light {
    float4 posOrDir;
    float4 colorAndRadius;
    uint isSun;
    float range;
    float2 _padding;
};
[vk::binding(9, 0)] StructuredBuffer<Light> lightsBuffer;

// Sorties vers DLSS-RR (toutes à renderExtent, RGBA16_SFLOAT)
[vk::binding(10, 0)] RWTexture2D<float4> outDlssColor;           // pInColor (HDR bruité complet)
[vk::binding(11, 0)] RWTexture2D<float4> outDlssDiffuseAlbedo;   // pInDiffuseAlbedo
[vk::binding(12, 0)] RWTexture2D<float4> outDlssSpecularAlbedo;  // pInSpecularAlbedo
[vk::binding(13, 0)] RWTexture2D<float4> outDlssNormalRoughness; // pInNormals (xyz=N_world, w=roughness)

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

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId : SV_DispatchThreadID)
{
    int2 pixel = int2(threadId.xy);
    uint width, height;
    outDlssColor.GetDimensions(width, height);
    if (pixel.x >= int(width) || pixel.y >= int(height)) return;

    float4 directColor = inDirectColor.Load(int3(pixel, 0));
    float depth = inDepth.Load(int3(pixel, 0)).r;

    // Cas du ciel : pas de géométrie -> guides à 0, couleur directe (ciel) inchangée
    if (depth >= 1.0) {
        outDlssColor[pixel] = float4(directColor.rgb, 1.0);
        outDlssDiffuseAlbedo[pixel] = float4(0.0, 0.0, 0.0, 1.0);
        outDlssSpecularAlbedo[pixel] = float4(0.0, 0.0, 0.0, 1.0);
        outDlssNormalRoughness[pixel] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    float4 roughData = inRoughness.Load(int3(pixel, 0));
    float roughness = clamp(roughData.r, 0.01, 1.0);
    float isPbr = roughData.a;
    float3 N = _NRD_SafeNormalize(inNormal.Load(int3(pixel, 0)).rgb * 2.0 - 1.0);
    float4 albedoMetallic = inAlbedoMetallic.Load(int3(pixel, 0));
    float3 albedo = albedoMetallic.rgb;
    float metallic = albedoMetallic.a;

    float3 P = reconstructWorldPos(pixel, depth, uint2(width, height));
    float3 V = normalize(camera.camPos.xyz - P);
    float NoV = max(dot(N, V), 0.0);
    float3 F0 = lerp(float3(0.04), albedo, metallic);

    // 1. Lumière directionnelle principale (Soleil/Lune) avec ombre BRUTE 1 SPP
    float3 rawSunDirect = float3(0.0);
    if (isPbr > 0.5 && camera.lightCount > 0 && lightsBuffer[0].isSun == 1) {
        Light light = lightsBuffer[0];
        float3 L = normalize(light.posOrDir.xyz);
        float NdotL = max(dot(N, L), 0.0);
        if (NdotL > 0.0) {
            float3 sunVis = inRawSunShadow.Load(int3(pixel, 0)).yzw; // linéaire !
            float3 radiance = light.colorAndRadius.rgb * sunVis * directColor.a;
            float3 H = normalize(V + L);
            float3 F = fresnelSchlickRoughness(max(dot(H, V), 0.0), F0, roughness);
            float NDF = DistributionGGX(N, H, roughness);
            float G = GeometrySmith(N, V, L, roughness);
            float3 spec = (NDF * G * F) / max(4.0 * NoV * NdotL, 0.001);
            float3 kD = (float3(1.0) - F) * (1.0 - metallic);
            rawSunDirect = ((kD * albedo / PI) * NdotL + spec * NdotL) * radiance;
        }
    }

    // 2. GI diffuse BRUTE 1 SPP (dépackée de YCoCg et remodulée par kD * albedo)
    float3 rawIndirectDiffuse = float3(0.0);
    if (isPbr > 0.5) {
        float4 packedGI = inRawDiffuseGI.Load(int3(pixel, 0));
        float3 giRad = REBLUR_BackEnd_UnpackRadianceAndNormHitDist(packedGI).rgb;
        float3 F_amb = fresnelSchlickRoughness(NoV, F0, roughness);
        float3 kD_amb = (float3(1.0) - F_amb) * (1.0 - metallic);
        rawIndirectDiffuse = kD_amb * albedo * giRad;
    }

    // 3. Réflexions BRUTES 1 SPP
    float3 rawSpecular = inRawSpecular.Load(int3(pixel, 0)).rgb;

    // 4. Combinaison HDR complète bruitée (sanitisée anti-NaN/Inf !)
    float3 totalNoisyHDR = directColor.rgb + rawSunDirect + rawIndirectDiffuse + rawSpecular;
    totalNoisyHDR = _NRD_IsInvalid(totalNoisyHDR) ? float3(0.0) : max(totalNoisyHDR, float3(0.0));

    // 5. Guides matériaux pour DLSS-RR (formule Environment BRDF recommandée par NVIDIA)
    float3 specAlbedo = _NRD_EnvironmentTerm_Rtg(F0, NoV, roughness);
    float3 diffAlbedo = albedo * (1.0 - metallic);

    outDlssColor[pixel] = float4(totalNoisyHDR, 1.0);
    outDlssDiffuseAlbedo[pixel] = float4(diffAlbedo, 1.0);
    outDlssSpecularAlbedo[pixel] = float4(specAlbedo, 1.0);
    outDlssNormalRoughness[pixel] = float4(N, roughness); // N en [-1, 1], roughness linéaire dans .w
}
