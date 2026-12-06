#include "compute/cloud_common.slang"
#include "rt_common.slang"

struct VSInput {
    [[vk::location(0)]] float3 inPos;
    [[vk::location(1)]] float3 inNormal;
    [[vk::location(2)]] float2 inTexCoord;
    [[vk::location(5)]] float4 inTangent;
};

struct VSOutput {
    float4 pos : SV_Position;
    float3 fragPos;
    float3 prevWorldPos;
    float3 fragNormal;
    float2 fragTexCoord;
    float4 fragTangent;
};

struct ModelPushConstants {
    float4x4 model;
    float4x4 prevModel;
    uint albedoTextureIndex;
    uint rmTextureIndex;
    uint normalTextureIndex;
    float normalScale;
    float4 baseColor;
    float4 emissiveColor;
    float metallicFactor;
    float roughnessFactor;
    float transmissionFactor;
    uint activeAttributes;
};

[vk::push_constant] ModelPushConstants push;

[shader("vertex")]
VSOutput vertMain(VSInput input) {
    VSOutput output;
    
    float4 worldPos = mul(push.model, float4(input.inPos, 1.0));
    float4 viewPos  = mul(camera.view, worldPos);
    output.pos      = mul(camera.proj, viewPos);

    output.fragPos = worldPos.xyz;
    output.prevWorldPos = mul(push.prevModel, float4(input.inPos, 1.0)).xyz;

    float3x3 model3x3 = (float3x3)push.model;
    float det;
    float3x3 normalMat = computeNormalMatrix(model3x3, det);
    float3 transformedN = mul(normalMat, input.inNormal);
    if (det < 0.0) {
        transformedN = -transformedN;
    }
    output.fragNormal = (dot(transformedN, transformedN) > 1e-10)
        ? normalize(transformedN)
        : float3(0.0, 1.0, 0.0);

    float3 transformedT = mul(model3x3, input.inTangent.xyz);
    float tangentSign = (det < 0.0) ? -input.inTangent.w : input.inTangent.w;
    output.fragTangent = (dot(transformedT, transformedT) > 1e-10 && abs(input.inTangent.w) > 0.5)
        ? float4(normalize(transformedT), tangentSign)
        : float4(0.0, 0.0, 0.0, 0.0);

    output.fragTexCoord = input.inTexCoord;
    
    return output;
}

static const float constant = 1.0f;
static const float linear = 0.09f;
static const float quadratic = 0.032f;
static const float EPSILON = 0.001f;
static const int SHADOW_CONE_SAMPLES = 1;
static const int MAX_ACTIVE_LIGHTS = 10;
static const float SUN_CONE_ANGLE = 0.00465f; // ~0.27° (demi-angle réel du soleil sur Terre)

static const float ENVIRONMENT_INTENSITY = 1;

float calculateAttenuation(float3 pos1, float3 pos2) {
    float distance = length(pos2 - pos1);
    float attenuation = 1.0 / max(distance * distance, 0.0001);
    return attenuation;
}

float3 fresnelSchlick(float cosTheta, float3 F0)
{
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

float DistributionGGX(float3 N, float3 H, float roughness)
{
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float NdotH2 = NdotH * NdotH;
    float num = a2;
    float denom = (NdotH2 * (a2 - 1.0) + 1.0);
    denom = PI * denom * denom;
    return num / denom;
}

float GeometrySchlickGGX(float NdotV, float roughness)
{
    float r = (roughness + 1.0);
    float k = (r * r) / 8.0;
    float num = NdotV;
    float denom = NdotV * (1.0 - k) + k;
    return num / denom;
}

float GeometrySmith(float3 N, float3 V, float3 L, float roughness)
{
    float NdotV = max(dot(N, V), 0.0);
    float NdotL = max(dot(N, L), 0.0);
    float ggx2 = GeometrySchlickGGX(NdotV, roughness);
    float ggx1 = GeometrySchlickGGX(NdotL, roughness);
    return ggx1 * ggx2;
}

float calculateCloudShadow(float3 P, float3 sunDir, float time) {
    if (sunDir.y <= 0.01) return 1.0;

    float t0 = intersectCloudSphere(P, sunDir, 125.0);
    float t1 = intersectCloudSphere(P, sunDir, 170.0);
    if (t0 <= 0.0 || t1 <= 0.0) return 1.0;

    float d0 = sampleCloudDensity(P + sunDir * t0, time, true);
    float d1 = sampleCloudDensity(P + sunDir * t1, time, true);

    return exp(-(d0 + d1) * 3.5);
}

float3 shadow_intensity(float3 P, float3 N, float3 lightDir, float maxDist)
{
    float3 lightTransmissionColor = float3(1.0);
    float bias = 0.005;
    float3 currentOrigin = P + N * bias;
    float3 dir = normalize(lightDir);

    for (int depth = 0; depth < 8; ++depth)
    {
        RayDesc shadowRayDesc;
        shadowRayDesc.Origin = currentOrigin;
        shadowRayDesc.Direction = dir;
        shadowRayDesc.TMin = (depth == 0) ? 0.02 : 0.001;
        shadowRayDesc.TMax = maxDist;

        RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_CULL_BACK_FACING_TRIANGLES> sq;
        let rayFlags = RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_CULL_BACK_FACING_TRIANGLES;

        sq.TraceRayInline(accelerationStructure, rayFlags, 0xFF, shadowRayDesc);

        while (sq.Proceed()) {}

        if (sq.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        {
            uint instanceID = sq.CommittedRayInstanceCustomIndex() + sq.CommittedGeometryIndex();
            InstanceData inst = instanceDataBuffer[instanceID];

            lightTransmissionColor *= inst.transmission;

            if (all(lightTransmissionColor < 0.001))
            {
                lightTransmissionColor = float3(0.0);
                break;
            }

            float hitT = sq.CommittedRayT();
            currentOrigin = currentOrigin + dir * (hitT + EPSILON);
            maxDist -= (hitT + EPSILON);

            if (maxDist <= EPSILON)
            {
                break;
            }
        }
        else
        {
            break;
        }
    }

    return 1.0 - lightTransmissionColor;
}

float3 applyNormalMap(float3 Ng, float4 fragTangent, float3 worldPos, float2 uv, uint normalTexIdx, float normalScale) {
    float3 dp1 = ddx(worldPos);
    float3 dp2 = ddy(worldPos);
    float2 duv1 = ddx(uv);
    float2 duv2 = ddy(uv);

    float3 mapN = globalTextures[normalTexIdx].Sample(uv).xyz * 2.0 - 1.0;
    mapN.xy *= normalScale;
    float mLenSq = dot(mapN, mapN);
    mapN = (mLenSq > 1e-10) ? (mapN * rsqrt(mLenSq)) : float3(0.0, 0.0, 1.0);

    if (dot(fragTangent.xyz, fragTangent.xyz) > 0.25 && abs(fragTangent.w) > 0.5) {
        float3 tOrtho = fragTangent.xyz - dot(fragTangent.xyz, Ng) * Ng;
        if (dot(tOrtho, tOrtho) > 1e-8) {
            float3 T = normalize(tOrtho);
            float3 B = cross(Ng, T) * fragTangent.w;
            float3 mappedN = T * mapN.x + B * mapN.y + Ng * mapN.z;
            if (dot(mappedN, mappedN) > 1e-10) {
                return normalize(mappedN);
            }
        }
    }

    float det = duv1.x * duv2.y - duv1.y * duv2.x;
    if (abs(det) > 1e-8) {
        float invDet = 1.0 / det;
        float3 rawT = (dp1 * duv2.y - dp2 * duv1.y) * invDet;
        float3 rawB = (dp1 * duv2.x - dp2 * duv1.x) * invDet;
        float3 tOrtho = rawT - dot(rawT, Ng) * Ng;
        if (dot(tOrtho, tOrtho) > 1e-8) {
            float3 T = normalize(tOrtho);
            float signB = (dot(cross(Ng, T), rawB) < 0.0) ? -1.0 : 1.0;
            float3 B = cross(Ng, T) * signB;
            float3 mappedN = T * mapN.x + B * mapN.y + Ng * mapN.z;
            if (dot(mappedN, mappedN) > 1e-10) {
                return normalize(mappedN);
            }
        }
    }

    return Ng;
}

float3 pbr(float3 P, float3 N, float3 Ng, float3 albedoFactor, float metallicFactor, float roughnessFactor, float transmission, float3 emission, inout uint seed, out float outPrimaryCloudShadow, int numShadowSamples = SHADOW_CONE_SAMPLES) {
    float3 V = normalize(camera.camPos.xyz - P);
    outPrimaryCloudShadow = 1.0;

    bool hasPrimarySun = (camera.lightCount > 0 && lightsBuffer[0].isSun == 1);
    if (hasPrimarySun) {
        float3 sunL = normalize(lightsBuffer[0].posOrDir.xyz);
        if (dot(N, sunL) > 0.001) {
            outPrimaryCloudShadow = calculateCloudShadow(P, sunL, camera.time);
        }
    }

    int topIdx[MAX_ACTIVE_LIGHTS];
    float topScore[MAX_ACTIVE_LIGHTS];
    float topCloudShadow[MAX_ACTIVE_LIGHTS];
    for (int k = 0; k < MAX_ACTIVE_LIGHTS; ++k) {
        topIdx[k] = -1;
        topScore[k] = -1.0;
        topCloudShadow[k] = 1.0;
    }
    uint startLightIdx = hasPrimarySun ? 1u : 0u;
    for (uint i = startLightIdx; i < camera.lightCount; ++i) {
        Light light = lightsBuffer[i];
        float3 L;
        float NdotL;
        float atten = 1.0;
        float cShadow = 1.0;

        if (light.isSun == 1) {
            L = normalize(light.posOrDir.xyz);
            NdotL = max(dot(N, L), 0.0);
            cShadow = (NdotL > 0.001) ? calculateCloudShadow(P, L, camera.time) : 1.0;
            atten = cShadow;
        } else {
            float3 toLight = light.posOrDir.xyz - P;
            float dist = length(toLight);
            if (light.range > 0.0 && dist > light.range) continue;
            L = toLight / max(dist, 0.0001);
            NdotL = max(dot(N, L), 0.0);
            atten = 1.0 / max(dist * dist, light.colorAndRadius.w * light.colorAndRadius.w);
        }

        float score = dot(light.colorAndRadius.rgb, float3(0.2126, 0.7152, 0.0722)) * atten * NdotL;
        if (score > topScore[MAX_ACTIVE_LIGHTS - 1]) {
            int insertPos = MAX_ACTIVE_LIGHTS - 1;
            while (insertPos > 0 && score > topScore[insertPos - 1]) {
                topScore[insertPos] = topScore[insertPos - 1];
                topIdx[insertPos] = topIdx[insertPos - 1];
                topCloudShadow[insertPos] = topCloudShadow[insertPos - 1];
                insertPos--;
            }
            topScore[insertPos] = score;
            topIdx[insertPos] = int(i);
            topCloudShadow[insertPos] = cShadow;
        }
    }

    float3 Lo = float3(0.0);

    for (int k = 0; k < MAX_ACTIVE_LIGHTS; ++k) {
        if (topIdx[k] == -1) continue;
        Light light = lightsBuffer[topIdx[k]];
        float3 L;
        float dist;
        float attenuation;
        float coneAngle;
        float maxDist;

        if (light.isSun == 1) {
            L = normalize(light.posOrDir.xyz);
            dist = 10000.0;
            float cloudShadow = topCloudShadow[k];
            attenuation = cloudShadow;
            coneAngle = lerp(0.20f, light.colorAndRadius.w, cloudShadow);
            maxDist = 10000.0;
        } else {
            float3 toLight = light.posOrDir.xyz - P;
            dist = length(toLight);
            L = toLight / max(dist, 0.0001);
            float radius = light.colorAndRadius.w;
            attenuation = 1.0 / max(dist * dist, radius * radius);
            coneAngle = (radius > 0.0) ? asin(clamp(radius / max(dist, 0.001), 0.0, 1.0)) : 0.0;
            maxDist = dist - radius - 0.02;
        }

        float3 L_sample = (numShadowSamples >= 1) ? sampleCone(L, coneAngle, seed) : L;

        float3 shadowColor = float3(0.0);
        if (dot(N, L_sample) <= 0.001 || dot(Ng, L_sample) <= 0.001) {
            shadowColor = float3(1.0);
        } else if (maxDist > 0.1) {
            shadowColor = shadow_intensity(P, Ng, L_sample, maxDist);
        }

        float NdotL = max(dot(N, L), 0.0);
        if (any(shadowColor < 0.999999999) && NdotL > 0.0 && max(albedoFactor.r, max(albedoFactor.g, albedoFactor.b)) * attenuation > 0.000001) {
            float3 H = normalize(V + L);
            float3 radiance = light.colorAndRadius.rgb * (1.0 - shadowColor) * attenuation;

            float3 F0 = lerp(float3(0.04), albedoFactor, metallicFactor);
            float3 F = fresnelSchlickRoughness(max(dot(H, V), 0.0), F0, roughnessFactor);

            float NDF = DistributionGGX(N, H, roughnessFactor);
            float G = GeometrySmith(N, V, L, roughnessFactor);

            float3 numerator = NDF * G * F;
            float denominator = 4.0 * max(dot(N, V), 0.0) * NdotL;
            float3 specular = numerator / max(denominator, 0.001);

            float3 kS = F;
            float3 kD = (float3(1.0) - kS) * (1.0 - metallicFactor);

            Lo += ((kD * albedoFactor / PI) * NdotL + specular * NdotL) * radiance;
        }
    }

    return Lo + emission;
}

float2 dirToEquirectangularUV(float3 L) {
    float3 d = normalize(L);
    const float M_PI = 3.14159265358979323846;
    float u = atan2(d.z, d.x) / (2.0 * M_PI) + 0.5;
    float v = 0.5 - asin(clamp(d.y, -1.0, 1.0)) / M_PI;
    return float2(u, v);
}

struct FragmentOutput
{
    float4 directColor : SV_Target0;     // Target 0 (Ambiant + Lumière directe)
    float4 albedoMetallic : SV_Target1;  // Target 1 (G-Buffer Albedo.rgb + Metallic.a pour compute reflections)
    float4 normal : SV_Target2;          // Target 2 (Normales.xyz + skyVisibility.w)
    float4 roughness : SV_Target3;       // Target 3 (Roughness.r)
    float4 motionVector : SV_Target4;    // Target 4 (Motion vector.xy)
    float4 rayLength : SV_Target5;       // Target 5 (Rempli ensuite par compute reflections)
};

[shader("fragment")]
FragmentOutput fragMain(VSOutput vertIn) : SV_TARGET {
    FragmentOutput output;

    float4 color;
    float3 P = vertIn.fragPos;
    uint seed = init_rand(uint(vertIn.pos.x), uint(vertIn.pos.y), uint(camera.time * 1000.0f));

    if ((push.activeAttributes & 4u) != 0u) {
        float3 albedoFactor;
        if ((push.activeAttributes & 1u) != 0u) {
            albedoFactor = globalTextures[push.albedoTextureIndex].Sample(vertIn.fragTexCoord).xyz;
        } else {
            albedoFactor = push.baseColor.xyz;
        }

        float metallicFactor = 0.f;
        float roughnessFactor = 1.f;

        if ((push.activeAttributes & 2u) != 0u) {
            float3 metallicRoughnessFactor = globalTextures[push.rmTextureIndex].Sample(vertIn.fragTexCoord).xyz;

            metallicFactor = push.metallicFactor * metallicRoughnessFactor.z;
            roughnessFactor = push.roughnessFactor * metallicRoughnessFactor.y;
        } else {
            metallicFactor = push.metallicFactor;
            roughnessFactor = push.roughnessFactor;
        }

        float3 Ng = normalize(vertIn.fragNormal);
        float3 N = ((push.activeAttributes & 8u) != 0u)
            ? applyNormalMap(Ng, vertIn.fragTangent, P, vertIn.fragTexCoord, push.normalTextureIndex, push.normalScale)
            : Ng;

        float primaryCloudShadow = 1.0;
        color = float4(pbr(P, N, Ng, albedoFactor, metallicFactor, roughnessFactor, push.transmissionFactor, push.emissiveColor.rgb, seed, primaryCloudShadow, SHADOW_CONE_SAMPLES), primaryCloudShadow);

        output.directColor = color;
        output.albedoMetallic = float4(albedoFactor, metallicFactor);
        output.normal = float4(N * 0.5 + 0.5, 1.0);
        output.roughness = float4(roughnessFactor, 0.0, 0.0, 1.0);
        output.rayLength = float4(10000.0, 0.0, 0.0, 0.0);
        
    } else if ((push.activeAttributes & 1u) != 0u) {
        color = globalTextures[push.albedoTextureIndex].Sample(vertIn.fragTexCoord);

        output.directColor = float4(color.rgb, 1.0);
        output.albedoMetallic = float4(color.rgb, 0.0);
        output.normal = float4(0.5, 1.0, 0.5, 1.0);
        output.roughness = float4(1.0, 0.0, 0.0, 0.0);
        output.rayLength = float4(10000.0, 0.0, 0.0, 0.0);
    } else {
        output.directColor = float4(push.baseColor.rgb + push.emissiveColor.rgb, 1.0);
        output.albedoMetallic = float4(push.baseColor.rgb, 0.0);
        output.normal = float4(0.5, 1.0, 0.5, 1.0);
        output.roughness = float4(1.0, 0.0, 0.0, 0.0);
        output.rayLength = float4(10000.0, 0.0, 0.0, 0.0);
    }

    // Motion vector calculation
    float4 prevClipPos = mul(camera.prevViewProj, float4(P, 1.0));
    float2 prevNDC = prevClipPos.xy / prevClipPos.w;
    float4 currClipPos = mul(camera.projNoJitter, mul(camera.view, float4(P, 1.0)));
    float2 currNDC = currClipPos.xy / currClipPos.w;
    
    // Convert NDC to UV (Vulkan: invert Y via -0.5)
    float2 prevUV = prevNDC * 0.5 + 0.5;
    float2 currUV = currNDC * 0.5 + 0.5;
    float2 motionVector = currUV - prevUV;

    output.motionVector = float4(motionVector, 0.0, 0.0);

    return output;
}