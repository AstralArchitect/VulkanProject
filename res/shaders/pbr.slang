#include "compute/cloud_common.slang"

struct VSInput {
    [[vk::location(0)]] float3 inPos;
    [[vk::location(1)]] float3 inNormal;
    [[vk::location(2)]] float2 inTexCoord;
};

struct VSOutput {
    float4 pos : SV_Position;
    float3 fragPos;
    float3 prevWorldPos;
    float3 fragNormal;
    float2 fragTexCoord;
};

struct CameraUBO {
    float4x4 view;
    float4x4 proj;
    float4x4 prevViewProj;
    float4 camPos;
    float time;
    float4 sunDir;
    float4 sunColor;
    //graphsim settings
    uint enableReflections;
    uint enableRtao;
    uint lightCount;
    uint frameCounter;
    float4x4 invViewProj;
};

struct Light {
    float4 posOrDir;
    float4 colorAndRadius;
    uint isSun;
    float range;
    float2 _padding;
};

struct InstanceData {
    float *vertexBuffer;
    uint *indexBuffer;
    float4 baseColor;
    float4 emissiveColor;
    float metallic;
    float roughness;
    float transmission;
    uint materialID;
    uint activeAttributes;
    uint vertexStrideWords;
    uint uvOffsetWords;
    uint normalOffsetWords;
};

[vk::binding(1, 1)] Sampler2D globalTextures[100];

[vk::binding(0, 0)] ConstantBuffer<CameraUBO> camera;
[vk::binding(1, 0)] RaytracingAccelerationStructure accelerationStructure;
[vk::binding(2, 0)] StructuredBuffer<InstanceData> instanceDataBuffer;
[vk::binding(3, 0)] SamplerCube prefilteredSkyMap;
[vk::binding(4, 0)] StructuredBuffer<Light> lightsBuffer;

struct ModelPushConstants {
    float4x4 model;
    float4x4 prevModel;
    uint albedoTextureIndex;
    uint rmTextureIndex;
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
    output.fragNormal = normalize(mul((float3x3)push.model, input.inNormal));
    output.fragTexCoord = input.inTexCoord;
    
    return output;
}

static const float constant = 1.0f;
static const float linear = 0.09f;
static const float quadratic = 0.032f;
static const float PI = 3.14159265359;
static const float EPSILON = 0.001f;
static const int SHADOW_CONE_SAMPLES = 1;
static const int MAX_ACTIVE_LIGHTS = 10;
static const float SUN_CONE_ANGLE = 0.00465f; // ~0.27° (demi-angle réel du soleil sur Terre)
static const float rtaoMaxDist = 3.0;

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

float3 fresnelSchlickRoughness(float cosTheta, float3 F0, float roughness)
{
    return F0 + (max(float3(1.0 - roughness, 1.0 - roughness, 1.0 - roughness), F0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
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


float3 sampleCosineHemisphere(float2 u) {
    float phi = 2.0 * PI * u.x;
    float r = sqrt(u.y);
    float x = r * cos(phi);
    float y = r * sin(phi);
    float z = sqrt(max(0.0, 1.0 - u.y));
    return float3(x, y, z);
}


float calculate_rtao(float3 P, float3 N, inout uint seed) {
    if (camera.enableRtao == 0) {
        return 1.0;
    }
    float3 T, B;
    getTangentSpace(N, T, B);

    float accumulatedVisibility = 0.0;
    const int rtaoSamples = 1;

    float2 u = float2(next_rand(seed), next_rand(seed));
        
    float3 localDir = sampleCosineHemisphere(u);
    float3 dir = normalize(orient_to_world(localDir, N, T, B));

    RayDesc ray;
    ray.Origin = P + N * 0.05;
    ray.Direction = dir;
    ray.TMin = 0.05;
    ray.TMax = rtaoMaxDist;

    RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_CULL_BACK_FACING_TRIANGLES> rq;
    let rayFlags = RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_CULL_BACK_FACING_TRIANGLES;

    rq.TraceRayInline(accelerationStructure, rayFlags, 0xFF, ray);

    while (rq.Proceed()) {}

    if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        float hitT = rq.CommittedRayT();
        accumulatedVisibility += saturate(hitT / rtaoMaxDist);
    } else {
        accumulatedVisibility += 1.0;
    }

    return accumulatedVisibility;
}


float3 shadow_intensity(float3 P, float3 N, float3 lightDir, float maxDist)
{
    float3 lightTransmissionColor = float3(1.0);
    float bias = 0.001; 
    float3 currentOrigin = P + N * bias;
    float3 dir = normalize(lightDir);

    for (int depth = 0; depth < 8; ++depth)
    {
        RayDesc shadowRayDesc;
        shadowRayDesc.Origin = currentOrigin;
        shadowRayDesc.Direction = dir;
        shadowRayDesc.TMin = 0.1;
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

float2 intersection_uv(uint instanceID, uint primIndex, float2 barycentric) {
    InstanceData inst = instanceDataBuffer[instanceID];

    uint i0 = inst.indexBuffer[primIndex * 3 + 0];
    uint i1 = inst.indexBuffer[primIndex * 3 + 1];
    uint i2 = inst.indexBuffer[primIndex * 3 + 2];

    uint base0 = i0 * inst.vertexStrideWords + inst.uvOffsetWords;
    uint base1 = i1 * inst.vertexStrideWords + inst.uvOffsetWords;
    uint base2 = i2 * inst.vertexStrideWords + inst.uvOffsetWords;

    float2 uv0 = float2(inst.vertexBuffer[base0], inst.vertexBuffer[base0 + 1]);
    float2 uv1 = float2(inst.vertexBuffer[base1], inst.vertexBuffer[base1 + 1]);
    float2 uv2 = float2(inst.vertexBuffer[base2], inst.vertexBuffer[base2 + 1]);

    float3 bary = float3(1.0 - barycentric.x - barycentric.y, barycentric.x, barycentric.y);
    return uv0 * bary.x + uv1 * bary.y + uv2 * bary.z;
}

float3 intersection_normal(uint instanceID, uint primIndex, float2 barycentric) {
    InstanceData inst = instanceDataBuffer[instanceID];

    // Les indices des 3 sommets du triangle
    uint i0 = inst.indexBuffer[primIndex * 3 + 0];
    uint i1 = inst.indexBuffer[primIndex * 3 + 1];
    uint i2 = inst.indexBuffer[primIndex * 3 + 2];

    // Calcule des positions mémoire de base pour la normale de chaque sommet
    uint base0 = i0 * inst.vertexStrideWords + inst.normalOffsetWords;
    uint base1 = i1 * inst.vertexStrideWords + inst.normalOffsetWords;
    uint base2 = i2 * inst.vertexStrideWords + inst.normalOffsetWords;

    // Lecture des composantes X, Y, Z pour chaque normale
    float3 n0 = float3(inst.vertexBuffer[base0], inst.vertexBuffer[base0 + 1], inst.vertexBuffer[base0 + 2]);
    float3 n1 = float3(inst.vertexBuffer[base1], inst.vertexBuffer[base1 + 1], inst.vertexBuffer[base1 + 2]);
    float3 n2 = float3(inst.vertexBuffer[base2], inst.vertexBuffer[base2 + 1], inst.vertexBuffer[base2 + 2]);

    // Interpolation à l'aide des coordonnées barycentriques
    float3 bary = float3(1.0 - barycentric.x - barycentric.y, barycentric.x, barycentric.y);
    return normalize(n0 * bary.x + n1 * bary.y + n2 * bary.z);
}

uint pcg_hash(uint seed) {
    uint state = seed * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float next_rand(inout uint seed) {
    seed = pcg_hash(seed);
    return float(seed) / 4294967296.0;
}

uint init_rand(uint x, uint y, float time) {
    uint frameCounter = uint(time * 60.0);
    uint seed = x + y * 1973u + frameCounter * 9277u;
    seed = (seed ^ 61) ^ (seed >> 16);
    seed *= 9;
    seed = seed ^ (seed >> 4);
    seed *= 0x27d4eb2d;
    seed = seed ^ (seed >> 15);
    return seed;
}

float3 ImportanceSampleGGX(float2 Xi, float roughness) {
    float alpha = roughness * roughness;
    float alpha2 = alpha * alpha;

    float phi = 2.0 * PI * Xi.x;
    float cosTheta = sqrt(max((1.0 - Xi.y) / (1.0 + (alpha2 - 1.0) * Xi.y), 0.0));
    float sinTheta = sqrt(max(1.0 - cosTheta * cosTheta, 0.0));

    float3 H;
    H.x = sinTheta * cos(phi);
    H.y = sinTheta * sin(phi);
    H.z = cosTheta;

    return H;
}

void getTangentSpace(float3 N, out float3 T, out float3 B) {
    float3 up = abs(N.z) < 0.999 ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    T = normalize(cross(up, N));
    B = cross(N, T);
}

float3 orient_to_world(float3 H_local, float3 N, float3 T, float3 B) {
    return H_local.x * T + H_local.y * B + H_local.z * N;
}

float3 sampleCone(float3 L, float coneAngle, inout uint seed) {
    if (coneAngle <= 0.0) {
        return L;
    }

    float3 T, B;
    getTangentSpace(L, T, B);

    float r = sqrt(next_rand(seed));
    float theta = next_rand(seed) * 2.0 * PI;
    float sin_angle = r * sin(min(coneAngle, PI * 0.5));
    float cos_angle = sqrt(max(0.0, 1.0 - sin_angle * sin_angle));

    float3 offset = float3(cos(theta) * sin_angle, sin(theta) * sin_angle, cos_angle);
    return normalize(orient_to_world(offset, L, T, B));
}

float3 pbr(float3 P, float3 N, float3 albedoFactor, float metallicFactor, float roughnessFactor, float transmission, float3 emission, inout uint seed, out float outSkyVisibility, int numShadowSamples = SHADOW_CONE_SAMPLES) {
    float3 V = normalize(camera.camPos.xyz - P);

    int topIdx[MAX_ACTIVE_LIGHTS];
    float topScore[MAX_ACTIVE_LIGHTS];
    float topCloudShadow[MAX_ACTIVE_LIGHTS];
    for (int k = 0; k < MAX_ACTIVE_LIGHTS; ++k) {
        topIdx[k] = -1;
        topScore[k] = -1.0;
        topCloudShadow[k] = 1.0;
    }
    for (uint i = 0; i < camera.lightCount; ++i) {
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
        if (dot(N, L_sample) <= 0.001) {
            shadowColor = float3(1.0);
        } else if (maxDist > 0.1) {
            shadowColor = shadow_intensity(P, N, L_sample, maxDist);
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

    float skyVisibility = calculate_rtao(P, N, seed);
    outSkyVisibility = skyVisibility;

    // Calcul irradiance
    float3 irradiance = prefilteredSkyMap.SampleLevel(N, 6.0).rgb;
    
    // Calcul PBR Diffus
    float3 F0_amb = lerp(float3(0.04), albedoFactor, metallicFactor);
    float3 F_amb = fresnelSchlickRoughness(max(dot(N, V), 0.0), F0_amb, roughnessFactor);
    float3 kS_amb = F_amb;
    float3 kD_amb = (float3(1.0) - kS_amb) * (1.0 - metallicFactor);
    float3 ambientDiffuse = kD_amb * albedoFactor * irradiance * skyVisibility;

    return Lo + ambientDiffuse + emission;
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
    uint seed = init_rand(uint(vertIn.pos.x), uint(vertIn.pos.y), camera.time);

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

            metallicFactor = metallicRoughnessFactor.z;
            roughnessFactor = metallicRoughnessFactor.y;
        } else {
            metallicFactor = push.metallicFactor;
            roughnessFactor = push.roughnessFactor;
        }

        float3 N = normalize(vertIn.fragNormal);

        float skyVisibility = 1.0;
        color = float4(pbr(P, N, albedoFactor, metallicFactor, roughnessFactor, push.transmissionFactor, push.emissiveColor.rgb, seed, skyVisibility, SHADOW_CONE_SAMPLES), 1.f);

        output.directColor = color;
        output.albedoMetallic = float4(albedoFactor, metallicFactor);
        output.normal = float4(N * 0.5 + 0.5, skyVisibility);
        output.roughness = float4(roughnessFactor, 0.0, 0.0, 0.0);
        output.rayLength = float4(10000.0, 0.0, 0.0, 0.0);
        
    } else if ((push.activeAttributes & 1u) != 0u) {
        color = globalTextures[push.albedoTextureIndex].Sample(vertIn.fragTexCoord);

        output.directColor = color;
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
    float4 prevClipPos = mul(camera.prevViewProj, float4(vertIn.prevWorldPos, 1.0));
    float2 prevNDC = prevClipPos.xy / prevClipPos.w;
    float4 currClipPos = mul(camera.proj, mul(camera.view, float4(P, 1.0)));
    float2 currNDC = currClipPos.xy / currClipPos.w;
    
    // Convert NDC to UV (Vulkan: invert Y via -0.5)
    float2 prevUV = prevNDC * 0.5 + 0.5;
    float2 currUV = currNDC * 0.5 + 0.5;
    float2 motionVector = currUV - prevUV;

    output.motionVector = float4(motionVector, 0.0, 0.0);

    return output;
}