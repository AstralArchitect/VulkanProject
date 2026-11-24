#include "compute/cloud_common.slang"
#include "rt_common.slang"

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
static const float EPSILON = 0.001f;
static const int SHADOW_CONE_SAMPLES = 1;
static const int MAX_ACTIVE_LIGHTS = 10;
static const float SUN_CONE_ANGLE = 0.00465f; // ~0.27° (demi-angle réel du soleil sur Terre)
static const float rtaoMaxDist = 50.0;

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


float3 sampleCosineHemisphere(float2 u) {
    float phi = 2.0 * PI * u.x;
    float r = sqrt(u.y);
    float x = r * cos(phi);
    float y = r * sin(phi);
    float z = sqrt(max(0.0, 1.0 - u.y));
    return float3(x, y, z);
}

float3 calculate_gi(float3 P, float3 N, inout uint seed) {
    if (camera.enableRtao == 0) {
        return 1.0;
    }
    float3 T, B;
    getTangentSpace(N, T, B);

    float3 accumulatedIndirectDiffuse = float3(0.0);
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
        uint instanceID = rq.CommittedRayInstanceCustomIndex() + rq.CommittedGeometryIndex();
        uint primIndex = rq.CommittedPrimitiveIndex();
        float2 bary = rq.CommittedTriangleBarycentrics();

        float hitT = rq.CommittedRayT();
        float3 hitPos = ray.Origin + hitT * ray.Direction;

        InstanceData inst = instanceDataBuffer[instanceID];

        float3 hitAlbedo;
        if ((inst.activeAttributes & 1u) != 0u) {
            float2 uv = intersection_uv(instanceID, primIndex, bary);
            // Passe le mip à 3.0 ou 4.0 si tes textures ont des mipmaps (meilleur cache + moins de bruit)
            hitAlbedo = globalTextures[inst.materialID].SampleLevel(uv, 0).rgb;
        } else {
            hitAlbedo = inst.baseColor.rgb;
        }

        float3 hitColor;
        if ((inst.activeAttributes & 4u) != 0u) {
            float3 hitN = intersection_normal(instanceID, primIndex, bary);
            if (dot(hitN, ray.Direction) > 0.0) {
                hitN = -hitN;
            }
            hitColor = shadeReflectionHit(hitPos, hitN, hitAlbedo, inst.metallic, inst.emissiveColor.rgb);
        } else {
            hitColor = hitAlbedo + inst.emissiveColor.rgb;
        }

        // Anti-firefly (plus strict que sur les reflets car la GI diffuse à 1 spp est très sensible)
        float max_radiance = 10.0;
        float lum = dot(hitColor, float3(0.2126, 0.7152, 0.0722));
        if (lum > max_radiance) {
            hitColor *= max_radiance / max(lum, 0.001);
        }

        accumulatedIndirectDiffuse += hitColor;
    } else {
        accumulatedIndirectDiffuse += prefilteredSkyMap.SampleLevel(dir, 5.0).rgb;
    }

    return accumulatedIndirectDiffuse;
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

float3 pbr(float3 P, float3 N, float3 albedoFactor, float metallicFactor, float roughnessFactor, float transmission, float3 emission, inout uint seed, out float3 gi, int numShadowSamples = SHADOW_CONE_SAMPLES) {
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

    gi = calculate_gi(P, N, seed);
    
    // Calcul PBR Diffus
    float3 F0_amb = lerp(float3(0.04), albedoFactor, metallicFactor);
    float3 F_amb = fresnelSchlickRoughness(max(dot(N, V), 0.0), F0_amb, roughnessFactor);
    float3 kS_amb = F_amb;
    float3 kD_amb = (float3(1.0) - kS_amb) * (1.0 - metallicFactor);
    float3 ambientDiffuse = kD_amb * albedoFactor * gi;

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

            metallicFactor = metallicRoughnessFactor.z;
            roughnessFactor = metallicRoughnessFactor.y;
        } else {
            metallicFactor = push.metallicFactor;
            roughnessFactor = push.roughnessFactor;
        }

        float3 N = normalize(vertIn.fragNormal);

        float3 gi = float3(1.0);
        color = float4(pbr(P, N, albedoFactor, metallicFactor, roughnessFactor, push.transmissionFactor, push.emissiveColor.rgb, seed, gi, SHADOW_CONE_SAMPLES), 1.f);

        output.directColor = color;
        output.albedoMetallic = float4(albedoFactor, metallicFactor);
        output.normal = float4(N * 0.5 + 0.5, gi.x);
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