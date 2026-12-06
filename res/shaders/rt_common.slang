#pragma once

static const float PI = 3.14159265359;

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
    float4x4 projNoJitter;        // Projection Vulkan SANS jitter (pour Motion Vectors)
    float4x4 invViewProjNoJitter; // Optionnel si tu veux reconstruire P non-jitteré
    float2 jitterOffset;         // Jitter sub-pixel courant [-0.5, +0.5]
    uint fullResReflections;               // 1 en mode DLSS-RR, 0 en mode FFX (blocs 2x2)
    uint _padDlss;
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
    uint normalTextureIndex;
    float normalScale;
    uint tangentOffsetWords;
    uint _padding;
};

// Set 0 : Ressources globales scène
[vk::binding(0, 0)] ConstantBuffer<CameraUBO> camera;
[vk::binding(1, 0)] RaytracingAccelerationStructure accelerationStructure;
[vk::binding(2, 0)] StructuredBuffer<InstanceData> instanceDataBuffer;
[vk::binding(3, 0)] SamplerCube prefilteredSkyMap;
[vk::binding(4, 0)] StructuredBuffer<Light> lightsBuffer;

// Set 1 : Textures bindless
[vk::binding(1, 1)] Sampler2D globalTextures[100];

uint pcg_hash(uint seed) {
    uint state = seed * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float next_rand(inout uint seed) {
    seed = pcg_hash(seed);
    return float(seed) / 4294967296.0;
}

uint init_rand(uint x, uint y, uint frameCounter) {
    uint seed = x + y * 1973u + frameCounter * 9277u;
    seed = (seed ^ 61u) ^ (seed >> 16u);
    seed *= 9u;
    seed = seed ^ (seed >> 4u);
    seed *= 0x27d4eb2du;
    seed = seed ^ (seed >> 15u);
    return seed;
}

float3 fresnelSchlickRoughness(float cosTheta, float3 F0, float roughness) {
    return F0 + (max(float3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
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

float3 ImportanceSampleGGX(float2 Xi, float roughness) {
    float alpha = roughness * roughness;
    float alpha2 = alpha * alpha;
    float phi = 2.0 * PI * Xi.x;
    float cosTheta = sqrt(max((1.0 - Xi.y) / (1.0 + (alpha2 - 1.0) * Xi.y), 0.0));
    float sinTheta = sqrt(max(1.0 - cosTheta * cosTheta, 0.0));
    return float3(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta);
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
    uint i0 = inst.indexBuffer[primIndex * 3 + 0];
    uint i1 = inst.indexBuffer[primIndex * 3 + 1];
    uint i2 = inst.indexBuffer[primIndex * 3 + 2];

    uint base0 = i0 * inst.vertexStrideWords + inst.normalOffsetWords;
    uint base1 = i1 * inst.vertexStrideWords + inst.normalOffsetWords;
    uint base2 = i2 * inst.vertexStrideWords + inst.normalOffsetWords;

    float3 n0 = float3(inst.vertexBuffer[base0], inst.vertexBuffer[base0 + 1], inst.vertexBuffer[base0 + 2]);
    float3 n1 = float3(inst.vertexBuffer[base1], inst.vertexBuffer[base1 + 1], inst.vertexBuffer[base1 + 2]);
    float3 n2 = float3(inst.vertexBuffer[base2], inst.vertexBuffer[base2 + 1], inst.vertexBuffer[base2 + 2]);

    float3 bary = float3(1.0 - barycentric.x - barycentric.y, barycentric.x, barycentric.y);
    return normalize(n0 * bary.x + n1 * bary.y + n2 * bary.z);
}

float3x3 computeNormalMatrix(float3x3 model3x3, out float det) {
    float3x3 normalMat = float3x3(
        cross(model3x3[1], model3x3[2]),
        cross(model3x3[2], model3x3[0]),
        cross(model3x3[0], model3x3[1])
    );
    det = dot(model3x3[0], normalMat[0]);
    return normalMat;
}

float4 intersection_tangent(uint instanceID, uint primIndex, float2 barycentric) {
    InstanceData inst = instanceDataBuffer[instanceID];
    uint i0 = inst.indexBuffer[primIndex * 3 + 0];
    uint i1 = inst.indexBuffer[primIndex * 3 + 1];
    uint i2 = inst.indexBuffer[primIndex * 3 + 2];

    uint base0 = i0 * inst.vertexStrideWords + inst.tangentOffsetWords;
    uint base1 = i1 * inst.vertexStrideWords + inst.tangentOffsetWords;
    uint base2 = i2 * inst.vertexStrideWords + inst.tangentOffsetWords;

    float4 t0 = float4(inst.vertexBuffer[base0], inst.vertexBuffer[base0 + 1], inst.vertexBuffer[base0 + 2], inst.vertexBuffer[base0 + 3]);
    float4 t1 = float4(inst.vertexBuffer[base1], inst.vertexBuffer[base1 + 1], inst.vertexBuffer[base1 + 2], inst.vertexBuffer[base1 + 3]);
    float4 t2 = float4(inst.vertexBuffer[base2], inst.vertexBuffer[base2 + 1], inst.vertexBuffer[base2 + 2], inst.vertexBuffer[base2 + 3]);

    float3 bary = float3(1.0 - barycentric.x - barycentric.y, barycentric.x, barycentric.y);
    float3 tXYZ = t0.xyz * bary.x + t1.xyz * bary.y + t2.xyz * bary.z;
    return float4(tXYZ, t0.w);
}

float3 intersection_shading_normal(uint instanceID, uint primIndex, float2 barycentric, float3x4 objectToWorld, float2 uv, float mipLevel, out float3 outNg) {
    InstanceData inst = instanceDataBuffer[instanceID];
    float3 nObj = intersection_normal(instanceID, primIndex, barycentric);

    float3x3 model3x3 = float3x3(objectToWorld[0].xyz, objectToWorld[1].xyz, objectToWorld[2].xyz);
    float det;
    float3x3 normalMat = computeNormalMatrix(model3x3, det);
    float3 nWorld = mul(normalMat, nObj);
    if (det < 0.0) {
        nWorld = -nWorld;
    }
    outNg = (dot(nWorld, nWorld) > 1e-10) ? normalize(nWorld) : float3(0.0, 1.0, 0.0);

    if ((inst.activeAttributes & 8u) != 0u) {
        float4 tObj = intersection_tangent(instanceID, primIndex, barycentric);
        if (dot(tObj.xyz, tObj.xyz) > 0.01 && abs(tObj.w) > 0.5) {
            float3 tWorld = mul(model3x3, tObj.xyz);
            float3 tOrtho = tWorld - dot(tWorld, outNg) * outNg;
            if (dot(tOrtho, tOrtho) > 1e-8) {
                float3 T = normalize(tOrtho);
                float tangentSign = (det < 0.0) ? -tObj.w : tObj.w;
                float3 B = cross(outNg, T) * tangentSign;

                float3 mapN = globalTextures[inst.normalTextureIndex].SampleLevel(uv, mipLevel).xyz * 2.0 - 1.0;
                mapN.xy *= inst.normalScale;
                float mLenSq = dot(mapN, mapN);
                mapN = (mLenSq > 1e-10) ? (mapN * rsqrt(mLenSq)) : float3(0.0, 0.0, 1.0);

                float3 mappedN = T * mapN.x + B * mapN.y + outNg * mapN.z;
                if (dot(mappedN, mappedN) > 1e-10) {
                    return normalize(mappedN);
                }
            }
        }
    }

    return outNg;
}

float traceSimpleShadow(float3 P, float3 N, float3 L, float maxDist) {
    if (dot(N, L) <= 0.001 || maxDist <= 0.1) return 1.0;

    RayDesc ray;
    ray.Origin = P + N * 0.02;
    ray.Direction = L;
    ray.TMin = 0.05;
    ray.TMax = maxDist;

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> sq;
    sq.TraceRayInline(
        accelerationStructure,
        RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES,
        0xFF,
        ray
    );
    while (sq.Proceed()) {}

    return (sq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ? 1.0 : 0.0;
}

float3 reconstructWorldPos(int2 pixel, float depth, uint2 screenSize) {
    float2 uv = (float2(pixel) + 0.5) / float2(screenSize);
    float2 ndc = uv * 2.0 - 1.0;
    float4 worldPos = mul(camera.invViewProj, float4(ndc, depth, 1.0));
    return worldPos.xyz / worldPos.w;
}

float3 sampleCosineHemisphere(float2 u) {
    float phi = 2.0 * PI * u.x;
    float r = sqrt(u.y);
    float x = r * cos(phi);
    float y = r * sin(phi);
    float z = sqrt(max(0.0, 1.0 - u.y));
    return float3(x, y, z);
}

float3 shadeReflectionHit(float3 P, float3 N, float3 Ng, float3 albedo, float metallic, float3 emissive) {
    int bestIdx = -1;
    float bestScore = 0.0;
    float3 bestL = float3(0.0, 1.0, 0.0);
    float bestAtten = 0.0;
    float bestMaxDist = 10000.0;

    for (uint i = 0; i < camera.lightCount; ++i) {
        Light light = lightsBuffer[i];
        float3 L;
        float atten;
        float maxDist;

        if (light.isSun == 1) {
            L = normalize(light.posOrDir.xyz);
            atten = 1.0;
            maxDist = 10000.0;
        } else {
            float3 toLight = light.posOrDir.xyz - P;
            float dist = length(toLight);
            if (light.range > 0.0 && dist > light.range) continue;
            L = toLight / max(dist, 0.0001);
            float radius = light.colorAndRadius.w;
            atten = 1.0 / max(dist * dist, radius * radius);
            maxDist = dist - radius - 0.02;
        }

        float NdotL = max(dot(N, L), 0.0);
        if (NdotL <= 0.001) continue;

        float score = dot(light.colorAndRadius.rgb, float3(0.2126, 0.7152, 0.0722)) * atten * NdotL;
        if (score > bestScore) {
            bestScore = score;
            bestIdx = int(i);
            bestL = L;
            bestAtten = atten;
            bestMaxDist = maxDist;
        }
    }

    float3 direct = float3(0.0);
    if (bestIdx != -1) {
        Light light = lightsBuffer[bestIdx];
        float occluded = traceSimpleShadow(P, Ng, bestL, bestMaxDist);
        float NdotL = max(dot(N, bestL), 0.0);
        float3 kD = (1.0 - metallic) * (albedo / PI);
        direct = kD * light.colorAndRadius.rgb * bestAtten * NdotL * (1.0 - occluded);
    }

    float3 irradiance = prefilteredSkyMap.SampleLevel(N, 5.0).rgb;
    float3 ambient = (1.0 - metallic) * albedo * irradiance * 0.5;

    return direct + ambient + emissive;
}