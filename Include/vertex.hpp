#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#define GLM_ENABLE_EXPERIMENTAL
#include <glm/gtx/hash.hpp>

struct UniformBufferObject
{
    glm::mat4 model;
    glm::mat4 view;
    glm::mat4 proj;
};

struct Vertex {
    glm::vec4 pos;       // xyz + padding
    glm::vec4 normal;    // xyz + padding
    glm::vec4 uv;        // xy + padding
    glm::uvec4 joints;
    glm::vec4 weights;
    glm::vec4 tangent;   // xyz + bitangent handedness w
};
static_assert(sizeof(Vertex) == 96, "Vertex must be 96 bytes");

struct MeshPushConstants {
    glm::mat4 modelMatrix;
    glm::mat4 prevModel;
    uint32_t albedoTextureIndex;
    uint32_t rmTextureIndex;
    uint32_t normalTextureIndex;
    float normalScale;
    alignas(16) glm::vec4 baseColor;
    alignas(16) glm::vec4 emissiveColor;
    float metallicFactor;
    float roughnessFactor;
    float transmissionFactor;
    uint32_t activeAttributes;
};
static_assert(sizeof(MeshPushConstants) == 192, "MeshPushConstants must be 192 bytes");

struct alignas(16) InstanceData {
    uint64_t vertexBufferAddress;
    uint64_t indexBufferAddress;
    glm::vec4 baseColor;
    alignas(16) glm::vec4 emissiveColor;
    float metallic;
    float roughness;
    float transmission;
    uint32_t materialID;
    uint32_t activeAttributes;
    uint32_t vertexStrideWords;
    uint32_t uvOffsetWords;
    uint32_t normalOffsetWords;
    uint32_t normalTextureIndex;
    float normalScale;
    uint32_t tangentOffsetWords;
    uint32_t _padding;
};
static_assert(sizeof(InstanceData) == 96, "InstanceData must be 96 bytes");

struct Light {
    alignas(16) glm::vec4 posOrDir;
    alignas(16) glm::vec4 colorAndRadius;
    uint32_t isSun;
    float range;
    glm::vec2 _padding;
};