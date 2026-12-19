#pragma once

#include <cstdint>
#include <glm/glm.hpp>

#include "render_targets.hh"

struct FrameContext {
    uint32_t frameIndex = 0;
    uint32_t swapchainImageIndex = 0;
    vk::ImageView swapchainImageView = nullptr;
    vk::Buffer cameraUniformBuffer = nullptr;
    vk::Buffer lightBuffer = nullptr;

    bool isMenuOpen = false;
    bool hasPrimaryDirectionalLight = false;

    uint32_t frameCounter = 0;
    glm::vec3 primaryLightDir{0.0f, 1.0f, 0.0f};
    glm::mat4 view{1.0f};
    glm::mat4 proj{1.0f};
    glm::mat4 prevViewProj{1.0f};
    glm::mat4 prevView{1.0f};
    glm::mat4 prevProj{1.0f};
    float deltaTimeMs = 16.66f; // deltaTime * 1000.0f

    glm::mat4 projNoJitter{1.0f};
    glm::mat4 prevProjNoJitter{1.0f};
    glm::vec2 jitterOffset{0.0f, 0.0f}; // Decalage subpixel exprime en pixels
    float cameraNear = 0.1f;
    float cameraFar = 1500.0f;
    float cameraFovAngleVertical = 0.785398163f;
    bool resetHistory = false;
};

// Interface commune permettant de basculer entre :
// - Mode modulaire sans DLSS (NRD GI + FFX Reflections + FFX Shadows + Composition)
// - Mode DLSS 3.5+ (PreDLSSCombine + DLSS Ray Reconstruction / Super Resolution)
class IReconstructionBackend {
public:
    virtual ~IReconstructionBackend() = default;

    virtual const char* getName() const = 0;

    virtual bool isAvailable() const { return true; }

    // true si execute() écrit directement dans ctx.swapchainImageView (ex. DLSS-RR)
    // false si execute() écrit dans rt.opaqueSceneHDR et laisse VulkanApp faire le tonemapping
    virtual bool writesFinalSwapchain() const { return false; }

    // Optionnel : passe exécutée AVANT la passe forward transmissive pour remplir rt.opaqueSceneHDR
    // (utilisée par DLSS-RR pour assembler la scène HDR bruitée avant réfraction + DLSSD)
    virtual void preTransmissivePass(
        vk::raii::CommandBuffer& /*cmd*/,
        const FrameContext& /*ctx*/,
        RenderTargets& /*rt*/) {}

    virtual void resize(
        vk::Extent2D renderExtent,
        vk::Extent2D displayExtent,
        const RenderTargets& rt,
        uint32_t swapchainImageCount) = 0;

    virtual void updateFrameConstants(const FrameContext& ctx) = 0;

    virtual void execute(
        vk::raii::CommandBuffer& cmd,
        const FrameContext& ctx,
        RenderTargets& rt) = 0;

    // Optionnel : passe exécutée après les transmissifs et avant le tonemap.
    virtual void postTransmissivePass(
        vk::raii::CommandBuffer& /*cmd*/,
        const FrameContext& /*ctx*/,
        RenderTargets& /*rt*/) {}

    // Source HDR à tonemapper. Les backends temporels peuvent fournir une
    // image déjà à displayExtent, évitant ainsi un second upscale spatial.
    virtual TrackedImage* getTonemapSource(RenderTargets& rt) {
        return &rt.opaqueSceneHDR;
    }

    virtual void renderDebugUI() {}
};
