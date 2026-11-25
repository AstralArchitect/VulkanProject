#pragma once

#include <cstdint>
#include <glm/glm.hpp>

#include "render_targets.hh"

struct FrameContext {
    uint32_t frameIndex = 0;
    uint32_t swapchainImageIndex = 0;
    vk::ImageView swapchainImageView = nullptr;
    vk::Buffer cameraUniformBuffer = nullptr;

    bool enableReflections = true;
    bool enableRtao = true;
    bool isMenuOpen = false;

    uint32_t frameCounter = 0;
    glm::mat4 view{1.0f};
    glm::mat4 proj{1.0f};
    glm::mat4 prevViewProj{1.0f};
};

// Interface commune permettant de basculer entre :
// - Mode modulaire sans DLSS (NRD GI + FFX Reflections + FFX Shadows + Composition)
// - Mode DLSS 3.5+ (PreDLSSCombine + DLSS Ray Reconstruction / Super Resolution)
class IReconstructionBackend {
public:
    virtual ~IReconstructionBackend() = default;

    virtual const char* getName() const = 0;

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

    virtual void renderDebugUI() {}
};
