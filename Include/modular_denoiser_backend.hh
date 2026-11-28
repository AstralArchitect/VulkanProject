#pragma once

#include <memory>
#include <vector>

#include "ffx-mgr.hh"
#include "nrd_mgr.hpp"
#include "reconstruction_backend.hh"

class ModularDenoiserBackend final : public IReconstructionBackend {
public:
    ModularDenoiserBackend(
        vk::raii::Device& device,
        vk::raii::PhysicalDevice& physicalDevice,
        vk::raii::CommandPool& commandPool,
        vk::raii::Queue& graphicsQueue);

    ~ModularDenoiserBackend() override;

    const char* getName() const override { return "Modulaire (FFX + NRD)"; }

    void resize(
        vk::Extent2D renderExtent,
        vk::Extent2D displayExtent,
        const RenderTargets& rt,
        uint32_t swapchainImageCount) override;

    void updateFrameConstants(const FrameContext& ctx) override;

    void execute(
        vk::raii::CommandBuffer& cmd,
        const FrameContext& ctx,
        RenderTargets& rt) override;

    void renderDebugUI() override;

private:
    void initFfx(vk::Extent2D renderExtent, const RenderTargets& rt);
    void createCompositionResources(uint32_t swapchainImageCount);
    void updateCompositionDescriptorSet(const FrameContext& ctx, const RenderTargets& rt);

    vk::raii::Device* device = nullptr;
    vk::raii::PhysicalDevice* physicalDevice = nullptr;
    vk::raii::CommandPool* commandPool = nullptr;
    vk::raii::Queue* graphicsQueue = nullptr;

    vk::Extent2D m_renderExtent{0, 0};
    vk::Extent2D m_displayExtent{0, 0};

    std::unique_ptr<FFXMgr> ffxMgr;
    int ffxMaxSamples = 16;
    float ffxTemporalStability = 1.0f;

    std::unique_ptr<NRDMgr> nrdMgr;
    nrd::ReblurSettings nrdReblurSettings{};
    nrd::SigmaSettings nrdSigmaSettings{};
    float nrdSplitScreen = 0.0f;
    bool showRawGI = false;
    bool showRawShadow = false;
    bool prevHasPrimaryLight = false;

    vk::raii::DescriptorPool compositionDescriptorPool = nullptr;
    vk::raii::DescriptorSetLayout compositionDescriptorSetLayout = nullptr;
    vk::raii::PipelineLayout compositionPipelineLayout = nullptr;
    vk::raii::Pipeline compositionPipeline = nullptr;
    std::vector<vk::raii::DescriptorSet> compositionDescriptorSets;
};
