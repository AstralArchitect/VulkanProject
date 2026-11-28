#pragma once

#include <cstdint>
#include <vector>

#include <NRD.h>

#include "reconstruction_backend.hh"
#include "render_targets.hh"

class NRDMgr {
public:
    static constexpr nrd::Identifier kDiffuseDenoiserId = 0;
    static constexpr nrd::Identifier kShadowDenoiserId = 1;

    NRDMgr(
        vk::raii::Device& device,
        vk::raii::PhysicalDevice& physicalDevice,
        uint32_t width,
        uint32_t height,
        uint32_t maxFramesInFlight = 2);

    ~NRDMgr();

    NRDMgr(const NRDMgr&) = delete;
    NRDMgr& operator=(const NRDMgr&) = delete;

    void dispatch(
        vk::raii::CommandBuffer& cmd,
        const FrameContext& ctx,
        RenderTargets& rt,
        bool denoiseDiffuse = true,
        bool denoiseShadow = true);

    void requestReset() { m_needReset = true; }

    nrd::ReblurSettings& getReblurSettings() { return m_reblurSettings; }
    const nrd::ReblurSettings& getReblurSettings() const { return m_reblurSettings; }

    nrd::SigmaSettings& getSigmaSettings() { return m_sigmaSettings; }
    const nrd::SigmaSettings& getSigmaSettings() const { return m_sigmaSettings; }

    float& getSplitScreen() { return m_splitScreen; }
    float getSplitScreen() const { return m_splitScreen; }

private:
    static vk::Format toVkFormat(nrd::Format format);
    static vk::DeviceSize alignUp(vk::DeviceSize value, vk::DeviceSize alignment);

    void createTexturePools();
    void createSamplersAndConstantBuffer();
    void createPipelines();
    void createPerFrameDescriptorPools();
    TrackedImage* resolveResource(const nrd::ResourceDesc& resDesc, RenderTargets& rt);

    vk::raii::Device* m_device = nullptr;
    vk::raii::PhysicalDevice* m_physicalDevice = nullptr;

    uint32_t m_width = 0;
    uint32_t m_height = 0;
    uint32_t m_maxFramesInFlight = 2;

    nrd::Instance* m_instance = nullptr;
    nrd::ReblurSettings m_reblurSettings{};
    nrd::SigmaSettings m_sigmaSettings{};
    float m_splitScreen = 0.0f;
    bool m_needReset = true;

    std::vector<TrackedImage> m_permanentPool;
    std::vector<TrackedImage> m_transientPool;

    std::vector<vk::raii::Sampler> m_samplers;

    vk::raii::Buffer m_cbBuffer = nullptr;
    vk::raii::DeviceMemory m_cbMemory = nullptr;
    void* m_cbMapped = nullptr;
    vk::DeviceSize m_cbSlotSize = 0;
    uint32_t m_maxDispatchesPerFrame = 0;

    vk::raii::DescriptorSetLayout m_set1Layout = nullptr;
    vk::raii::DescriptorPool m_set1Pool = nullptr;
    vk::raii::DescriptorSet m_set1 = nullptr;

    std::vector<vk::raii::DescriptorSetLayout> m_set0Layouts;
    std::vector<vk::raii::PipelineLayout> m_pipelineLayouts;
    std::vector<vk::raii::Pipeline> m_pipelines;

    std::vector<vk::raii::DescriptorPool> m_framePools;
    std::vector<std::vector<vk::raii::DescriptorSet>> m_frameSets;
};
