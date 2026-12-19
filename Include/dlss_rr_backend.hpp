#pragma once

#include <cstdint>
#include <vulkan/vulkan.h>

#include "reconstruction_backend.hh"

#include <nvsdk_ngx.h>
#include <nvsdk_ngx_vk.h>
#include <nvsdk_ngx_defs_dlssd.h>
#include <nvsdk_ngx_helpers_vk.h>
#include <nvsdk_ngx_helpers_dlssd_vk.h>

enum class DlssQualityMode : int {
    DLAA = 0,
    Quality = 1,
    Balanced = 2,
    Performance = 3,
    UltraPerformance = 4
};

// Presets DLSS-RR disponibles dans le SDK NGX 310.9+
// (NVIDIA a retiré les anciens presets CNN A/B/C depuis 310.4.0)
enum class DlssModelPreset : int {
    DLSS_4_5 = 0, // Preset F : DLSS 4.5 Ray Reconstruction 2 (RR2)
    DLSS_4_0 = 1, // Preset E : DLSS 4.0 Transformer (RR1 rev. E)
    DLSS_3_5 = 2  // Preset D : DLSS 3.5 / RR1 (Transformer rev. D, le plus proche de l'original)
};

class DlssRRBackend final : public IReconstructionBackend {
public:
    DlssRRBackend(
        vk::raii::Instance& instance,
        vk::raii::PhysicalDevice& physicalDevice,
        vk::raii::Device& device,
        vk::raii::CommandPool& commandPool,
        vk::raii::Queue& graphicsQueue);

    ~DlssRRBackend() override;

    const char* getName() const override { return "NVIDIA DLSS 3.5+ Ray Reconstruction"; }

    bool writesFinalSwapchain() const override { return true; }

    void preTransmissivePass(
        vk::raii::CommandBuffer& cmd,
        const FrameContext& ctx,
        RenderTargets& rt) override;

    bool isAvailable() const override { return m_ngxInitialized && m_dlssdAvailable; }

    // Calcule la résolution de rendu interne optimale pour une résolution d'affichage donnée
    vk::Extent2D queryOptimalRenderExtent(vk::Extent2D displayExtent, DlssQualityMode mode) const;

    DlssQualityMode getQualityMode() const { return m_qualityMode; }
    void setQualityMode(DlssQualityMode mode) { m_qualityMode = mode; m_needReset = true; }

    DlssModelPreset getModelPreset() const { return m_modelPreset; }
    void setModelPreset(DlssModelPreset preset) { m_modelPreset = preset; m_needReset = true; }

    bool consumeConfigChanged() { bool v = m_configChangedFromUI; m_configChangedFromUI = false; return v; }

    void resize(
        vk::Extent2D renderExtent,
        vk::Extent2D displayExtent,
        const RenderTargets& rt,
        uint32_t swapchainImageCount) override;

    void updateFrameConstants(const FrameContext& ctx) override {}

    void execute(
        vk::raii::CommandBuffer& cmd,
        const FrameContext& ctx,
        RenderTargets& rt) override;

    void renderDebugUI() override;

private:
    static NVSDK_NGX_PerfQuality_Value toNgxQuality(DlssQualityMode mode);
    static NVSDK_NGX_RayReconstruction_Hint_Render_Preset toNgxPreset(DlssModelPreset preset);
    static const char* presetName(DlssModelPreset preset);
    static NVSDK_NGX_Resource_VK wrapTrackedImage(const TrackedImage& img, bool readWrite);

    void createIntermediateImages(vk::Extent2D renderExtent, vk::Extent2D displayExtent);
    void createDlssdFeature(vk::Extent2D renderExtent, vk::Extent2D displayExtent);
    void createPreCombineResources(uint32_t swapchainImageCount);
    void createPostTonemapResources(uint32_t swapchainImageCount);
    void updatePreCombineDescriptorSet(const FrameContext& ctx, const RenderTargets& rt);
    void updatePostTonemapDescriptorSet(const FrameContext& ctx);

    vk::raii::Instance* m_instance = nullptr;
    vk::raii::PhysicalDevice* m_physicalDevice = nullptr;
    vk::raii::Device* m_device = nullptr;
    vk::raii::CommandPool* m_commandPool = nullptr;
    vk::raii::Queue* m_graphicsQueue = nullptr;

    bool m_ngxInitialized = false;
    bool m_dlssdAvailable = false;
    bool m_needReset = true;
    bool m_configChangedFromUI = false;
    DlssQualityMode m_qualityMode = DlssQualityMode::Quality;
    DlssModelPreset m_modelPreset = DlssModelPreset::DLSS_4_5;

    NVSDK_NGX_Parameter* m_ngxParams = nullptr;
    NVSDK_NGX_Handle* m_dlssdHandle = nullptr;

    vk::Extent2D m_renderExtent{0, 0};
    vk::Extent2D m_displayExtent{0, 0};

    // Images intermédiaires privées au backend DLSS-RR
    // (la couleur bruitée d'entrée est écrite dans rt.opaqueSceneHDR pour partager la passe transmissive)
    TrackedImage m_dlssDiffuseAlbedo;    // @ renderExtent  (RGBA16_SFLOAT)
    TrackedImage m_dlssSpecularAlbedo;   // @ renderExtent  (RGBA16_SFLOAT)
    TrackedImage m_dlssNormalRoughness;  // @ renderExtent  (RGBA16_SFLOAT)
    TrackedImage m_dlssOutputColor;      // @ displayExtent (RGBA16_SFLOAT)
    bool m_loggedEvalError = false;

    // Ressources Vulkan de pre_dlss_combine.spv et post_dlss_tonemap.spv
    vk::raii::DescriptorPool m_prePool = nullptr;
    vk::raii::DescriptorSetLayout m_preLayout = nullptr;
    vk::raii::PipelineLayout m_prePipelineLayout = nullptr;
    vk::raii::Pipeline m_prePipeline = nullptr;
    std::vector<vk::raii::DescriptorSet> m_preSets;

    vk::raii::DescriptorPool m_postPool = nullptr;
    vk::raii::DescriptorSetLayout m_postLayout = nullptr;
    vk::raii::PipelineLayout m_postPipelineLayout = nullptr;
    vk::raii::Pipeline m_postPipeline = nullptr;
    std::vector<vk::raii::DescriptorSet> m_postSets;
};