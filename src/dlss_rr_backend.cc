#include "dlss_rr_backend.hpp"

#include <array>
#include <filesystem>
#include <iostream>
#include <stdexcept>

#include <glm/gtc/type_ptr.hpp>

#include "imgui.h"
#include "ngx_vk_extensions.hpp"
#include "vulkan_utils.hpp"

DlssRRBackend::DlssRRBackend(
    vk::raii::Instance& instance,
    vk::raii::PhysicalDevice& physicalDevice,
    vk::raii::Device& device,
    vk::raii::CommandPool& commandPool,
    vk::raii::Queue& graphicsQueue)
    : m_instance(&instance),
      m_physicalDevice(&physicalDevice),
      m_device(&device),
      m_commandPool(&commandPool),
      m_graphicsQueue(&graphicsQueue)
{
    std::filesystem::create_directories("./ngx_logs");

    NVSDK_NGX_FeatureCommonInfo commonInfo{};
    commonInfo.PathListInfo.Path = NgxVkHelpers::kDlssSearchPaths;
    commonInfo.PathListInfo.Length = static_cast<unsigned int>(std::size(NgxVkHelpers::kDlssSearchPaths));

    NVSDK_NGX_Result res = NVSDK_NGX_VULKAN_Init_with_ProjectID(
        NgxVkHelpers::kProjectId,
        NVSDK_NGX_ENGINE_TYPE_CUSTOM,
        "1.0.0",
        NgxVkHelpers::kDataPath,
        static_cast<VkInstance>(**m_instance),
        static_cast<VkPhysicalDevice>(**m_physicalDevice),
        static_cast<VkDevice>(**m_device),
        nullptr, // vkGetInstanceProcAddr (nullptr = résolution automatique)
        nullptr, // vkGetDeviceProcAddr
        &commonInfo,
        NVSDK_NGX_Version_API);

    if (NVSDK_NGX_FAILED(res)) {
        std::cerr << "[DLSS-RR] NVSDK_NGX_VULKAN_Init_with_ProjectID failed: 0x"
                  << std::hex << static_cast<uint32_t>(res) << std::dec << std::endl;
        return;
    }
    m_ngxInitialized = true;

    res = NVSDK_NGX_VULKAN_GetCapabilityParameters(&m_ngxParams);
    if (NVSDK_NGX_FAILED(res) || !m_ngxParams) {
        std::cerr << "[DLSS-RR] NVSDK_NGX_VULKAN_GetCapabilityParameters failed: 0x"
                  << std::hex << static_cast<uint32_t>(res) << std::dec << std::endl;
        return;
    }

    int dlssdAvailable = 0;
    NVSDK_NGX_Parameter_GetI(m_ngxParams, NVSDK_NGX_Parameter_SuperSamplingDenoising_Available, &dlssdAvailable);
    m_dlssdAvailable = (dlssdAvailable != 0);
    std::cout << "[DLSS-RR] NGX initialized. DLSS-RR available = " << (m_dlssdAvailable ? "YES" : "NO") << std::endl;
}

DlssRRBackend::~DlssRRBackend()
{
    if (m_dlssdHandle) {
        NVSDK_NGX_VULKAN_ReleaseFeature(m_dlssdHandle);
        m_dlssdHandle = nullptr;
    }
    if (m_ngxParams) {
        NVSDK_NGX_VULKAN_DestroyParameters(m_ngxParams);
        m_ngxParams = nullptr;
    }
    if (m_ngxInitialized && m_device) {
        NVSDK_NGX_VULKAN_Shutdown1(static_cast<VkDevice>(**m_device));
        m_ngxInitialized = false;
    }

    m_postSets.clear();
    m_postPipeline = nullptr;
    m_postPipelineLayout = nullptr;
    m_postLayout = nullptr;
    m_postPool = nullptr;

    m_preSets.clear();
    m_prePipeline = nullptr;
    m_prePipelineLayout = nullptr;
    m_preLayout = nullptr;
    m_prePool = nullptr;

    m_dlssOutputColor.reset();
    m_dlssNormalRoughness.reset();
    m_dlssSpecularAlbedo.reset();
    m_dlssDiffuseAlbedo.reset();
}

NVSDK_NGX_PerfQuality_Value DlssRRBackend::toNgxQuality(DlssQualityMode mode)
{
    switch (mode) {
        case DlssQualityMode::DLAA:             return NVSDK_NGX_PerfQuality_Value_DLAA;
        case DlssQualityMode::Quality:          return NVSDK_NGX_PerfQuality_Value_MaxQuality;
        case DlssQualityMode::Balanced:         return NVSDK_NGX_PerfQuality_Value_Balanced;
        case DlssQualityMode::Performance:      return NVSDK_NGX_PerfQuality_Value_MaxPerf;
        case DlssQualityMode::UltraPerformance: return NVSDK_NGX_PerfQuality_Value_UltraPerformance;
    }
    return NVSDK_NGX_PerfQuality_Value_MaxQuality;
}

NVSDK_NGX_RayReconstruction_Hint_Render_Preset DlssRRBackend::toNgxPreset(DlssModelPreset preset)
{
    switch (preset) {
        case DlssModelPreset::DLSS_4_5: return NVSDK_NGX_RayReconstruction_Hint_Render_Preset_F;
        case DlssModelPreset::DLSS_4_0: return NVSDK_NGX_RayReconstruction_Hint_Render_Preset_E;
        case DlssModelPreset::DLSS_3_5: return NVSDK_NGX_RayReconstruction_Hint_Render_Preset_D;
    }
    return NVSDK_NGX_RayReconstruction_Hint_Render_Preset_F;
}

const char* DlssRRBackend::presetName(DlssModelPreset preset)
{
    switch (preset) {
        case DlssModelPreset::DLSS_4_5: return "DLSS 4.5 (RR2 - Preset F)";
        case DlssModelPreset::DLSS_4_0: return "DLSS 4.0 (Transformer - Preset E)";
        case DlssModelPreset::DLSS_3_5: return "DLSS 3.5 / RR1 (Preset D)";
    }
    return "DLSS 4.5 (RR2 - Preset F)";
}

vk::Extent2D DlssRRBackend::queryOptimalRenderExtent(vk::Extent2D displayExtent, DlssQualityMode mode) const
{
    if (!isAvailable() || mode == DlssQualityMode::DLAA) {
        return displayExtent;
    }

    void* callback = nullptr;
    NVSDK_NGX_Parameter_GetVoidPointer(m_ngxParams, NVSDK_NGX_Parameter_DLSSDOptimalSettingsCallback, &callback);
    if (!callback) {
        return displayExtent;
    }

    NVSDK_NGX_Parameter_SetUI(m_ngxParams, NVSDK_NGX_Parameter_Width, displayExtent.width);
    NVSDK_NGX_Parameter_SetUI(m_ngxParams, NVSDK_NGX_Parameter_Height, displayExtent.height);
    NVSDK_NGX_Parameter_SetI(m_ngxParams, NVSDK_NGX_Parameter_PerfQualityValue, toNgxQuality(mode));
    NVSDK_NGX_Parameter_SetI(m_ngxParams, NVSDK_NGX_Parameter_RTXValue, 0);

    auto pfnCallback = reinterpret_cast<PFN_NVSDK_NGX_DLSS_GetOptimalSettingsCallback>(callback);
    NVSDK_NGX_Result res = pfnCallback(m_ngxParams);
    if (NVSDK_NGX_FAILED(res)) {
        return displayExtent;
    }

    unsigned int optW = displayExtent.width;
    unsigned int optH = displayExtent.height;
    NVSDK_NGX_Parameter_GetUI(m_ngxParams, NVSDK_NGX_Parameter_OutWidth, &optW);
    NVSDK_NGX_Parameter_GetUI(m_ngxParams, NVSDK_NGX_Parameter_OutHeight, &optH);

    if (optW > 0 && optH > 0) {
        return vk::Extent2D{.width = optW, .height = optH};
    }
    return displayExtent;
}

NVSDK_NGX_Resource_VK DlssRRBackend::wrapTrackedImage(const TrackedImage& img, bool readWrite)
{
    VkImageSubresourceRange subresource{};
    subresource.aspectMask = static_cast<VkImageAspectFlags>(img.aspect);
    subresource.baseMipLevel = 0;
    subresource.levelCount = 1;
    subresource.baseArrayLayer = 0;
    subresource.layerCount = 1;
    return NVSDK_NGX_Create_ImageView_Resource_VK(
        static_cast<VkImageView>(*img.view),
        static_cast<VkImage>(*img.image),
        subresource,
        static_cast<VkFormat>(img.format),
        img.extent.width,
        img.extent.height,
        readWrite);
}

void DlssRRBackend::createIntermediateImages(vk::Extent2D renderExtent, vk::Extent2D displayExtent)
{
    constexpr vk::ImageUsageFlags kUsage =
        vk::ImageUsageFlagBits::eStorage |
        vk::ImageUsageFlagBits::eSampled |
        vk::ImageUsageFlagBits::eTransferSrc |
        vk::ImageUsageFlagBits::eTransferDst;
    constexpr vk::Format kFormat = vk::Format::eR16G16B16A16Sfloat;

    m_dlssDiffuseAlbedo.create(*m_device, *m_physicalDevice, renderExtent, kFormat, kUsage);
    m_dlssSpecularAlbedo.create(*m_device, *m_physicalDevice, renderExtent, kFormat, kUsage);
    m_dlssNormalRoughness.create(*m_device, *m_physicalDevice, renderExtent, kFormat, kUsage);
    m_dlssOutputColor.create(*m_device, *m_physicalDevice, displayExtent, kFormat, kUsage);
}

void DlssRRBackend::createDlssdFeature(vk::Extent2D renderExtent, vk::Extent2D displayExtent)
{
    if (m_dlssdHandle) {
        NVSDK_NGX_VULKAN_ReleaseFeature(m_dlssdHandle);
        m_dlssdHandle = nullptr;
    }

    NVSDK_NGX_DLSSD_Create_Params params{};
    params.InWidth            = renderExtent.width;
    params.InHeight           = renderExtent.height;
    params.InTargetWidth      = displayExtent.width;
    params.InTargetHeight     = displayExtent.height;
    params.InPerfQualityValue = toNgxQuality(m_qualityMode);
    // IMPORTANT : PAS de DepthInverted car le depth est standard [0 = near, 1 = far]
    params.InFeatureCreateFlags =
        NVSDK_NGX_DLSS_Feature_Flags_IsHDR |
        NVSDK_NGX_DLSS_Feature_Flags_MVLowRes |
        NVSDK_NGX_DLSS_Feature_Flags_AutoExposure;
    params.InDenoiseMode   = NVSDK_NGX_DLSS_Denoise_Mode_DLUnified;
    params.InRoughnessMode = NVSDK_NGX_DLSS_Roughness_Mode_Packed; // roughness dans normals.w
    params.InUseHWDepth    = NVSDK_NGX_DLSS_Depth_Type_HW;

    // Application du preset de modèle (DLSS 4.5 = F, DLSS 4.0 = E, DLSS 3.5/RR1 = D) sur tous les modes qualité
    const unsigned int ngxPreset = static_cast<unsigned int>(toNgxPreset(m_modelPreset));
    NVSDK_NGX_Parameter_SetUI(m_ngxParams, NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_DLAA, ngxPreset);
    NVSDK_NGX_Parameter_SetUI(m_ngxParams, NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Quality, ngxPreset);
    NVSDK_NGX_Parameter_SetUI(m_ngxParams, NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Balanced, ngxPreset);
    NVSDK_NGX_Parameter_SetUI(m_ngxParams, NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Performance, ngxPreset);
    NVSDK_NGX_Parameter_SetUI(m_ngxParams, NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraPerformance, ngxPreset);
    NVSDK_NGX_Parameter_SetUI(m_ngxParams, NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraQuality, ngxPreset);

    vk::raii::CommandBuffer cmd = VulkanUtils::beginSingleTimeCommands(*m_device, *m_commandPool);
    NVSDK_NGX_Result res = NGX_VULKAN_CREATE_DLSSD_EXT1(
        static_cast<VkDevice>(**m_device),
        static_cast<VkCommandBuffer>(*cmd),
        1, 1, // creationNodeMask, visibilityNodeMask
        &m_dlssdHandle,
        m_ngxParams,
        &params);
    VulkanUtils::endSingleTimeCommands(std::move(cmd), *m_graphicsQueue);

    if (NVSDK_NGX_FAILED(res)) {
        std::cerr << "[DLSS-RR] NGX_VULKAN_CREATE_DLSSD_EXT1 failed: 0x"
                  << std::hex << static_cast<uint32_t>(res) << std::dec
                  << " (" << renderExtent.width << "x" << renderExtent.height
                  << " -> " << displayExtent.width << "x" << displayExtent.height
                  << ", " << presetName(m_modelPreset) << ")" << std::endl;
        throw std::runtime_error("NGX_VULKAN_CREATE_DLSSD_EXT1 failed!");
    }
    std::cout << "[DLSS-RR] Feature created: " << renderExtent.width << "x" << renderExtent.height
              << " -> " << displayExtent.width << "x" << displayExtent.height
              << " [" << presetName(m_modelPreset) << "]" << std::endl;
    m_needReset = true;
    m_loggedEvalError = false;
}

void DlssRRBackend::createPreCombineResources(uint32_t swapchainImageCount)
{
    m_preSets.clear();
    m_prePool = nullptr;
    m_prePipeline = nullptr;
    m_prePipelineLayout = nullptr;
    m_preLayout = nullptr;

    std::array<vk::DescriptorSetLayoutBinding, 14> bindings = {
        vk::DescriptorSetLayoutBinding{.binding = 0,  .descriptorType = vk::DescriptorType::eSampledImage,  .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 1,  .descriptorType = vk::DescriptorType::eSampledImage,  .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 2,  .descriptorType = vk::DescriptorType::eSampledImage,  .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 3,  .descriptorType = vk::DescriptorType::eSampledImage,  .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 4,  .descriptorType = vk::DescriptorType::eSampledImage,  .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 5,  .descriptorType = vk::DescriptorType::eSampledImage,  .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 6,  .descriptorType = vk::DescriptorType::eSampledImage,  .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 7,  .descriptorType = vk::DescriptorType::eSampledImage,  .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 8,  .descriptorType = vk::DescriptorType::eUniformBuffer, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 9,  .descriptorType = vk::DescriptorType::eStorageBuffer, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 10, .descriptorType = vk::DescriptorType::eStorageImage,  .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 11, .descriptorType = vk::DescriptorType::eStorageImage,  .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 12, .descriptorType = vk::DescriptorType::eStorageImage,  .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 13, .descriptorType = vk::DescriptorType::eStorageImage,  .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute}};

    vk::DescriptorSetLayoutCreateInfo layoutInfo{
        .bindingCount = static_cast<uint32_t>(bindings.size()),
        .pBindings = bindings.data()};
    m_preLayout = vk::raii::DescriptorSetLayout(*m_device, layoutInfo);

    vk::PipelineLayoutCreateInfo pipelineLayoutInfo{
        .setLayoutCount = 1,
        .pSetLayouts = &(*m_preLayout)};
    m_prePipelineLayout = vk::raii::PipelineLayout(*m_device, pipelineLayoutInfo);

    vk::raii::ShaderModule shaderModule = VulkanUtils::createShaderModule(
        VulkanUtils::readFile("builddir/pre_dlss_combine.spv"), *m_device);
    vk::ComputePipelineCreateInfo pipelineInfo{
        .stage = vk::PipelineShaderStageCreateInfo{
            .stage = vk::ShaderStageFlagBits::eCompute,
            .module = *shaderModule,
            .pName = "main"},
        .layout = *m_prePipelineLayout};
    m_prePipeline = vk::raii::Pipeline(*m_device, nullptr, pipelineInfo);

    std::array<vk::DescriptorPoolSize, 4> poolSizes = {
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eSampledImage,  .descriptorCount = swapchainImageCount * 8},
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eUniformBuffer, .descriptorCount = swapchainImageCount * 1},
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eStorageBuffer, .descriptorCount = swapchainImageCount * 1},
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eStorageImage,  .descriptorCount = swapchainImageCount * 4}};
    vk::DescriptorPoolCreateInfo poolInfo{
        .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
        .maxSets = swapchainImageCount,
        .poolSizeCount = static_cast<uint32_t>(poolSizes.size()),
        .pPoolSizes = poolSizes.data()};
    m_prePool = vk::raii::DescriptorPool(*m_device, poolInfo);

    std::vector<vk::DescriptorSetLayout> layouts(swapchainImageCount, *m_preLayout);
    vk::DescriptorSetAllocateInfo allocInfo{
        .descriptorPool = *m_prePool,
        .descriptorSetCount = swapchainImageCount,
        .pSetLayouts = layouts.data()};
    m_preSets = vk::raii::DescriptorSets(*m_device, allocInfo);
}

void DlssRRBackend::createPostTonemapResources(uint32_t swapchainImageCount)
{
    m_postSets.clear();
    m_postPool = nullptr;
    m_postPipeline = nullptr;
    m_postPipelineLayout = nullptr;
    m_postLayout = nullptr;

    std::array<vk::DescriptorSetLayoutBinding, 2> bindings = {
        vk::DescriptorSetLayoutBinding{.binding = 0, .descriptorType = vk::DescriptorType::eSampledImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 1, .descriptorType = vk::DescriptorType::eStorageImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute}};

    vk::DescriptorSetLayoutCreateInfo layoutInfo{
        .bindingCount = static_cast<uint32_t>(bindings.size()),
        .pBindings = bindings.data()};
    m_postLayout = vk::raii::DescriptorSetLayout(*m_device, layoutInfo);

    vk::PushConstantRange pushConstantRange{
        .stageFlags = vk::ShaderStageFlagBits::eCompute,
        .offset = 0,
        .size = sizeof(uint32_t)};

    vk::PipelineLayoutCreateInfo pipelineLayoutInfo{
        .setLayoutCount = 1,
        .pSetLayouts = &(*m_postLayout),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pushConstantRange};
    m_postPipelineLayout = vk::raii::PipelineLayout(*m_device, pipelineLayoutInfo);

    vk::raii::ShaderModule shaderModule = VulkanUtils::createShaderModule(
        VulkanUtils::readFile("builddir/post_dlss_tonemap.spv"), *m_device);
    vk::ComputePipelineCreateInfo pipelineInfo{
        .stage = vk::PipelineShaderStageCreateInfo{
            .stage = vk::ShaderStageFlagBits::eCompute,
            .module = *shaderModule,
            .pName = "main"},
        .layout = *m_postPipelineLayout};
    m_postPipeline = vk::raii::Pipeline(*m_device, nullptr, pipelineInfo);

    std::array<vk::DescriptorPoolSize, 2> poolSizes = {
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eSampledImage, .descriptorCount = swapchainImageCount},
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eStorageImage, .descriptorCount = swapchainImageCount}};
    vk::DescriptorPoolCreateInfo poolInfo{
        .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
        .maxSets = swapchainImageCount,
        .poolSizeCount = static_cast<uint32_t>(poolSizes.size()),
        .pPoolSizes = poolSizes.data()};
    m_postPool = vk::raii::DescriptorPool(*m_device, poolInfo);

    std::vector<vk::DescriptorSetLayout> layouts(swapchainImageCount, *m_postLayout);
    vk::DescriptorSetAllocateInfo allocInfo{
        .descriptorPool = *m_postPool,
        .descriptorSetCount = swapchainImageCount,
        .pSetLayouts = layouts.data()};
    m_postSets = vk::raii::DescriptorSets(*m_device, allocInfo);
}

void DlssRRBackend::resize(
    vk::Extent2D renderExtent,
    vk::Extent2D displayExtent,
    const RenderTargets& /*rt*/,
    uint32_t swapchainImageCount)
{
    m_device->waitIdle();
    m_renderExtent = renderExtent;
    m_displayExtent = displayExtent;

    createIntermediateImages(renderExtent, displayExtent);
    createPreCombineResources(swapchainImageCount);
    createPostTonemapResources(swapchainImageCount);
    if (isAvailable()) {
        createDlssdFeature(renderExtent, displayExtent);
    }
}

void DlssRRBackend::updatePreCombineDescriptorSet(const FrameContext& ctx, const RenderTargets& rt)
{
    vk::DescriptorImageInfo directColorInfo{.imageView = *rt.directLighting.view, .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::DescriptorImageInfo rawSpecularInfo{.imageView = *rt.rawSpecular.view, .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::DescriptorImageInfo normalInfo{.imageView = *rt.normal.view, .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::DescriptorImageInfo depthInfo{.imageView = *rt.depth.view, .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::DescriptorImageInfo roughnessInfo{.imageView = *rt.roughness.view, .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::DescriptorImageInfo rawDiffuseGiInfo{.imageView = *rt.rawDiffuseGI.view, .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::DescriptorImageInfo albedoMetallicInfo{.imageView = *rt.albedoMetallic.view, .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::DescriptorImageInfo rawSunShadowInfo{.imageView = *rt.rawShadowTranslucency.view, .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};

    vk::DescriptorBufferInfo cameraUboInfo{.buffer = ctx.cameraUniformBuffer, .offset = 0, .range = VK_WHOLE_SIZE};
    vk::DescriptorBufferInfo lightBufInfo{.buffer = ctx.lightBuffer, .offset = 0, .range = VK_WHOLE_SIZE};

    vk::DescriptorImageInfo outColorInfo{.imageView = *rt.opaqueSceneHDR.view, .imageLayout = vk::ImageLayout::eGeneral};
    vk::DescriptorImageInfo outDiffAlbInfo{.imageView = *m_dlssDiffuseAlbedo.view, .imageLayout = vk::ImageLayout::eGeneral};
    vk::DescriptorImageInfo outSpecAlbInfo{.imageView = *m_dlssSpecularAlbedo.view, .imageLayout = vk::ImageLayout::eGeneral};
    vk::DescriptorImageInfo outNormalRoughInfo{.imageView = *m_dlssNormalRoughness.view, .imageLayout = vk::ImageLayout::eGeneral};

    vk::DescriptorSet dstSet = *m_preSets[ctx.swapchainImageIndex];
    std::array<vk::WriteDescriptorSet, 14> writes = {
        vk::WriteDescriptorSet{.dstSet = dstSet, .dstBinding = 0,  .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage,  .pImageInfo = &directColorInfo},
        vk::WriteDescriptorSet{.dstSet = dstSet, .dstBinding = 1,  .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage,  .pImageInfo = &rawSpecularInfo},
        vk::WriteDescriptorSet{.dstSet = dstSet, .dstBinding = 2,  .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage,  .pImageInfo = &normalInfo},
        vk::WriteDescriptorSet{.dstSet = dstSet, .dstBinding = 3,  .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage,  .pImageInfo = &depthInfo},
        vk::WriteDescriptorSet{.dstSet = dstSet, .dstBinding = 4,  .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage,  .pImageInfo = &roughnessInfo},
        vk::WriteDescriptorSet{.dstSet = dstSet, .dstBinding = 5,  .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage,  .pImageInfo = &rawDiffuseGiInfo},
        vk::WriteDescriptorSet{.dstSet = dstSet, .dstBinding = 6,  .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage,  .pImageInfo = &albedoMetallicInfo},
        vk::WriteDescriptorSet{.dstSet = dstSet, .dstBinding = 7,  .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage,  .pImageInfo = &rawSunShadowInfo},
        vk::WriteDescriptorSet{.dstSet = dstSet, .dstBinding = 8,  .descriptorCount = 1, .descriptorType = vk::DescriptorType::eUniformBuffer, .pBufferInfo = &cameraUboInfo},
        vk::WriteDescriptorSet{.dstSet = dstSet, .dstBinding = 9,  .descriptorCount = 1, .descriptorType = vk::DescriptorType::eStorageBuffer, .pBufferInfo = &lightBufInfo},
        vk::WriteDescriptorSet{.dstSet = dstSet, .dstBinding = 10, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eStorageImage,  .pImageInfo = &outColorInfo},
        vk::WriteDescriptorSet{.dstSet = dstSet, .dstBinding = 11, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eStorageImage,  .pImageInfo = &outDiffAlbInfo},
        vk::WriteDescriptorSet{.dstSet = dstSet, .dstBinding = 12, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eStorageImage,  .pImageInfo = &outSpecAlbInfo},
        vk::WriteDescriptorSet{.dstSet = dstSet, .dstBinding = 13, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eStorageImage,  .pImageInfo = &outNormalRoughInfo}};

    m_device->updateDescriptorSets(writes, nullptr);
}

void DlssRRBackend::updatePostTonemapDescriptorSet(const FrameContext& ctx)
{
    vk::DescriptorImageInfo inDlssInfo{.imageView = *m_dlssOutputColor.view, .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::DescriptorImageInfo outFinalInfo{.imageView = ctx.swapchainImageView, .imageLayout = vk::ImageLayout::eGeneral};

    vk::DescriptorSet dstSet = *m_postSets[ctx.swapchainImageIndex];
    std::array<vk::WriteDescriptorSet, 2> writes = {
        vk::WriteDescriptorSet{.dstSet = dstSet, .dstBinding = 0, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage, .pImageInfo = &inDlssInfo},
        vk::WriteDescriptorSet{.dstSet = dstSet, .dstBinding = 1, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eStorageImage, .pImageInfo = &outFinalInfo}};

    m_device->updateDescriptorSets(writes, nullptr);
}

void DlssRRBackend::preTransmissivePass(
    vk::raii::CommandBuffer& cmd,
    const FrameContext& ctx,
    RenderTargets& rt)
{
    // --- Passe 1 : pre_dlss_combine.spv à m_renderExtent (écrit la scène opaque HDR dans rt.opaqueSceneHDR) ---
    rt.directLighting.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    rt.rawSpecular.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    rt.normal.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    rt.depth.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    rt.roughness.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    rt.rawDiffuseGI.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    rt.albedoMetallic.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    rt.rawShadowTranslucency.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);

    rt.opaqueSceneHDR.transition(cmd, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite, true);
    m_dlssDiffuseAlbedo.transition(cmd, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite, true);
    m_dlssSpecularAlbedo.transition(cmd, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite, true);
    m_dlssNormalRoughness.transition(cmd, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite, true);

    updatePreCombineDescriptorSet(ctx, rt);
    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *m_prePipeline);
    cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *m_prePipelineLayout, 0, *m_preSets[ctx.swapchainImageIndex], nullptr);
    cmd.dispatch((m_renderExtent.width + 7) / 8, (m_renderExtent.height + 7) / 8, 1);
}

void DlssRRBackend::execute(
    vk::raii::CommandBuffer& cmd,
    const FrameContext& ctx,
    RenderTargets& rt)
{
    // --- Passe 2 : NGX_VULKAN_EVALUATE_DLSSD_EXT (lit rt.opaqueSceneHDR contenant opaques + transmissifs) ---
    rt.opaqueSceneHDR.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    m_dlssDiffuseAlbedo.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    m_dlssSpecularAlbedo.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    m_dlssNormalRoughness.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    rt.depth.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    rt.motionVectors.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    rt.rayLength.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);

    m_dlssOutputColor.transition(cmd, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite, true);

    auto resColor   = wrapTrackedImage(rt.opaqueSceneHDR, false);
    auto resOutput  = wrapTrackedImage(m_dlssOutputColor, true);
    auto resDepth   = wrapTrackedImage(rt.depth, false);
    auto resMV      = wrapTrackedImage(rt.motionVectors, false);
    auto resDiffAlb = wrapTrackedImage(m_dlssDiffuseAlbedo, false);
    auto resSpecAlb = wrapTrackedImage(m_dlssSpecularAlbedo, false);
    auto resNormals = wrapTrackedImage(m_dlssNormalRoughness, false);
    auto resHitDist = wrapTrackedImage(rt.rayLength, false);

    NVSDK_NGX_VK_DLSSD_Eval_Params eval{};
    eval.pInColor               = &resColor;
    eval.pInOutput              = &resOutput;
    eval.pInDepth               = &resDepth;
    eval.pInMotionVectors       = &resMV;
    eval.pInDiffuseAlbedo       = &resDiffAlb;
    eval.pInSpecularAlbedo      = &resSpecAlb;
    eval.pInNormals             = &resNormals;
    eval.pInSpecularHitDistance = &resHitDist;

    eval.InJitterOffsetX = -ctx.jitterOffset.x;
    eval.InJitterOffsetY = -ctx.jitterOffset.y;

    eval.InMVScaleX = -static_cast<float>(m_renderExtent.width);
    eval.InMVScaleY = -static_cast<float>(m_renderExtent.height);
    eval.InRenderSubrectDimensions.Width  = m_renderExtent.width;
    eval.InRenderSubrectDimensions.Height = m_renderExtent.height;

    glm::mat4 viewCopy = ctx.view;
    glm::mat4 projCopy = ctx.projNoJitter;
    eval.pInWorldToViewMatrix = glm::value_ptr(viewCopy);
    eval.pInViewToClipMatrix  = glm::value_ptr(projCopy);

    eval.InReset = m_needReset ? 1 : 0;
    eval.InFrameTimeDeltaInMsec = ctx.deltaTimeMs;
    m_needReset = false;

    if (m_dlssdHandle) {
        NVSDK_NGX_Result evalRes = NGX_VULKAN_EVALUATE_DLSSD_EXT(
            static_cast<VkCommandBuffer>(*cmd),
            m_dlssdHandle,
            m_ngxParams,
            &eval);
        if (NVSDK_NGX_FAILED(evalRes) && !m_loggedEvalError) {
            std::cerr << "[DLSS-RR] NGX_VULKAN_EVALUATE_DLSSD_EXT failed: 0x"
                      << std::hex << static_cast<uint32_t>(evalRes) << std::dec << std::endl;
            m_loggedEvalError = true;
        }
    }

    m_dlssOutputColor.overrideTrackedState(
        vk::ImageLayout::eGeneral,
        vk::PipelineStageFlagBits2::eComputeShader,
        vk::AccessFlagBits2::eShaderWrite);

    // --- Passe 3 : post_dlss_tonemap.spv à m_displayExtent -> Swapchain ---
    m_dlssOutputColor.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);

    updatePostTonemapDescriptorSet(ctx);
    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *m_postPipeline);
    uint32_t flags = ctx.isMenuOpen ? 1u : 0u;
    cmd.pushConstants<uint32_t>(*m_postPipelineLayout, vk::ShaderStageFlagBits::eCompute, 0, flags);
    cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *m_postPipelineLayout, 0, *m_postSets[ctx.swapchainImageIndex], nullptr);
    cmd.dispatch((m_displayExtent.width + 15) / 16, (m_displayExtent.height + 15) / 16, 1);
}

void DlssRRBackend::renderDebugUI()
{
    if (ImGui::CollapsingHeader("NVIDIA DLSS Ray Reconstruction", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Text("Statut NGX : %s", isAvailable() ? "Disponible" : "Indisponible");
        ImGui::Text("Resolution interne : %ux%u -> Affichage : %ux%u",
                    m_renderExtent.width, m_renderExtent.height,
                    m_displayExtent.width, m_displayExtent.height);

        const char* presetLabels[] = {
            "DLSS 4.5 (RR2 - Preset F)",
            "DLSS 4.0 (Transformer - Preset E)",
            "DLSS 3.5 / RR1 (Preset D)"
        };
        int currentPreset = static_cast<int>(m_modelPreset);
        if (ImGui::Combo("Version / Modèle DLSS", &currentPreset, presetLabels, IM_ARRAYSIZE(presetLabels))) {
            m_modelPreset = static_cast<DlssModelPreset>(currentPreset);
            m_needReset = true;
            m_configChangedFromUI = true;
        }

        const char* qualityLabels[] = {"DLAA", "Quality", "Balanced", "Performance", "Ultra Performance"};
        int currentMode = static_cast<int>(m_qualityMode);
        if (ImGui::Combo("Mode qualite DLSS", &currentMode, qualityLabels, IM_ARRAYSIZE(qualityLabels))) {
            m_qualityMode = static_cast<DlssQualityMode>(currentMode);
            m_needReset = true;
            m_configChangedFromUI = true;
        }
    }
}