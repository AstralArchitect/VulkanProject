#include "modular_denoiser_backend.hh"

#include <array>

#include "imgui.h"
#include "vulkan_utils.hpp"

extern const int MAX_FRAMES_IN_FLIGHT;

ModularDenoiserBackend::ModularDenoiserBackend(
    vk::raii::Device& device,
    vk::raii::PhysicalDevice& physicalDevice,
    vk::raii::CommandPool& commandPool,
    vk::raii::Queue& graphicsQueue)
    : device(&device),
      physicalDevice(&physicalDevice),
      commandPool(&commandPool),
      graphicsQueue(&graphicsQueue)
{
    nrdReblurSettings.enableAntiFirefly = true;
    nrdSigmaSettings.maxStabilizedFrameNum = 5;
}

ModularDenoiserBackend::~ModularDenoiserBackend()
{
    compositionDescriptorSets.clear();
    compositionPipeline = nullptr;
    compositionPipelineLayout = nullptr;
    compositionDescriptorSetLayout = nullptr;
    compositionDescriptorPool = nullptr;
    nrdMgr.reset();
    ffxMgr.reset();
}

void ModularDenoiserBackend::resize(
    vk::Extent2D renderExtent,
    vk::Extent2D displayExtent,
    const RenderTargets& rt,
    uint32_t swapchainImageCount)
{
    if (ffxMgr) {
        ffxMaxSamples = ffxMgr->maxSamples;
        ffxTemporalStability = ffxMgr->temporalStabilityFactor;
    }
    if (nrdMgr) {
        nrdReblurSettings = nrdMgr->getReblurSettings();
        nrdSigmaSettings = nrdMgr->getSigmaSettings();
        nrdSplitScreen = nrdMgr->getSplitScreen();
    }

    m_renderExtent = renderExtent;
    m_displayExtent = displayExtent;

    initFfx(renderExtent, rt);
    nrdMgr.reset();
    nrdMgr = std::make_unique<NRDMgr>(
        *device,
        *physicalDevice,
        renderExtent.width,
        renderExtent.height,
        static_cast<uint32_t>(MAX_FRAMES_IN_FLIGHT));
    nrdMgr->getReblurSettings() = nrdReblurSettings;
    nrdMgr->getSigmaSettings() = nrdSigmaSettings;
    nrdMgr->getSplitScreen() = nrdSplitScreen;
    nrdMgr->requestReset();

    createCompositionResources(swapchainImageCount);
}

void ModularDenoiserBackend::initFfx(vk::Extent2D renderExtent, const RenderTargets& rt)
{
    ffxMgr.reset();
    ffxMgr = std::make_unique<FFXMgr>(*device, *physicalDevice, *commandPool, renderExtent.width, renderExtent.height, rt.depth.format);
    ffxMgr->maxSamples = ffxMaxSamples;
    ffxMgr->temporalStabilityFactor = ffxTemporalStability;

    vk::CommandBufferAllocateInfo allocInfo{
        .commandPool = **commandPool,
        .level = vk::CommandBufferLevel::ePrimary,
        .commandBufferCount = 1};
    vk::raii::CommandBuffer cmd = std::move(device->allocateCommandBuffers(allocInfo).front());
    cmd.begin({.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit});

    ffxMgr->initializeImages(cmd);

    cmd.end();
    vk::SubmitInfo submitInfo{.commandBufferCount = 1, .pCommandBuffers = &*cmd};
    graphicsQueue->submit(submitInfo);
    graphicsQueue->waitIdle();

    ffxMgr->updateReprojDescriptorSets(
        rt.rawSpecular.view,
        rt.depth.view,
        rt.normal.view,
        rt.roughness.view,
        rt.motionVectors.view,
        rt.rayLength.view);
    ffxMgr->updatePrefilDescriptorSets(
        rt.rawSpecular.view,
        rt.depth.view,
        rt.normal.view,
        rt.roughness.view);
    ffxMgr->updateResolvDescriptorSets(rt.roughness.view);
}

void ModularDenoiserBackend::createCompositionResources(uint32_t swapchainImageCount)
{
    compositionDescriptorSets.clear();
    compositionDescriptorPool = nullptr;
    compositionPipeline = nullptr;
    compositionPipelineLayout = nullptr;
    compositionDescriptorSetLayout = nullptr;

    std::array<vk::DescriptorSetLayoutBinding, 11> bindings = {
        vk::DescriptorSetLayoutBinding{.binding = 0, .descriptorType = vk::DescriptorType::eSampledImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 1, .descriptorType = vk::DescriptorType::eSampledImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 2, .descriptorType = vk::DescriptorType::eSampledImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 3, .descriptorType = vk::DescriptorType::eSampledImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 4, .descriptorType = vk::DescriptorType::eStorageImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 5, .descriptorType = vk::DescriptorType::eSampledImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 6, .descriptorType = vk::DescriptorType::eSampledImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 7, .descriptorType = vk::DescriptorType::eSampledImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 8, .descriptorType = vk::DescriptorType::eUniformBuffer, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 9, .descriptorType = vk::DescriptorType::eSampledImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 10, .descriptorType = vk::DescriptorType::eStorageBuffer, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute}};

    vk::DescriptorSetLayoutCreateInfo layoutInfo{
        .bindingCount = static_cast<uint32_t>(bindings.size()),
        .pBindings = bindings.data()};
    compositionDescriptorSetLayout = vk::raii::DescriptorSetLayout(*device, layoutInfo);

    vk::PushConstantRange pushConstantRange{
        .stageFlags = vk::ShaderStageFlagBits::eCompute,
        .offset = 0,
        .size = sizeof(uint32_t)};

    vk::PipelineLayoutCreateInfo pipelineLayoutInfo{
        .setLayoutCount = 1,
        .pSetLayouts = &(*compositionDescriptorSetLayout),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pushConstantRange};
    compositionPipelineLayout = vk::raii::PipelineLayout(*device, pipelineLayoutInfo);

    vk::raii::ShaderModule shaderModule = VulkanUtils::createShaderModule(VulkanUtils::readFile("builddir/composition.spv"), *device);
    vk::ComputePipelineCreateInfo pipelineInfo{
        .stage = vk::PipelineShaderStageCreateInfo{
            .stage = vk::ShaderStageFlagBits::eCompute,
            .module = *shaderModule,
            .pName = "main"},
        .layout = *compositionPipelineLayout};
    compositionPipeline = vk::raii::Pipeline(*device, nullptr, pipelineInfo);

    std::array<vk::DescriptorPoolSize, 4> poolSizes = {
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eSampledImage, .descriptorCount = swapchainImageCount * 8},
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eStorageImage, .descriptorCount = swapchainImageCount * 1},
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eUniformBuffer, .descriptorCount = swapchainImageCount * 1},
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eStorageBuffer, .descriptorCount = swapchainImageCount * 1}};
    vk::DescriptorPoolCreateInfo poolInfo{
        .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
        .maxSets = swapchainImageCount,
        .poolSizeCount = static_cast<uint32_t>(poolSizes.size()),
        .pPoolSizes = poolSizes.data()};
    compositionDescriptorPool = vk::raii::DescriptorPool(*device, poolInfo);

    std::vector<vk::DescriptorSetLayout> layouts(swapchainImageCount, *compositionDescriptorSetLayout);
    vk::DescriptorSetAllocateInfo allocInfo{
        .descriptorPool = *compositionDescriptorPool,
        .descriptorSetCount = swapchainImageCount,
        .pSetLayouts = layouts.data()};
    compositionDescriptorSets = vk::raii::DescriptorSets(*device, allocInfo);
}

void ModularDenoiserBackend::updateCompositionDescriptorSet(const FrameContext& ctx, const RenderTargets& rt)
{
    vk::DescriptorImageInfo directColorInfo{
        .imageView = *rt.directLighting.view,
        .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::DescriptorImageInfo reflectionInfo{
        .imageView = ffxMgr->getOutputRadianceView(),
        .imageLayout = vk::ImageLayout::eGeneral};
    vk::DescriptorImageInfo normalInfo{
        .imageView = *rt.normal.view,
        .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::DescriptorImageInfo depthInfo{
        .imageView = *rt.depth.view,
        .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::DescriptorImageInfo outputImageInfo{
        .imageView = *rt.opaqueSceneHDR.view,
        .imageLayout = vk::ImageLayout::eGeneral};
    vk::DescriptorImageInfo roughnessInfo{
        .imageView = *rt.roughness.view,
        .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::DescriptorImageInfo diffuseGiInfo{
        .imageView = (showRawGI || !nrdMgr) ? *rt.rawDiffuseGI.view : *rt.denoisedDiffuseGI.view,
        .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::DescriptorImageInfo albedoMetallicInfo{
        .imageView = *rt.albedoMetallic.view,
        .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::DescriptorBufferInfo cameraUboInfo{
        .buffer = ctx.cameraUniformBuffer,
        .offset = 0,
        .range = VK_WHOLE_SIZE};
    const bool useRawShadow = showRawShadow || !ctx.hasPrimaryDirectionalLight || !nrdMgr;
    vk::DescriptorImageInfo sunShadowInfo{
        .imageView = useRawShadow ? *rt.rawShadowTranslucency.view : *rt.denoisedShadow.view,
        .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::DescriptorBufferInfo lightBufInfo{
        .buffer = ctx.lightBuffer,
        .offset = 0,
        .range = VK_WHOLE_SIZE};

    std::array<vk::WriteDescriptorSet, 11> descriptorWrites = {
        vk::WriteDescriptorSet{.dstSet = *compositionDescriptorSets[ctx.swapchainImageIndex], .dstBinding = 0, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage, .pImageInfo = &directColorInfo},
        vk::WriteDescriptorSet{.dstSet = *compositionDescriptorSets[ctx.swapchainImageIndex], .dstBinding = 1, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage, .pImageInfo = &reflectionInfo},
        vk::WriteDescriptorSet{.dstSet = *compositionDescriptorSets[ctx.swapchainImageIndex], .dstBinding = 2, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage, .pImageInfo = &normalInfo},
        vk::WriteDescriptorSet{.dstSet = *compositionDescriptorSets[ctx.swapchainImageIndex], .dstBinding = 3, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage, .pImageInfo = &depthInfo},
        vk::WriteDescriptorSet{.dstSet = *compositionDescriptorSets[ctx.swapchainImageIndex], .dstBinding = 4, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eStorageImage, .pImageInfo = &outputImageInfo},
        vk::WriteDescriptorSet{.dstSet = *compositionDescriptorSets[ctx.swapchainImageIndex], .dstBinding = 5, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage, .pImageInfo = &roughnessInfo},
        vk::WriteDescriptorSet{.dstSet = *compositionDescriptorSets[ctx.swapchainImageIndex], .dstBinding = 6, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage, .pImageInfo = &diffuseGiInfo},
        vk::WriteDescriptorSet{.dstSet = *compositionDescriptorSets[ctx.swapchainImageIndex], .dstBinding = 7, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage, .pImageInfo = &albedoMetallicInfo},
        vk::WriteDescriptorSet{.dstSet = *compositionDescriptorSets[ctx.swapchainImageIndex], .dstBinding = 8, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eUniformBuffer, .pBufferInfo = &cameraUboInfo},
        vk::WriteDescriptorSet{.dstSet = *compositionDescriptorSets[ctx.swapchainImageIndex], .dstBinding = 9, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage, .pImageInfo = &sunShadowInfo},
        vk::WriteDescriptorSet{.dstSet = *compositionDescriptorSets[ctx.swapchainImageIndex], .dstBinding = 10, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eStorageBuffer, .pBufferInfo = &lightBufInfo}};

    device->updateDescriptorSets(descriptorWrites, nullptr);
}

void ModularDenoiserBackend::updateFrameConstants(const FrameContext& ctx)
{
    if (ffxMgr) {
        ffxMgr->updateConstantsBuffer(ctx.frameIndex, ctx.view, ctx.proj, ctx.prevViewProj);
    }
}

void ModularDenoiserBackend::execute(
    vk::raii::CommandBuffer& cmd,
    const FrameContext& ctx,
    RenderTargets& rt)
{
    // 1. Dénoyeur de réflexions FFX
    if (ffxMgr) {
        rt.rawSpecular.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
        rt.rayLength.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
        rt.depth.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
        rt.normal.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
        rt.roughness.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
        rt.motionVectors.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);

        ffxMgr->dispatchDenoiser(
            cmd,
            ctx.frameIndex,
            m_renderExtent.width,
            m_renderExtent.height,
            *rt.depth.image,
            *rt.normal.image,
            *rt.roughness.image);

        // FFXMgr remet depth, normal et roughness en eShaderReadOnlyOptimal à la fin de sa copie d'historique
        rt.depth.overrideTrackedState(vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
        rt.normal.overrideTrackedState(vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
        rt.roughness.overrideTrackedState(vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    }

    // 2. Dénoyeurs NVIDIA NRD (GI REBLUR_DIFFUSE + Ombres SIGMA_SHADOW_TRANSLUCENCY)
    const bool runNrdDiffuse = nrdMgr != nullptr;
    const bool runNrdShadow = ctx.hasPrimaryDirectionalLight && nrdMgr != nullptr;
    if (runNrdDiffuse || runNrdShadow) {
        if (runNrdShadow && !prevHasPrimaryLight) {
            nrdMgr->requestReset();
        }
        nrdMgr->dispatch(cmd, ctx, rt, runNrdDiffuse, runNrdShadow);
    }
    prevHasPrimaryLight = ctx.hasPrimaryDirectionalLight;

    // 3. Composition finale + Tonemapping vers la swapchain
    rt.directLighting.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    rt.normal.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    rt.depth.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    rt.roughness.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    if (showRawGI || !nrdMgr) {
        rt.rawDiffuseGI.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    } else {
        rt.denoisedDiffuseGI.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    }
    const bool useRawShadow = showRawShadow || !ctx.hasPrimaryDirectionalLight || !nrdMgr;
    if (useRawShadow) {
        rt.rawShadowTranslucency.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    } else {
        rt.denoisedShadow.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    }
    rt.albedoMetallic.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    rt.opaqueSceneHDR.transition(cmd, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite, true);

    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *compositionPipeline);
    updateCompositionDescriptorSet(ctx, rt);

    uint32_t compositionFlags =
        (ctx.isMenuOpen ? 1u : 0u) |
        (useRawShadow ? 4u : 0u);
    cmd.pushConstants<uint32_t>(*compositionPipelineLayout, vk::ShaderStageFlagBits::eCompute, 0, compositionFlags);

    cmd.bindDescriptorSets(
        vk::PipelineBindPoint::eCompute,
        *compositionPipelineLayout,
        0,
        *compositionDescriptorSets[ctx.swapchainImageIndex],
        nullptr);

    uint32_t groupCountX = (m_renderExtent.width + 15) / 16;
    uint32_t groupCountY = (m_renderExtent.height + 15) / 16;
    cmd.dispatch(groupCountX, groupCountY, 1);
}

void ModularDenoiserBackend::renderDebugUI()
{
    ImGui::TextColored(ImVec4(1.0f, 0.6f, 0.2f, 1.0f), "--- Backend : %s ---", getName());
    if (ffxMgr) {
        if (ImGui::SliderInt("FFX Réflexions maxSamples", &ffxMgr->maxSamples, 1, 64)) {
            ffxMaxSamples = ffxMgr->maxSamples;
        }
        if (ImGui::SliderFloat("FFX Réflexions stabilité", &ffxMgr->temporalStabilityFactor, 0.25f, 2.0f, "%.2f")) {
            ffxTemporalStability = ffxMgr->temporalStabilityFactor;
        }
        if (ImGui::Button("Reset historique FFX")) {
            ffxMgr->requestReset();
        }
    }
    if (nrdMgr) {
        ImGui::Separator();
        ImGui::TextColored(ImVec4(0.4f, 0.9f, 0.4f, 1.0f), "--- NVIDIA NRD (GI REBLUR + Ombres SIGMA) ---");
        ImGui::Checkbox("Afficher GI brute (sans NRD)", &showRawGI);
        ImGui::Checkbox("Afficher ombres brutes (sans SIGMA)", &showRawShadow);
        if (ImGui::SliderFloat("Split-screen NRD (Brut / Débruité)", &nrdMgr->getSplitScreen(), 0.0f, 1.0f, "%.2f")) {
            nrdSplitScreen = nrdMgr->getSplitScreen();
        }
        int maxAccum = static_cast<int>(nrdMgr->getReblurSettings().maxAccumulatedFrameNum);
        if (ImGui::SliderInt("REBLUR GI Frames max", &maxAccum, 1, static_cast<int>(nrd::REBLUR_MAX_HISTORY_FRAME_NUM))) {
            nrdMgr->getReblurSettings().maxAccumulatedFrameNum = static_cast<uint32_t>(maxAccum);
            nrdReblurSettings = nrdMgr->getReblurSettings();
        }
        if (ImGui::Checkbox("REBLUR GI Anti-Firefly", &nrdMgr->getReblurSettings().enableAntiFirefly)) {
            nrdReblurSettings = nrdMgr->getReblurSettings();
        }
        int sigmaFrames = static_cast<int>(nrdMgr->getSigmaSettings().maxStabilizedFrameNum);
        if (ImGui::SliderInt("SIGMA Ombres Frames stabilisées", &sigmaFrames, 0, static_cast<int>(nrd::SIGMA_MAX_HISTORY_FRAME_NUM))) {
            nrdMgr->getSigmaSettings().maxStabilizedFrameNum = static_cast<uint32_t>(sigmaFrames);
            nrdSigmaSettings = nrdMgr->getSigmaSettings();
        }
        if (ImGui::Button("Reset historique NRD")) {
            nrdMgr->requestReset();
        }
    }
}
