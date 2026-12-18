#include "sun_calc.hh"
#include "vulkan_app.hpp"

#include <algorithm>

#include "logic_engine.hh"

#include "imgui.h"
#include "imgui_impl_vulkan.h"

static float halton(uint32_t index, uint32_t base) {
  float f = 1.0f;
  float r = 0.0f;
  while (index > 0) {
    f /= static_cast<float>(base);
    r += f * static_cast<float>(index % base);
    index /= base;
  }
  return r;
}

void VulkanApp::generateBackgroundHDRMipmaps(
    vk::raii::CommandBuffer &commandBuffer) {
  renderTargets.opaqueSceneHDR.transition(commandBuffer,
                                          vk::ImageLayout::eTransferSrcOptimal,
                                          vk::PipelineStageFlagBits2::eTransfer,
                                          vk::AccessFlagBits2::eTransferRead);

  renderTargets.backgroundHDR.transition(
      commandBuffer, vk::ImageLayout::eTransferDstOptimal,
      vk::PipelineStageFlagBits2::eTransfer,
      vk::AccessFlagBits2::eTransferWrite, true);

  const uint32_t width = renderTargets.backgroundHDR.extent.width;
  const uint32_t height = renderTargets.backgroundHDR.extent.height;
  const uint32_t mipLevels = renderTargets.backgroundHDR.mipLevels;

  vk::ImageCopy copyRegion{
      .srcSubresource = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                         .mipLevel = 0,
                         .baseArrayLayer = 0,
                         .layerCount = 1},
      .srcOffset = {0, 0, 0},
      .dstSubresource = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                         .mipLevel = 0,
                         .baseArrayLayer = 0,
                         .layerCount = 1},
      .dstOffset = {0, 0, 0},
      .extent = {width, height, 1}};
  commandBuffer.copyImage(*renderTargets.opaqueSceneHDR.image,
                          vk::ImageLayout::eTransferSrcOptimal,
                          *renderTargets.backgroundHDR.image,
                          vk::ImageLayout::eTransferDstOptimal, copyRegion);

  vk::ImageMemoryBarrier2 mip0ToReadBarrier{
      .srcStageMask = vk::PipelineStageFlagBits2::eTransfer,
      .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
      .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader |
                      vk::PipelineStageFlagBits2::eFragmentShader,
      .dstAccessMask = vk::AccessFlagBits2::eShaderRead,
      .oldLayout = vk::ImageLayout::eTransferDstOptimal,
      .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = *renderTargets.backgroundHDR.image,
      .subresourceRange = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                           .baseMipLevel = 0,
                           .levelCount = 1,
                           .baseArrayLayer = 0,
                           .layerCount = 1}};
  commandBuffer.pipelineBarrier2(
      vk::DependencyInfo{.imageMemoryBarrierCount = 1,
                         .pImageMemoryBarriers = &mip0ToReadBarrier});

  if (mipLevels > 1 && *blurMipsPipeline) {
    renderTargets.backgroundHDRScratch.transition(
        commandBuffer, vk::ImageLayout::eGeneral,
        vk::PipelineStageFlagBits2::eComputeShader,
        vk::AccessFlagBits2::eShaderWrite, true);

    commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute,
                               *blurMipsPipeline);

    struct BlurPushConstants {
      uint32_t dstWidth;
      uint32_t dstHeight;
      uint32_t isVertical;
    };

    for (uint32_t mip = 1; mip < mipLevels; ++mip) {
      const uint32_t dstW = std::max(1u, width >> mip);
      const uint32_t dstH = std::max(1u, height >> mip);
      const uint32_t hIdx = (mip - 1) * 2;
      const uint32_t vIdx = hIdx + 1;

      // Passe horizontale + downsample 2x : backgroundHDR[mip - 1] ->
      // backgroundHDRScratch[mip]
      BlurPushConstants hPush{dstW, dstH, 0u};
      commandBuffer.pushConstants<BlurPushConstants>(
          *blurMipsPipelineLayout, vk::ShaderStageFlagBits::eCompute, 0, hPush);
      commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute,
                                       *blurMipsPipelineLayout, 0,
                                       *blurMipsDescriptorSets[hIdx], nullptr);
      commandBuffer.dispatch((dstW + 7) / 8, (dstH + 7) / 8, 1);

      vk::ImageMemoryBarrier2 scratchToReadBarrier{
          .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
          .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
          .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
          .dstAccessMask = vk::AccessFlagBits2::eShaderRead,
          .oldLayout = vk::ImageLayout::eGeneral,
          .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .image = *renderTargets.backgroundHDRScratch.image,
          .subresourceRange = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                               .baseMipLevel = mip,
                               .levelCount = 1,
                               .baseArrayLayer = 0,
                               .layerCount = 1}};

      vk::ImageMemoryBarrier2 dstToGeneralBarrier{
          .srcStageMask = vk::PipelineStageFlagBits2::eTransfer,
          .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
          .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
          .dstAccessMask = vk::AccessFlagBits2::eShaderWrite,
          .oldLayout = vk::ImageLayout::eTransferDstOptimal,
          .newLayout = vk::ImageLayout::eGeneral,
          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .image = *renderTargets.backgroundHDR.image,
          .subresourceRange = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                               .baseMipLevel = mip,
                               .levelCount = 1,
                               .baseArrayLayer = 0,
                               .layerCount = 1}};

      std::array<vk::ImageMemoryBarrier2, 2> midBarriers = {
          scratchToReadBarrier, dstToGeneralBarrier};
      commandBuffer.pipelineBarrier2(vk::DependencyInfo{
          .imageMemoryBarrierCount = static_cast<uint32_t>(midBarriers.size()),
          .pImageMemoryBarriers = midBarriers.data()});

      // Passe verticale : backgroundHDRScratch[mip] -> backgroundHDR[mip]
      BlurPushConstants vPush{dstW, dstH, 1u};
      commandBuffer.pushConstants<BlurPushConstants>(
          *blurMipsPipelineLayout, vk::ShaderStageFlagBits::eCompute, 0, vPush);
      commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute,
                                       *blurMipsPipelineLayout, 0,
                                       *blurMipsDescriptorSets[vIdx], nullptr);
      commandBuffer.dispatch((dstW + 7) / 8, (dstH + 7) / 8, 1);

      vk::ImageMemoryBarrier2 dstToReadBarrier{
          .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
          .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
          .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader |
                          vk::PipelineStageFlagBits2::eFragmentShader,
          .dstAccessMask = vk::AccessFlagBits2::eShaderRead,
          .oldLayout = vk::ImageLayout::eGeneral,
          .newLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .image = *renderTargets.backgroundHDR.image,
          .subresourceRange = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                               .baseMipLevel = mip,
                               .levelCount = 1,
                               .baseArrayLayer = 0,
                               .layerCount = 1}};
      commandBuffer.pipelineBarrier2(
          vk::DependencyInfo{.imageMemoryBarrierCount = 1,
                             .pImageMemoryBarriers = &dstToReadBarrier});
    }

    renderTargets.backgroundHDRScratch.overrideTrackedState(
        vk::ImageLayout::eShaderReadOnlyOptimal,
        vk::PipelineStageFlagBits2::eComputeShader,
        vk::AccessFlagBits2::eShaderRead);
  }

  renderTargets.backgroundHDR.overrideTrackedState(
      vk::ImageLayout::eShaderReadOnlyOptimal,
      vk::PipelineStageFlagBits2::eFragmentShader,
      vk::AccessFlagBits2::eShaderRead);
}

void VulkanApp::recordCommandBuffer(uint32_t imageIndex) {
  auto &commandBuffer = commandBuffers[frameIndex];

  commandBuffer.begin({});

  backgroundTexture.update(commandBuffer, cameraDescriptorSets[frameIndex]);

  for (auto &model : models) {
    if (*model->skin.descriptor_set) {
      skinMgr->dispatchSkinning(commandBuffer, model->skin);
      skinMgr->insertSkinningBarrier(commandBuffer,
                                     *model->skin.output_vertex_buffer);
    }

    model->updateBlas(commandBuffer, device);

    // Barrière pour attendre que la mise à jour du BLAS soit terminée avant de
    // construire le TLAS
    vk::MemoryBarrier blasBarrier{
        .srcAccessMask = vk::AccessFlagBits::eAccelerationStructureWriteKHR,
        .dstAccessMask = vk::AccessFlagBits::eAccelerationStructureReadKHR};
    commandBuffer.pipelineBarrier(
        vk::PipelineStageFlagBits::eAccelerationStructureBuildKHR,
        vk::PipelineStageFlagBits::eAccelerationStructureBuildKHR, {},
        blasBarrier, nullptr, nullptr);
  }

  vk::BufferDeviceAddressInfo instancesAddrInfo{
      .buffer = *instancesBuffers[frameIndex]};
  vk::DeviceAddress instancesDeviceAddress =
      device.getBufferAddress(instancesAddrInfo);
  vk::AccelerationStructureGeometryInstancesDataKHR instancesData{
      .arrayOfPointers = vk::False, .data = instancesDeviceAddress};
  vk::AccelerationStructureGeometryKHR geometry{
      .geometryType = vk::GeometryTypeKHR::eInstances,
      .geometry = instancesData};

  vk::BufferDeviceAddressInfo scratchAddrInfo{
      .buffer = *tlasScratchBuffers[frameIndex]};
  vk::DeviceAddress scratchAddress = device.getBufferAddress(scratchAddrInfo);

  vk::AccelerationStructureBuildGeometryInfoKHR buildInfo{
      .type = vk::AccelerationStructureTypeKHR::eTopLevel,
      .flags = vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastBuild,
      .mode = vk::BuildAccelerationStructureModeKHR::eBuild,
      .dstAccelerationStructure = *tlasHandles[frameIndex],
      .geometryCount = 1,
      .pGeometries = &geometry,
      .scratchData = scratchAddress};
  vk::AccelerationStructureBuildRangeInfoKHR buildRange{.primitiveCount =
                                                            blasInstancesCount,
                                                        .primitiveOffset = 0,
                                                        .firstVertex = 0,
                                                        .transformOffset = 0};
  const vk::AccelerationStructureBuildRangeInfoKHR *pBuildRange = &buildRange;
  commandBuffer.buildAccelerationStructuresKHR(buildInfo, pBuildRange);
  vk::MemoryBarrier barrier{
      .srcAccessMask = vk::AccessFlagBits::eAccelerationStructureWriteKHR,
      .dstAccessMask = vk::AccessFlagBits::eAccelerationStructureReadKHR};
  commandBuffer.pipelineBarrier(
      vk::PipelineStageFlagBits::eAccelerationStructureBuildKHR,
      vk::PipelineStageFlagBits::eFragmentShader |
          vk::PipelineStageFlagBits::eComputeShader,
      {}, barrier, nullptr, nullptr);

  // Before starting rendering, transition the swapchain image to
  // vk::ImageLayout::eGeneral (for compute writing)
  transition_image_layout(
      imageIndex, vk::ImageLayout::eUndefined, vk::ImageLayout::eGeneral,
      {},                                                 // srcAccessMask
      vk::AccessFlagBits2::eShaderWrite,                  // dstAccessMask
      vk::PipelineStageFlagBits2::eColorAttachmentOutput, // srcStage
      vk::PipelineStageFlagBits2::eComputeShader,         // dstStage
      vk::ImageAspectFlagBits::eColor);

  // Transition des cibles G-Buffer / Direct / Depth pour la passe géométrie
  renderTargets.depth.transition(
      commandBuffer, vk::ImageLayout::eDepthAttachmentOptimal,
      vk::PipelineStageFlagBits2::eEarlyFragmentTests |
          vk::PipelineStageFlagBits2::eLateFragmentTests,
      vk::AccessFlagBits2::eDepthStencilAttachmentRead |
          vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
      true);

  renderTargets.directLighting.transition(
      commandBuffer, vk::ImageLayout::eColorAttachmentOptimal,
      vk::PipelineStageFlagBits2::eColorAttachmentOutput,
      vk::AccessFlagBits2::eColorAttachmentWrite, true);

  renderTargets.albedoMetallic.transition(
      commandBuffer, vk::ImageLayout::eColorAttachmentOptimal,
      vk::PipelineStageFlagBits2::eColorAttachmentOutput,
      vk::AccessFlagBits2::eColorAttachmentWrite, true);
  renderTargets.normal.transition(
      commandBuffer, vk::ImageLayout::eColorAttachmentOptimal,
      vk::PipelineStageFlagBits2::eColorAttachmentOutput,
      vk::AccessFlagBits2::eColorAttachmentWrite, true);
  renderTargets.roughness.transition(
      commandBuffer, vk::ImageLayout::eColorAttachmentOptimal,
      vk::PipelineStageFlagBits2::eColorAttachmentOutput,
      vk::AccessFlagBits2::eColorAttachmentWrite, true);
  renderTargets.motionVectors.transition(
      commandBuffer, vk::ImageLayout::eColorAttachmentOptimal,
      vk::PipelineStageFlagBits2::eColorAttachmentOutput,
      vk::AccessFlagBits2::eColorAttachmentWrite, true);
  renderTargets.rayLength.transition(
      commandBuffer, vk::ImageLayout::eColorAttachmentOptimal,
      vk::PipelineStageFlagBits2::eColorAttachmentOutput,
      vk::AccessFlagBits2::eColorAttachmentWrite, true);

  vk::ClearValue clearColor = vk::ClearColorValue(0.0f, 0.0f, 0.0f, 1.f);
  vk::ClearValue clearDepth = vk::ClearDepthStencilValue(1.0f, 0);

  vk::RenderingAttachmentInfo depthAttachmentInfo = {
      .imageView = *renderTargets.depth.view,
      .imageLayout = vk::ImageLayout::eDepthAttachmentOptimal,
      .loadOp = vk::AttachmentLoadOp::eClear,
      .storeOp = vk::AttachmentStoreOp::eStore,
      .clearValue = clearDepth};

  std::array<vk::RenderingAttachmentInfo, 6> colorAttachments = {};
  colorAttachments[0] = vk::RenderingAttachmentInfo{
      .imageView = *renderTargets.directLighting.view,
      .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
      .loadOp = vk::AttachmentLoadOp::eClear,
      .storeOp = vk::AttachmentStoreOp::eStore,
      .clearValue = clearColor};
  colorAttachments[1] = vk::RenderingAttachmentInfo{
      .imageView = *renderTargets.albedoMetallic.view,
      .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
      .loadOp = vk::AttachmentLoadOp::eClear,
      .storeOp = vk::AttachmentStoreOp::eStore,
      .clearValue = vk::ClearColorValue(0.0f, 0.0f, 0.0f, 0.0f)};
  colorAttachments[2] = vk::RenderingAttachmentInfo{
      .imageView = *renderTargets.normal.view,
      .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
      .loadOp = vk::AttachmentLoadOp::eClear,
      .storeOp = vk::AttachmentStoreOp::eStore,
      .clearValue = vk::ClearColorValue(0.0f, 0.0f, 0.0f, 0.0f)};
  colorAttachments[3] = vk::RenderingAttachmentInfo{
      .imageView = *renderTargets.roughness.view,
      .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
      .loadOp = vk::AttachmentLoadOp::eClear,
      .storeOp = vk::AttachmentStoreOp::eStore,
      .clearValue = vk::ClearColorValue(0.0f, 0.0f, 0.0f, 0.0f)};
  colorAttachments[4] = vk::RenderingAttachmentInfo{
      .imageView = *renderTargets.motionVectors.view,
      .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
      .loadOp = vk::AttachmentLoadOp::eClear,
      .storeOp = vk::AttachmentStoreOp::eStore,
      .clearValue = vk::ClearColorValue(0.0f, 0.0f, 0.0f, 0.0f)};
  colorAttachments[5] = vk::RenderingAttachmentInfo{
      .imageView = *renderTargets.rayLength.view,
      .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
      .loadOp = vk::AttachmentLoadOp::eClear,
      .storeOp = vk::AttachmentStoreOp::eStore,
      .clearValue = vk::ClearColorValue(0.0f, 0.0f, 0.0f, 0.0f)};

  vk::RenderingInfo renderingInfo = {
      .renderArea = {.offset = {0, 0}, .extent = renderTargets.renderExtent},
      .layerCount = 1,
      .colorAttachmentCount = static_cast<uint32_t>(colorAttachments.size()),
      .pColorAttachments = colorAttachments.data(),
      .pDepthAttachment = &depthAttachmentInfo};

  commandBuffer.beginRendering(renderingInfo);

  commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics,
                             *graphicsPipeline);

  commandBuffer.setViewport(
      0, vk::Viewport(0.0f, 0.0f,
                      static_cast<float>(renderTargets.renderExtent.width),
                      static_cast<float>(renderTargets.renderExtent.height),
                      0.0f, 1.0f));
  commandBuffer.setScissor(
      0, vk::Rect2D(vk::Offset2D(0, 0), renderTargets.renderExtent));

  // Liaison des descripteurs pour la caméra/uniforms
  commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics,
                                   *pipelineLayout, 0,
                                   *cameraDescriptorSets[frameIndex], nullptr);

  commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics,
                                   *pipelineLayout, 1,
                                   *textureManager.getDescriptorSet(), nullptr);

  for (auto &model : models) {
    model->draw(commandBuffer, pipelineLayout, MaterialPassFilter::Opaque);
  }

  commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics,
                             *backgroundPipeline);
  commandBuffer.draw(3, 1, 0, 0);

  commandBuffer.endRendering();

  // Transition des cibles G-Buffer / Direct / Depth vers lecture Compute
  renderTargets.directLighting.transition(
      commandBuffer, vk::ImageLayout::eShaderReadOnlyOptimal,
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderRead);
  renderTargets.albedoMetallic.transition(
      commandBuffer, vk::ImageLayout::eShaderReadOnlyOptimal,
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderRead);
  renderTargets.normal.transition(commandBuffer,
                                  vk::ImageLayout::eShaderReadOnlyOptimal,
                                  vk::PipelineStageFlagBits2::eComputeShader,
                                  vk::AccessFlagBits2::eShaderRead);
  renderTargets.roughness.transition(commandBuffer,
                                     vk::ImageLayout::eShaderReadOnlyOptimal,
                                     vk::PipelineStageFlagBits2::eComputeShader,
                                     vk::AccessFlagBits2::eShaderRead);
  renderTargets.motionVectors.transition(
      commandBuffer, vk::ImageLayout::eShaderReadOnlyOptimal,
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderRead);
  renderTargets.rayLength.transition(commandBuffer,
                                     vk::ImageLayout::eShaderReadOnlyOptimal,
                                     vk::PipelineStageFlagBits2::eComputeShader,
                                     vk::AccessFlagBits2::eShaderRead);
  renderTargets.depth.transition(commandBuffer,
                                 vk::ImageLayout::eShaderReadOnlyOptimal,
                                 vk::PipelineStageFlagBits2::eComputeShader,
                                 vk::AccessFlagBits2::eShaderRead);

  // Passe Compute dédiée aux réflexions (pleine résolution en DLSS-RR, demi-résolution 2x2 temporelle en FFX)
  renderTargets.rawSpecular.transition(
      commandBuffer, vk::ImageLayout::eGeneral,
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderWrite, true);
  renderTargets.rayLength.transition(
      commandBuffer, vk::ImageLayout::eGeneral,
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderWrite);

  commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute,
                             *reflectionPipeline);
  std::array<vk::DescriptorSet, 3> reflectionSets = {
      *cameraDescriptorSets[frameIndex], *textureManager.getDescriptorSet(),
      *reflectionDescriptorSet};
  commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute,
                                   *reflectionPipelineLayout, 0,
                                   reflectionSets, nullptr);

  if (useDlssBackend()) {
    commandBuffer.dispatch((renderTargets.renderExtent.width + 7) / 8,
                           (renderTargets.renderExtent.height + 7) / 8, 1);
  } else {
    uint32_t halfW = (renderTargets.renderExtent.width + 1) / 2;
    uint32_t halfH = (renderTargets.renderExtent.height + 1) / 2;
    commandBuffer.dispatch((halfW + 7) / 8, (halfH + 7) / 8, 1);
  }

  renderTargets.rawSpecular.transition(
      commandBuffer, vk::ImageLayout::eShaderReadOnlyOptimal,
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderRead);
  renderTargets.rayLength.transition(
      commandBuffer, vk::ImageLayout::eShaderReadOnlyOptimal,
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderRead);

  // Passe Compute dédiée à la GI diffuse + Ombres directionnelles (pleine
  // résolution)
  renderTargets.rawDiffuseGI.transition(
      commandBuffer, vk::ImageLayout::eGeneral,
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderWrite, true);
  renderTargets.viewZ.transition(commandBuffer, vk::ImageLayout::eGeneral,
                                 vk::PipelineStageFlagBits2::eComputeShader,
                                 vk::AccessFlagBits2::eShaderWrite, true);
  renderTargets.normalRoughness.transition(
      commandBuffer, vk::ImageLayout::eGeneral,
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderWrite, true);
  renderTargets.rawShadowPenumbra.transition(
      commandBuffer, vk::ImageLayout::eGeneral,
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderWrite, true);
  renderTargets.rawShadowTranslucency.transition(
      commandBuffer, vk::ImageLayout::eGeneral,
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderWrite, true);

  commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, *giPipeline);
  std::array<vk::DescriptorSet, 3> giSets = {*cameraDescriptorSets[frameIndex],
                                             *textureManager.getDescriptorSet(),
                                             *giDescriptorSet};
  commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute,
                                   *giPipelineLayout, 0, giSets, nullptr);

  commandBuffer.dispatch((renderTargets.renderExtent.width + 7) / 8,
                         (renderTargets.renderExtent.height + 7) / 8, 1);

  renderTargets.rawDiffuseGI.transition(
      commandBuffer, vk::ImageLayout::eShaderReadOnlyOptimal,
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderRead);
  renderTargets.viewZ.transition(commandBuffer,
                                 vk::ImageLayout::eShaderReadOnlyOptimal,
                                 vk::PipelineStageFlagBits2::eComputeShader,
                                 vk::AccessFlagBits2::eShaderRead);
  renderTargets.normalRoughness.transition(
      commandBuffer, vk::ImageLayout::eShaderReadOnlyOptimal,
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderRead);
  renderTargets.rawShadowPenumbra.transition(
      commandBuffer, vk::ImageLayout::eShaderReadOnlyOptimal,
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderRead);
  renderTargets.rawShadowTranslucency.transition(
      commandBuffer, vk::ImageLayout::eShaderReadOnlyOptimal,
      vk::PipelineStageFlagBits2::eComputeShader,
      vk::AccessFlagBits2::eShaderRead);

  // Exécution du backend de reconstruction / dénoyage + passe transmissive + tonemapping
  currentFrameContext.swapchainImageIndex = imageIndex;
  currentFrameContext.swapchainImageView = *swapChainImageViews[imageIndex];
  const bool backendWritesSwapchain =
      reconstructionBackend && reconstructionBackend->writesFinalSwapchain();

  if (reconstructionBackend) {
    if (backendWritesSwapchain) {
      // DLSS-RR : assemble la scène opaque HDR bruitée dans rt.opaqueSceneHDR + guides matériaux
      reconstructionBackend->preTransmissivePass(
          commandBuffer, currentFrameContext, renderTargets);
    } else {
      // Modulaire (FFX + NRD) : débruite et compose la scène opaque HDR dans rt.opaqueSceneHDR
      reconstructionBackend->execute(commandBuffer, currentFrameContext,
                                     renderTargets);
    }
  }

  // Passe Forward Transmissive (matériaux avec transmission > 0.1) dans rt.opaqueSceneHDR
  std::vector<TransmissiveDrawItem> transmissiveDraws;
  for (auto &model : models) {
    model->collectTransmissiveDraws(transmissiveDraws, camera->Position);
  }

  if (!transmissiveDraws.empty()) {
    generateBackgroundHDRMipmaps(commandBuffer);

    std::sort(transmissiveDraws.begin(), transmissiveDraws.end(),
              [](const TransmissiveDrawItem &a, const TransmissiveDrawItem &b) {
                return a.distSq > b.distSq;
              });

    renderTargets.opaqueSceneHDR.transition(
        commandBuffer, vk::ImageLayout::eColorAttachmentOptimal,
        vk::PipelineStageFlagBits2::eColorAttachmentOutput,
        vk::AccessFlagBits2::eColorAttachmentRead |
            vk::AccessFlagBits2::eColorAttachmentWrite);

    renderTargets.depth.transition(
        commandBuffer, vk::ImageLayout::eDepthAttachmentOptimal,
        vk::PipelineStageFlagBits2::eEarlyFragmentTests |
            vk::PipelineStageFlagBits2::eLateFragmentTests,
        vk::AccessFlagBits2::eDepthStencilAttachmentRead |
            vk::AccessFlagBits2::eDepthStencilAttachmentWrite);

    renderTargets.viewZ.transition(commandBuffer,
                                   vk::ImageLayout::eShaderReadOnlyOptimal,
                                   vk::PipelineStageFlagBits2::eFragmentShader,
                                   vk::AccessFlagBits2::eShaderRead);

    vk::RenderingAttachmentInfo hdrColorAttachment{
        .imageView = *renderTargets.opaqueSceneHDR.view,
        .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
        .loadOp = vk::AttachmentLoadOp::eLoad,
        .storeOp = vk::AttachmentStoreOp::eStore};

    vk::RenderingAttachmentInfo depthAttachment{
        .imageView = *renderTargets.depth.view,
        .imageLayout = vk::ImageLayout::eDepthAttachmentOptimal,
        .loadOp = vk::AttachmentLoadOp::eLoad,
        .storeOp = vk::AttachmentStoreOp::eStore};

    vk::RenderingInfo transmissiveRenderingInfo{
        .renderArea = {.offset = {0, 0}, .extent = renderTargets.renderExtent},
        .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &hdrColorAttachment,
        .pDepthAttachment = &depthAttachment};

    commandBuffer.beginRendering(transmissiveRenderingInfo);
    commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics,
                               *transmissivePipeline);
    commandBuffer.setViewport(
        0, vk::Viewport(0.0f, 0.0f,
                        static_cast<float>(renderTargets.renderExtent.width),
                        static_cast<float>(renderTargets.renderExtent.height),
                        0.0f, 1.0f));
    commandBuffer.setScissor(
        0, vk::Rect2D(vk::Offset2D(0, 0), renderTargets.renderExtent));

    std::array<vk::DescriptorSet, 3> transmissiveSets = {
        *cameraDescriptorSets[frameIndex], *textureManager.getDescriptorSet(),
        *transmissiveDescriptorSet};
    commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics,
                                     *transmissivePipelineLayout, 0,
                                     transmissiveSets, nullptr);

    const vk::raii::Buffer *boundIndexBuffer = nullptr;
    for (const auto &item : transmissiveDraws) {
      if (item.indexBuffer != boundIndexBuffer) {
        commandBuffer.bindIndexBuffer(**item.indexBuffer, 0,
                                      vk::IndexType::eUint32);
        boundIndexBuffer = item.indexBuffer;
      }
      item.primitive->draw(commandBuffer, transmissivePipelineLayout,
                           *item.vertexBuffer, item.modelMatrix,
                           item.prevModelMatrix);
    }

    commandBuffer.endRendering();
  }

  if (!backendWritesSwapchain && reconstructionBackend) {
    reconstructionBackend->postTransmissivePass(
        commandBuffer, currentFrameContext, renderTargets);
  }

  if (backendWritesSwapchain) {
    // DLSS-RR : évalue DLSSD (rt.opaqueSceneHDR -> m_dlssOutputColor @ displayExtent) + tonemap vers Swapchain
    reconstructionBackend->execute(commandBuffer, currentFrameContext,
                                   renderTargets);
  } else {
    // Modulaire/FSR : tonemap de la source fournie par le backend vers la Swapchain.
    TrackedImage* tonemapSource = reconstructionBackend
        ? reconstructionBackend->getTonemapSource(renderTargets)
        : &renderTargets.opaqueSceneHDR;
    if (!tonemapSource) {
      tonemapSource = &renderTargets.opaqueSceneHDR;
    }
    tonemapSource->transition(
        commandBuffer, vk::ImageLayout::eShaderReadOnlyOptimal,
        vk::PipelineStageFlagBits2::eComputeShader,
        vk::AccessFlagBits2::eShaderRead);

    vk::DescriptorImageInfo hdrInfo{
        .sampler = *tonemapSampler,
        .imageView = *tonemapSource->view,
        .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::WriteDescriptorSet hdrWrite{
        .dstSet = *tonemapDescriptorSets[imageIndex],
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = vk::DescriptorType::eCombinedImageSampler,
        .pImageInfo = &hdrInfo};
    device.updateDescriptorSets(hdrWrite, nullptr);

    commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, *tonemapPipeline);
    uint32_t isMenuOpenFlag = uiMode ? 1u : 0u;
    commandBuffer.pushConstants<uint32_t>(*tonemapPipelineLayout,
                                          vk::ShaderStageFlagBits::eCompute, 0,
                                          isMenuOpenFlag);
    commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute,
                                     *tonemapPipelineLayout, 0,
                                     *tonemapDescriptorSets[imageIndex], nullptr);
    commandBuffer.dispatch((swapChainExtent.width + 15) / 16,
                           (swapChainExtent.height + 15) / 16, 1);
  }

  // 2. Transition de la Swapchain : eGeneral -> eColorAttachmentOptimal (pour
  // ImGui)
  transition_image_layout(imageIndex, vk::ImageLayout::eGeneral,
                          vk::ImageLayout::eColorAttachmentOptimal,
                          vk::AccessFlagBits2::eShaderWrite,
                          vk::AccessFlagBits2::eColorAttachmentWrite,
                          vk::PipelineStageFlagBits2::eComputeShader,
                          vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                          vk::ImageAspectFlagBits::eColor);

  // 3. Passe Dynamic Rendering pour ImGui
  vk::RenderingAttachmentInfo uiAttachmentInfo = {
      .imageView = *swapChainImageViews[imageIndex],
      .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
      .loadOp = vk::AttachmentLoadOp::eLoad, // Conservation du rendu 3D de fond
      .storeOp = vk::AttachmentStoreOp::eStore};

  vk::RenderingInfo uiRenderingInfo = {
      .renderArea = {.offset = {0, 0}, .extent = swapChainExtent},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &uiAttachmentInfo};

  commandBuffer.beginRendering(uiRenderingInfo);
  ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), *commandBuffer);
  commandBuffer.endRendering();

  // 4. Transition finale : eColorAttachmentOptimal -> ePresentSrcKHR
  transition_image_layout(imageIndex, vk::ImageLayout::eColorAttachmentOptimal,
                          vk::ImageLayout::ePresentSrcKHR,
                          vk::AccessFlagBits2::eColorAttachmentWrite, {},
                          vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                          vk::PipelineStageFlagBits2::eBottomOfPipe,
                          vk::ImageAspectFlagBits::eColor);

  commandBuffer.end();
}

void VulkanApp::updateUniformBuffer(uint32_t currentImage) {
  static glm::mat4 previousViewProjNoJitter = glm::mat4(1.f);
  static glm::mat4 previousView = glm::mat4(1.f);
  static glm::mat4 previousProj = glm::mat4(1.f);
  static glm::mat4 previousProjNoJitter = glm::mat4(1.f);
  static bool hasPreviousCamera = false;
  static glm::vec3 previousCameraPosition{0.0f};
  static glm::vec3 previousCameraFront{0.0f, 0.0f, -1.0f};
  static float previousZoom = 45.0f;
  static uint32_t frameCounter = 0;

  // Logic next frame
  logicEngine->nextFrame(this);

  // Camera and projection matrices (shared by all objects)
  glm::mat4 view = camera->GetViewMatrix();
  const vk::Extent2D aspectExtent =
      (renderTargets.displayExtent.width > 0 && renderTargets.displayExtent.height > 0)
          ? renderTargets.displayExtent
          : renderTargets.renderExtent;
  constexpr float cameraNear = 0.1f;
  constexpr float cameraFar = 1500.0f;
  glm::mat4 projNoJitter = glm::perspective(
      glm::radians(camera->Zoom),
      static_cast<float>(aspectExtent.width) /
          static_cast<float>(aspectExtent.height),
      cameraNear, cameraFar);
  projNoJitter[1][1] *= -1.0f; // Flip Y pour Vulkan

  const bool firstCameraFrame = !hasPreviousCamera;
  if (firstCameraFrame) {
    previousView = view;
    previousProj = projNoJitter;
    previousProjNoJitter = projNoJitter;
    previousViewProjNoJitter = projNoJitter * view;
    hasPreviousCamera = true;
  }

  const bool cameraCut = !firstCameraFrame && (
      glm::length(camera->Position - previousCameraPosition) > 2.0f ||
      std::abs(camera->Zoom - previousZoom) > 5.0f ||
      glm::dot(camera->Front, previousCameraFront) < 0.5f);

  glm::vec2 jitter{0.0f, 0.0f};
  glm::mat4 proj = projNoJitter;

  if (useDlssBackend()) {
    // Formule officielle NVIDIA : phaseCount = ceil(8 * scaleFactor^2)
    float scaleX =
        static_cast<float>(renderTargets.displayExtent.width) /
        static_cast<float>(std::max(renderTargets.renderExtent.width, 1u));
    uint32_t phaseCount =
        std::max(8u, static_cast<uint32_t>(std::ceil(8.0f * scaleX * scaleX)));
    uint32_t jitterIndex =
        (frameCounter % phaseCount) + 1u; // +1 pour éviter halton(0) = 0

    jitter.x = halton(jitterIndex, 2) - 0.5f; // [-0.5, +0.5]
    jitter.y = halton(jitterIndex, 3) - 0.5f; // [-0.5, +0.5]

    // Décalage en clip-space NDC (largeur NDC = 2.0)
    proj[2][0] += (2.0f * jitter.x) /
                  static_cast<float>(renderTargets.renderExtent.width);
    proj[2][1] += (2.0f * jitter.y) /
                  static_cast<float>(renderTargets.renderExtent.height);
  }
#ifdef ENABLE_FSR
  else if (useFsrBackend()) {
    auto* fsr = dynamic_cast<FsrBackend*>(reconstructionBackend.get());
    if (fsr && fsr->getJitterOffset(
            renderTargets.renderExtent, renderTargets.displayExtent,
            frameCounter, jitter)) {
      // Équivalent direct de translate(2 * jitter.x / W, -2 * jitter.y / H) * proj
      // pour une projection GLM dont clip.w = -z_view.
      proj[2][0] -= (2.0f * jitter.x) /
                    static_cast<float>(renderTargets.renderExtent.width);
      proj[2][1] += (2.0f * jitter.y) /
                    static_cast<float>(renderTargets.renderExtent.height);
    }
  }
#endif

  float time = glfwGetTime();

  CameraUBO ubo{};
  ubo.view = view;
  ubo.prevViewProj = previousViewProjNoJitter;
  ubo.proj = proj;
  ubo.projNoJitter = projNoJitter;
  ubo.jitterOffset = jitter;
  ubo.camPos = glm::vec4(camera->Position, 1.f);
  ubo.time = time;

  glm::vec3 sunDir = SunCalc::calculateSunDirection(
      logicEngine->year, logicEngine->month, logicEngine->day,
      logicEngine->hourUTC, logicEngine->latitude, logicEngine->longitude);

  ubo.sunDir = glm::vec4(sunDir, 0.0f);
  float sunElevation = std::max(ubo.sunDir.y, 0.0f);
  float opticalDepth = 1.0f / (sunElevation + 0.05f);
  glm::vec3 extinction =
      glm::exp(-glm::vec3(0.15f, 0.3f, 0.65f) * opticalDepth);
  // Couleur et intensité finale du soleil directe (HDR)
  ubo.sunColor = glm::vec4(glm::vec3(12.0f, 11.0f, 9.0f) * extinction, 1.f);
  ubo.fullResReflections = useDlssBackend() ? 1u : 0u;
  ubo.frameCounter = frameCounter++;
  ubo.invViewProj = glm::inverse(proj * view);

  currentFrameContext.frameIndex = currentImage;
  currentFrameContext.cameraUniformBuffer = *cameraUniformBuffers[currentImage];
  currentFrameContext.isMenuOpen = uiMode;
  currentFrameContext.frameCounter = ubo.frameCounter;
  currentFrameContext.view = ubo.view;
  currentFrameContext.proj = ubo.proj;
  currentFrameContext.projNoJitter = projNoJitter;
  currentFrameContext.prevViewProj = previousViewProjNoJitter;
  currentFrameContext.prevView = previousView;
  currentFrameContext.prevProj = previousProj;
  currentFrameContext.prevProjNoJitter = previousProjNoJitter;
  currentFrameContext.jitterOffset = jitter;
  currentFrameContext.cameraNear = cameraNear;
  currentFrameContext.cameraFar = cameraFar;
  currentFrameContext.cameraFovAngleVertical = glm::radians(camera->Zoom);
  currentFrameContext.resetHistory = firstCameraFrame || cameraCut;
  currentFrameContext.deltaTimeMs =
      (deltaTime > 0.0f) ? std::clamp(deltaTime * 1000.0f, 0.5f, 200.0f)
                         : 16.66f;

  if (reconstructionBackend) {
    reconstructionBackend->updateFrameConstants(currentFrameContext);
  }

  previousCameraPosition = camera->Position;
  previousCameraFront = camera->Front;
  previousZoom = camera->Zoom;
  previousView = ubo.view;
  previousProj = ubo.proj;
  previousProjNoJitter = projNoJitter;
  previousViewProjNoJitter = projNoJitter * ubo.view;

  std::vector<Light> lights;

  float sunHorizonFade = std::clamp((sunDir.y + 0.05f) / 0.05f, 0.0f, 1.0f);
  if (sunHorizonFade > 0.0f) {
    lights.push_back(
        Light{glm::vec4(sunDir, 0.0f),
              glm::vec4(glm::vec3(ubo.sunColor) * sunHorizonFade, 0.00465f), 1u,
              0.0f, glm::vec2(0.0f)});
  }

  // Lune (direction opposée au soleil, cohérente avec sky_prefilter.slang)
  glm::vec3 moonDir = -sunDir;
  float nightFactor = std::clamp(-sunDir.y * 4.0f, 0.0f, 1.0f);
  if (moonDir.y > 0.0f && nightFactor > 0.0f) {
    float moonHorizonFade = std::clamp(moonDir.y * 5.0f, 0.0f, 1.0f);
    glm::vec3 moonColor =
        glm::vec3(0.40f, 0.50f, 0.75f) * (nightFactor * moonHorizonFade);
    lights.push_back(Light{glm::vec4(moonDir, 0.0f),
                           glm::vec4(moonColor, 0.0045f), 1u, 0.0f,
                           glm::vec2(0.0f)});
  }

  // Récupération automatique des lumières depuis les sphères émissives des
  // modèles glTF
  for (const auto &model : models) {
    model->collectEmissiveLights(lights);
  }

  const uint32_t lightCount =
      static_cast<uint32_t>(std::min<size_t>(lights.size(), MAX_LIGHTS));
  ubo.lightCount = lightCount;

  currentFrameContext.lightBuffer = *lightBuffers[currentImage];
  if (lightCount > 0 && lights[0].isSun == 1u) {
    currentFrameContext.hasPrimaryDirectionalLight = true;
    currentFrameContext.primaryLightDir =
        glm::normalize(glm::vec3(lights[0].posOrDir));
  } else {
    currentFrameContext.hasPrimaryDirectionalLight = false;
    currentFrameContext.primaryLightDir = glm::vec3(0.0f, 1.0f, 0.0f);
  }

  memcpy(cameraUniformBuffersMapped[currentImage], &ubo, sizeof(ubo));
  memcpy(lightBuffersMapped[currentImage], lights.data(),
         sizeof(Light) * lightCount);
}

void VulkanApp::drawFrame() {
  if (reconstructionRebuildPending) {
    device.waitIdle();
    activeReconstructionMode = pendingReconstructionMode;
    reconstructionRebuildPending = false;
    rebuildReconstructionPipeline();
  }

  float currentFrame = static_cast<float>(glfwGetTime());
  deltaTime = currentFrame - lastFrame;
  lastFrame = currentFrame;

  if (logicEngine->autoTimeCycle) {
    logicEngine->hourUTC += (24.0 / 600.0) * static_cast<double>(deltaTime) *
                            static_cast<double>(logicEngine->timeCycleSpeed);
    if (logicEngine->hourUTC >= 24.0)
      logicEngine->hourUTC -= 24.0;
    if (logicEngine->hourUTC < 0.0)
      logicEngine->hourUTC += 24.0;
  }

  // On limite le deltaTime pour la physique
  float physicsDeltaTime = std::clamp(deltaTime, 0.0f, 0.1f);

  // input
  // -----
  processInput(window);

  if (!physicsPaused) {
    physicsWorld->step(physicsDeltaTime * physicsSpeed);
  }

  // Note: inFlightFences, presentCompleteSemaphores, and commandBuffers are
  // indexed by frameIndex,
  //       while renderFinishedSemaphores is indexed by imageIndex
  auto fenceResult =
      device.waitForFences(*inFlightFences[frameIndex], vk::True, UINT64_MAX);
  if (fenceResult != vk::Result::eSuccess) {
    throw std::runtime_error("failed to wait for fence!");
  }

  uint32_t imageIndex = 0;
  try {
    auto [result, index] = swapChain.acquireNextImage(
        UINT64_MAX, *presentCompleteSemaphores[frameIndex], nullptr);

    if (result == vk::Result::eErrorOutOfDateKHR) {
      recreateSwapChain();
      return;
    }
    if (result == vk::Result::eSuboptimalKHR) {
      // L'image et le sémaphore sont acquis : rendre cette frame pour consommer
      // le sémaphore, puis recréer le swapchain après le present.
      framebufferResized = true;
    }
    imageIndex = index;
  } catch (const vk::OutOfDateKHRError &) {
    recreateSwapChain();
    return;
  } catch (const vk::SystemError &e) {
    if (e.code() == vk::Result::eErrorOutOfDateKHR) {
      recreateSwapChain();
      return;
    }
    throw;
  }

  device.resetFences(*inFlightFences[frameIndex]);

  renderUI();

  updateUniformBuffer(frameIndex);

  // 1. Mise à jour des matrices des modèles physiques depuis Jolt AVANT de
  // reconstruire le TLAS !
  for (auto &entity : physicsEntities) {
    glm::mat4 objectMatrix =
        physicsWorld->get_body_pose(entity.physicsBodyId).to_matrix();
    entity.graphicModel->setModelTransform(objectMatrix);
  }

  updateTlasInstances(frameIndex);

  commandBuffers[frameIndex].reset();
  recordCommandBuffer(imageIndex);

  vk::PipelineStageFlags waitDestinationStageMask(
      vk::PipelineStageFlagBits::eColorAttachmentOutput);
  const vk::SubmitInfo submitInfo{
      .waitSemaphoreCount = 1,
      .pWaitSemaphores = &*presentCompleteSemaphores[frameIndex],
      .pWaitDstStageMask = &waitDestinationStageMask,
      .commandBufferCount = 1,
      .pCommandBuffers = &*commandBuffers[frameIndex],
      .signalSemaphoreCount = 1,
      .pSignalSemaphores = &*renderFinishedSemaphores[imageIndex]};
  graphicsQueue.submit(submitInfo, *inFlightFences[frameIndex]);

  const vk::PresentInfoKHR presentInfoKHR{
      .waitSemaphoreCount = 1,
      .pWaitSemaphores = &*renderFinishedSemaphores[imageIndex],
      .swapchainCount = 1,
      .pSwapchains = &*swapChain,
      .pImageIndices = &imageIndex};
  try {
    auto result = graphicsQueue.presentKHR(presentInfoKHR);
    if (result == vk::Result::eSuboptimalKHR ||
        result == vk::Result::eErrorOutOfDateKHR || framebufferResized) {
      framebufferResized = false;
      recreateSwapChain();
    }
  } catch (const vk::OutOfDateKHRError &) {
    framebufferResized = false;
    recreateSwapChain();
  } catch (const vk::SystemError &e) {
    if (e.code() == vk::Result::eErrorOutOfDateKHR ||
        e.code() == vk::Result::eSuboptimalKHR) {
      framebufferResized = false;
      recreateSwapChain();
    } else {
      throw;
    }
  }
  frameIndex = (frameIndex + 1) % MAX_FRAMES_IN_FLIGHT;
}
