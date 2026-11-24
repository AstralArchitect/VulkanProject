#include "sun_calc.hh"
#include "vulkan_app.hpp"

#include "logic_engine.hh"

#include "imgui.h"
#include "imgui_impl_vulkan.h"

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

  // Transition depth image to depth attachment optimal layout
  transition_image_layout(&depthImage, vk::ImageLayout::eUndefined,
                          vk::ImageLayout::eDepthAttachmentOptimal,
                          vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
                          vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
                          vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                              vk::PipelineStageFlagBits2::eLateFragmentTests,
                          vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                              vk::PipelineStageFlagBits2::eLateFragmentTests,
                          vk::ImageAspectFlagBits::eDepth);

  // Transition color image to color attachment optimal layout
  transition_image_layout(
      &colorImage, vk::ImageLayout::eUndefined,
      vk::ImageLayout::eColorAttachmentOptimal, {},       // srcAccessMask
      vk::AccessFlagBits2::eColorAttachmentWrite,         // dstAccessMask
      vk::PipelineStageFlagBits2::eColorAttachmentOutput, // srcStage
      vk::PipelineStageFlagBits2::eColorAttachmentOutput, // dstStage
      vk::ImageAspectFlagBits::eColor);

  for (unsigned long i = 0; i < unsigned(long(sizeof(renderImages) / sizeof(vk::raii::Image))); i++) {
    transition_image_layout(
        &(renderImages[i]), vk::ImageLayout::eUndefined,
        vk::ImageLayout::eColorAttachmentOptimal, {},       // srcAccessMask
        vk::AccessFlagBits2::eColorAttachmentWrite,         // dstAccessMask
        vk::PipelineStageFlagBits2::eColorAttachmentOutput, // srcStage
        vk::PipelineStageFlagBits2::eColorAttachmentOutput, // dstStage
        vk::ImageAspectFlagBits::eColor);
  }

  vk::ClearValue clearColor = vk::ClearColorValue(0.0f, 0.0f, 0.0f, 1.f);
  vk::ClearValue clearDepth = vk::ClearDepthStencilValue(1.0f, 0);

  vk::RenderingAttachmentInfo depthAttachmentInfo = {
      .imageView = depthImageView,
      .imageLayout = vk::ImageLayout::eDepthAttachmentOptimal,
      .loadOp = vk::AttachmentLoadOp::eClear,
      .storeOp = vk::AttachmentStoreOp::eDontCare,
      .clearValue = clearDepth};

  std::array<vk::RenderingAttachmentInfo, 6> colorAttachments = {};
  colorAttachments[0] = vk::RenderingAttachmentInfo{
      .imageView = *colorImageView,
      .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
      .loadOp = vk::AttachmentLoadOp::eClear,
      .storeOp = vk::AttachmentStoreOp::eStore,
      .clearValue = clearColor};
  colorAttachments[1] = vk::RenderingAttachmentInfo{
      .imageView = *renderImagesView[0],
      .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
      .loadOp = vk::AttachmentLoadOp::eClear,
      .storeOp = vk::AttachmentStoreOp::eStore,
      .clearValue = vk::ClearColorValue(0.0f, 0.0f, 0.0f, 0.0f)};
  colorAttachments[2] = vk::RenderingAttachmentInfo{
      .imageView = *renderImagesView[1],
      .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
      .loadOp = vk::AttachmentLoadOp::eClear,
      .storeOp = vk::AttachmentStoreOp::eStore,
      .clearValue = vk::ClearColorValue(0.0f, 0.0f, 0.0f, 0.0f)};
  colorAttachments[3] = vk::RenderingAttachmentInfo{
      .imageView = *renderImagesView[2],
      .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
      .loadOp = vk::AttachmentLoadOp::eClear,
      .storeOp = vk::AttachmentStoreOp::eStore,
      .clearValue = vk::ClearColorValue(0.0f, 0.0f, 0.0f, 0.0f)};
  colorAttachments[4] = vk::RenderingAttachmentInfo{
      .imageView = *renderImagesView[3],
      .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
      .loadOp = vk::AttachmentLoadOp::eClear,
      .storeOp = vk::AttachmentStoreOp::eStore,
      .clearValue = vk::ClearColorValue(0.0f, 0.0f, 0.0f, 0.0f)};
  colorAttachments[5] = vk::RenderingAttachmentInfo{
      .imageView = *renderImagesView[4],
      .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
      .loadOp = vk::AttachmentLoadOp::eClear,
      .storeOp = vk::AttachmentStoreOp::eStore,
      .clearValue = vk::ClearColorValue(0.0f, 0.0f, 0.0f, 0.0f)};
  vk::RenderingInfo renderingInfo = {
      .renderArea = {.offset = {0, 0}, .extent = swapChainExtent},
      .layerCount = 1,
      .colorAttachmentCount = static_cast<uint32_t>(colorAttachments.size()),
      .pColorAttachments = colorAttachments.data(),
      .pDepthAttachment = &depthAttachmentInfo};

  commandBuffer.beginRendering(renderingInfo);

  commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics,
                             *graphicsPipeline);

  commandBuffer.setViewport(
      0, vk::Viewport(0.0f, 0.0f, static_cast<float>(swapChainExtent.width),
                      static_cast<float>(swapChainExtent.height), 0.0f, 1.0f));
  commandBuffer.setScissor(0, vk::Rect2D(vk::Offset2D(0, 0), swapChainExtent));

  // Liaison des descripteurs pour la caméra/uniforms
  commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics,
                                   *pipelineLayout, 0,
                                   *cameraDescriptorSets[frameIndex], nullptr);

  commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eGraphics,
                                   *pipelineLayout, 1,
                                   *textureManager.getDescriptorSet(), nullptr);

  for (auto &model : models) {
    model->draw(commandBuffer, pipelineLayout);
  }

  commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics,
                             *backgroundPipeline);
  commandBuffer.draw(3, 1, 0, 0);

  commandBuffer.endRendering();

  transition_image_layout(&colorImage, vk::ImageLayout::eColorAttachmentOptimal,
                          vk::ImageLayout::eShaderReadOnlyOptimal,
                          vk::AccessFlagBits2::eColorAttachmentWrite,
                          vk::AccessFlagBits2::eShaderRead,
                          vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                          vk::PipelineStageFlagBits2::eComputeShader,
                          vk::ImageAspectFlagBits::eColor);
  for (int i = 0; i < sizeof(renderImages) / sizeof(vk::raii::Image); i++) {
    transition_image_layout(&renderImages[i],
                            vk::ImageLayout::eColorAttachmentOptimal,
                            vk::ImageLayout::eShaderReadOnlyOptimal,
                            vk::AccessFlagBits2::eColorAttachmentWrite,
                            vk::AccessFlagBits2::eShaderRead,
                            vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                            vk::PipelineStageFlagBits2::eComputeShader,
                            vk::ImageAspectFlagBits::eColor);
  }
  transition_image_layout(&depthImage, vk::ImageLayout::eDepthAttachmentOptimal,
                          vk::ImageLayout::eShaderReadOnlyOptimal,
                          vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
                          vk::AccessFlagBits2::eShaderRead,
                          vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                              vk::PipelineStageFlagBits2::eLateFragmentTests,
                          vk::PipelineStageFlagBits2::eComputeShader,
                          vk::ImageAspectFlagBits::eDepth);

  if (logicEngine->enableReflections) {
    // 0. Passe Compute dédiée aux réflexions (demi-résolution 2x2 temporelle, zéro overdraw)
    transition_image_layout(&reflectionImage, vk::ImageLayout::eUndefined,
                            vk::ImageLayout::eGeneral, {},
                            vk::AccessFlagBits2::eShaderWrite,
                            vk::PipelineStageFlagBits2::eTopOfPipe,
                            vk::PipelineStageFlagBits2::eComputeShader,
                            vk::ImageAspectFlagBits::eColor);
    transition_image_layout(&renderImages[4], vk::ImageLayout::eShaderReadOnlyOptimal,
                            vk::ImageLayout::eGeneral,
                            vk::AccessFlagBits2::eShaderRead,
                            vk::AccessFlagBits2::eShaderWrite,
                            vk::PipelineStageFlagBits2::eComputeShader,
                            vk::PipelineStageFlagBits2::eComputeShader,
                            vk::ImageAspectFlagBits::eColor);

    commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, *reflectionPipeline);
    std::array<vk::DescriptorSet, 3> reflectionSets = {
        *cameraDescriptorSets[frameIndex],
        *textureManager.getDescriptorSet(),
        *reflectionDescriptorSet
    };
    commandBuffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute,
                                     *reflectionPipelineLayout, 0,
                                     reflectionSets, nullptr);

    uint32_t halfW = (swapChainExtent.width + 1) / 2;
    uint32_t halfH = (swapChainExtent.height + 1) / 2;
    commandBuffer.dispatch((halfW + 7) / 8, (halfH + 7) / 8, 1);

    transition_image_layout(&reflectionImage, vk::ImageLayout::eGeneral,
                            vk::ImageLayout::eShaderReadOnlyOptimal,
                            vk::AccessFlagBits2::eShaderWrite,
                            vk::AccessFlagBits2::eShaderRead,
                            vk::PipelineStageFlagBits2::eComputeShader,
                            vk::PipelineStageFlagBits2::eComputeShader,
                            vk::ImageAspectFlagBits::eColor);
    transition_image_layout(&renderImages[4], vk::ImageLayout::eGeneral,
                            vk::ImageLayout::eShaderReadOnlyOptimal,
                            vk::AccessFlagBits2::eShaderWrite,
                            vk::AccessFlagBits2::eShaderRead,
                            vk::PipelineStageFlagBits2::eComputeShader,
                            vk::PipelineStageFlagBits2::eComputeShader,
                            vk::ImageAspectFlagBits::eColor);

    ffxMgr->dispatchDenoiser(commandBuffer, frameIndex, swapChainExtent.width,
                             swapChainExtent.height, *depthImage,
                             *renderImages[1], *renderImages[2]);
  }

  // 1. Exécution du compute shader de composition 3D
  commandBuffer.bindPipeline(vk::PipelineBindPoint::eCompute,
                             *compositionPipeline);

  updateCompositionDescriptorSet(imageIndex, frameIndex);

  uint32_t compositionFlags = (uiMode ? 1u : 0u) | (logicEngine->enableReflections ? 2u : 0u);
  commandBuffer.pushConstants<uint32_t>(*compositionPipelineLayout,
                                        vk::ShaderStageFlagBits::eCompute, 0,
                                        compositionFlags);

  commandBuffer.bindDescriptorSets(
      vk::PipelineBindPoint::eCompute, *compositionPipelineLayout, 0,
      *compositionDescriptorSets[imageIndex], nullptr);
  uint32_t groupCountX = (swapChainExtent.width + 15) / 16;
  uint32_t groupCountY = (swapChainExtent.height + 15) / 16;
  commandBuffer.dispatch(groupCountX, groupCountY, 1);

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

void VulkanApp::updateCompositionDescriptorSet(uint32_t imageIndex,
                                               uint32_t frameIndex) {
  vk::DescriptorImageInfo directColorInfo{
      .imageView = *colorImageView,
      .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
  vk::DescriptorImageInfo reflectionInfo{
      .imageView =
          *ffxMgr->images.ffxHistoryRadianceViews[((frameIndex % 2) + 1) % 2],
      .imageLayout = vk::ImageLayout::eGeneral};
  vk::DescriptorImageInfo normalInfo{
      .imageView = *renderImagesView[1],
      .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
  vk::DescriptorImageInfo depthInfo{
      .imageView = *depthImageView,
      .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
  vk::DescriptorImageInfo outputImageInfo{
      .imageView = *swapChainImageViews[imageIndex],
      .imageLayout = vk::ImageLayout::eGeneral};
  vk::DescriptorImageInfo roughnessInfo{
      .imageView = *renderImagesView[2],
      .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};

  std::array<vk::WriteDescriptorSet, 6> descriptorWrites = {
      vk::WriteDescriptorSet{.dstSet = *compositionDescriptorSets[imageIndex],
                             .dstBinding = 0,
                             .descriptorCount = 1,
                             .descriptorType =
                                 vk::DescriptorType::eSampledImage,
                             .pImageInfo = &directColorInfo},
      vk::WriteDescriptorSet{.dstSet = *compositionDescriptorSets[imageIndex],
                             .dstBinding = 1,
                             .descriptorCount = 1,
                             .descriptorType =
                                 vk::DescriptorType::eSampledImage,
                             .pImageInfo = &reflectionInfo},
      vk::WriteDescriptorSet{.dstSet = *compositionDescriptorSets[imageIndex],
                             .dstBinding = 2,
                             .descriptorCount = 1,
                             .descriptorType =
                                 vk::DescriptorType::eSampledImage,
                             .pImageInfo = &normalInfo},
      vk::WriteDescriptorSet{.dstSet = *compositionDescriptorSets[imageIndex],
                             .dstBinding = 3,
                             .descriptorCount = 1,
                             .descriptorType =
                                 vk::DescriptorType::eSampledImage,
                             .pImageInfo = &depthInfo},
      vk::WriteDescriptorSet{.dstSet = *compositionDescriptorSets[imageIndex],
                             .dstBinding = 4,
                             .descriptorCount = 1,
                             .descriptorType =
                                 vk::DescriptorType::eStorageImage,
                             .pImageInfo = &outputImageInfo},
      vk::WriteDescriptorSet{.dstSet = *compositionDescriptorSets[imageIndex],
                             .dstBinding = 5,
                             .descriptorCount = 1,
                             .descriptorType =
                                 vk::DescriptorType::eSampledImage,
                             .pImageInfo = &roughnessInfo}};

  device.updateDescriptorSets(descriptorWrites, nullptr);
}

void VulkanApp::updateUniformBuffer(uint32_t currentImage) {
  static glm::mat4 previousViewProj = glm::mat4(1.f);

  // Logic next frame
  logicEngine->nextFrame(this);

  // Camera and projection matrices (shared by all objects)
  glm::mat4 view = camera->GetViewMatrix();
  glm::mat4 proj =
      glm::perspective(glm::radians(camera->Zoom),
                       static_cast<float>(swapChainExtent.width) /
                           static_cast<float>(swapChainExtent.height),
                       0.1f, 1500.0f);

  proj[1][1] *= -1; // Flip Y for Vulkan

  float time = glfwGetTime();

  CameraUBO ubo{};
  ubo.view = view;
  ubo.prevViewProj = previousViewProj;
  ubo.proj = proj;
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
  ubo.enableReflections = logicEngine->enableReflections ? 1 : 0;
  ubo.enableRtao = logicEngine->enableRtao ? 1 : 0;
  static uint32_t frameCounter = 0;
  ubo.frameCounter = frameCounter++;
  ubo.invViewProj = glm::inverse(proj * view);

  ffxMgr->updateConstantsBuffer(ubo.view, ubo.proj, previousViewProj);

  previousViewProj = ubo.proj * ubo.view;

  std::vector<Light> lights;

  float sunHorizonFade = std::clamp((sunDir.y + 0.05f) / 0.05f, 0.0f, 1.0f);
  if (sunHorizonFade > 0.0f) {
    lights.push_back(Light{
        glm::vec4(sunDir, 0.0f),
        glm::vec4(glm::vec3(ubo.sunColor) * sunHorizonFade, 0.00465f),
        1u,
        0.0f,
        glm::vec2(0.0f)
    });
  }

  // Lune (direction opposée au soleil, cohérente avec sky_prefilter.slang)
  glm::vec3 moonDir = -sunDir;
  float nightFactor = std::clamp(-sunDir.y * 4.0f, 0.0f, 1.0f);
  if (moonDir.y > 0.0f && nightFactor > 0.0f) {
    float moonHorizonFade = std::clamp(moonDir.y * 5.0f, 0.0f, 1.0f);
    glm::vec3 moonColor = glm::vec3(0.40f, 0.50f, 0.75f) * (nightFactor * moonHorizonFade);
    lights.push_back(Light{
        glm::vec4(moonDir, 0.0f),
        glm::vec4(moonColor, 0.0045f),
        1u,
        0.0f,
        glm::vec2(0.0f)
    });
  }

  // Récupération automatique des lumières depuis les sphères émissives des modèles glTF
  for (const auto &model : models) {
    model->collectEmissiveLights(lights);
  }

  const uint32_t lightCount = static_cast<uint32_t>(std::min<size_t>(lights.size(), MAX_LIGHTS));
  ubo.lightCount = lightCount;

  memcpy(cameraUniformBuffersMapped[currentImage], &ubo, sizeof(ubo));
  memcpy(lightBuffersMapped[currentImage], lights.data(), sizeof(Light) * lightCount);
}

void VulkanApp::drawFrame() {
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

    if (result == vk::Result::eErrorOutOfDateKHR ||
        result == vk::Result::eSuboptimalKHR) {
      recreateSwapChain();
      return;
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
