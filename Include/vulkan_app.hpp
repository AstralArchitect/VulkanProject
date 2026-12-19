#pragma once

#include "vulkan_utils.hpp"
#if defined(__INTELLISENSE__) || !defined(USE_CPP20_MODULES)
#define VULKAN_HPP_NO_STRUCT_CONSTRUCTORS
#include <vulkan/vulkan_raii.hpp>
#else
#define VULKAN_HPP_NO_STRUCT_CONSTRUCTORS
import vulkan_hpp;
#endif

#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

#include <vector>

#ifndef STB_IMAGE
#include "stb_image.h"
#endif

#ifndef TINYGLTF
#include <tiny_gltf.h>
#endif

#include "model.hpp"
#include "skin.hh"

#include "text_manager.hpp"

#include "camera.hpp"

#include "graphics_settings.hh"
#include "render_targets.hh"
#include "reconstruction_backend.hh"
#ifdef ENABLE_DLSS
#include "dlss_rr_backend.hpp"
#endif
#ifdef ENABLE_FSR
#include "fsr_backend.hh"
#endif

#include "physics_world.hpp"

// --- Constantes et variables globales ---
static constexpr uint32_t WIDTH = 800;
static constexpr uint32_t HEIGHT = 600;
extern const int MAX_FRAMES_IN_FLIGHT;
static constexpr int MAX_LIGHTS = 32;

const std::string MODEL_PATH = "res/models/horloge.glb";
const std::string TEXTURE_PATH = "res/textures/viking_room.png";

#include "physicsEntity.h"

class LogicEngine;

extern std::vector<std::unique_ptr<GltfModel>> models;
extern std::vector<PhysicsEntity> physicsEntities;

class VulkanApp {
public:
  bool framebufferResized = false;

  void init(LogicEngine *);
  void run();

  float deltaTime = 0.0f;
  float lastFrame = 0.0f;

  std::unique_ptr<PhysicsWorld> physicsWorld;

  void setCamera(Camera *cam) { camera = cam; }

  vk::raii::Device *getDevicePtr() { return &device; }
  vk::raii::PhysicalDevice *getPhysDevicePtr() { return &physicalDevice; }
  vk::raii::CommandPool *getCommandPoolPtr() { return &commandPool; }
  vk::raii::Queue *getGraphicsQueuePtr() { return &graphicsQueue; }
  TextureManager *getTextMgrPtr() { return &textureManager; }
  SkinMgr *getSkinMgrPtr() { return skinMgr.get(); }

  bool uiMode = false;
  bool physicsPaused = false;
  float physicsSpeed = 1.0f;
  int currentThemeIndex = 0;
  float fpsHistory[1000] = {0.0f};
  int fpsHistoryOffset = 0;

private:
  LogicEngine *logicEngine = nullptr;

  vk::raii::DescriptorPool imguiDescriptorPool = nullptr;
  void initImGui();
  void cleanupImGui();
  void renderUI();

  struct CameraUBO {
    alignas(16) glm::mat4 view;
    alignas(16) glm::mat4 proj;
    alignas(16) glm::mat4 prevViewProj;
    alignas(16) glm::vec4 camPos; // vec4
    alignas(16) float time;
    alignas(16) glm::vec4 sunDir;
    glm::vec4 sunColor;
    uint32_t lightCount;
    uint32_t frameCounter;
    alignas(16) glm::mat4 invViewProj;
    alignas(16) glm::mat4 projNoJitter;     // Projection Vulkan SANS jitter (pour Motion Vectors)
    alignas(16) glm::mat4 invViewProjNoJitter; // Optionnel si tu veux reconstruire P non-jitteré
    alignas(8)  glm::vec2 jitterOffset;     // Jitter sub-pixel courant, en pixels
    uint32_t fullResReflections;            // 1 en mode DLSS-RR, 0 en mode FFX (blocs 2x2)
    uint32_t _padDlss;
  };
  using Light = ::Light;

  enum class ReconstructionMode : int {
      Modular = 0, // FFX Reflections + NRD REBLUR GI + NRD SIGMA Shadows
      DlssRR  = 1, // NVIDIA DLSS 3.5+ Ray Reconstruction
      Fsr3    = 2, // AMD FSR 3.1.4 + composition modulaire
      Fsr4    = 3  // AMD FSR 4 (provider Windows signe AMD)
  };

  bool dlssSupported = false;
  ReconstructionMode activeReconstructionMode = ReconstructionMode::Modular;
  ReconstructionMode pendingReconstructionMode = ReconstructionMode::Modular;
  #ifdef ENABLE_DLSS
  DlssQualityMode pendingDlssQuality = DlssQualityMode::Quality;
  DlssModelPreset pendingDlssPreset = DlssModelPreset::DLSS_4_5;
  #endif
  #ifdef ENABLE_FSR
  FsrQualityMode pendingFsrQuality = FsrQualityMode::Quality;
  #endif
  bool reconstructionRebuildPending = false;
  std::string reconstructionLastError;
  GraphicsSettings graphicsSettings{};

  bool isFullscreen = false;
  int windowedWidth = static_cast<int>(WIDTH);
  int windowedHeight = static_cast<int>(HEIGHT);
  int windowedPosX = 100;
  int windowedPosY = 100;

  void setFullscreen(bool enabled);
  vk::Extent2D computeModularRenderExtent(vk::Extent2D displayExtent) const;

  bool useDlssBackend() const {
#ifdef ENABLE_DLSS
      return activeReconstructionMode == ReconstructionMode::DlssRR &&
             dlssSupported &&
             dynamic_cast<const DlssRRBackend*>(reconstructionBackend.get()) != nullptr;
#else
      return false;
#endif
  }

  bool useFsrBackend() const {
#ifdef ENABLE_FSR
      const auto* fsr = dynamic_cast<const FsrBackend*>(reconstructionBackend.get());
      return fsr != nullptr && fsr->isAvailable();
#else
      return false;
#endif
  }

  bool useTemporalUpscaling() const {
      return useDlssBackend() || useFsrBackend();
  }

  std::vector<const char *> requiredDeviceExtension = {
      vk::KHRSwapchainExtensionName,
      "VK_EXT_extended_dynamic_state",
      "VK_EXT_vertex_input_dynamic_state",
      "VK_KHR_acceleration_structure",
      "VK_KHR_ray_query",
      "VK_KHR_deferred_host_operations",
      vk::KHRGetMemoryRequirements2ExtensionName,
      vk::KHRDedicatedAllocationExtensionName};

  GLFWwindow *window = nullptr;

  vk::raii::Context context;
  vk::raii::Instance instance = nullptr;
  vk::raii::DebugUtilsMessengerEXT debugMessenger = nullptr;

  vk::raii::PhysicalDevice physicalDevice = nullptr;
  vk::raii::Device device = nullptr;

  vk::raii::Queue graphicsQueue = nullptr;
  uint32_t queueIndex = ~0U;

  vk::raii::SurfaceKHR surface = nullptr;

  vk::Extent2D swapChainExtent;
  vk::SurfaceFormatKHR swapChainSurfaceFormat;
  vk::raii::SwapchainKHR swapChain = nullptr;
  std::vector<vk::Image> swapChainImages;

  std::vector<vk::raii::ImageView> swapChainImageViews;

  vk::raii::DescriptorSetLayout descriptorSetLayout = nullptr;
  vk::raii::PipelineLayout pipelineLayout = nullptr;
  vk::raii::Pipeline graphicsPipeline = nullptr;
  vk::raii::Pipeline backgroundPipeline = nullptr;

  vk::raii::CommandPool commandPool = nullptr;
  std::vector<vk::raii::CommandBuffer> commandBuffers;

  TextureManager textureManager;
  std::unique_ptr<SkinMgr> skinMgr;

  RenderTargets renderTargets;
  std::unique_ptr<IReconstructionBackend> reconstructionBackend;
  FrameContext currentFrameContext{};

  vk::raii::DescriptorPool reflectionDescriptorPool = nullptr;
  vk::raii::DescriptorSetLayout reflectionDescriptorSetLayout = nullptr;
  vk::raii::PipelineLayout reflectionPipelineLayout = nullptr;
  vk::raii::Pipeline reflectionPipeline = nullptr;
  vk::raii::DescriptorSet reflectionDescriptorSet = nullptr;

  vk::raii::DescriptorPool giDescriptorPool = nullptr;
  vk::raii::DescriptorSetLayout giDescriptorSetLayout = nullptr;
  vk::raii::PipelineLayout giPipelineLayout = nullptr;
  vk::raii::Pipeline giPipeline = nullptr;
  vk::raii::DescriptorSet giDescriptorSet = nullptr;

  vk::raii::Sampler transmissiveBgSampler = nullptr;
  vk::raii::DescriptorPool transmissiveDescriptorPool = nullptr;
  vk::raii::DescriptorSetLayout transmissiveDescriptorSetLayout = nullptr;
  vk::raii::PipelineLayout transmissivePipelineLayout = nullptr;
  vk::raii::Pipeline transmissivePipeline = nullptr;
  vk::raii::DescriptorSet transmissiveDescriptorSet = nullptr;

  vk::raii::Sampler tonemapSampler = nullptr;
  vk::raii::DescriptorPool tonemapDescriptorPool = nullptr;
  vk::raii::DescriptorSetLayout tonemapDescriptorSetLayout = nullptr;
  vk::raii::PipelineLayout tonemapPipelineLayout = nullptr;
  vk::raii::Pipeline tonemapPipeline = nullptr;
  std::vector<vk::raii::DescriptorSet> tonemapDescriptorSets;

  vk::raii::Sampler blurMipsSampler = nullptr;
  vk::raii::DescriptorPool blurMipsDescriptorPool = nullptr;
  vk::raii::DescriptorSetLayout blurMipsDescriptorSetLayout = nullptr;
  vk::raii::PipelineLayout blurMipsPipelineLayout = nullptr;
  vk::raii::Pipeline blurMipsPipeline = nullptr;
  std::vector<vk::raii::DescriptorSet> blurMipsDescriptorSets;

  VulkanUtils::BackgroundTexture backgroundTexture;

  Camera *camera;

  std::vector<vk::raii::Buffer> cameraUniformBuffers;
  std::vector<vk::raii::DeviceMemory> cameraUniformBuffersMemory;
  std::vector<void *> cameraUniformBuffersMapped;

  vk::raii::DescriptorPool descriptorPool = nullptr;
  std::vector<vk::raii::DescriptorSet> cameraDescriptorSets;

  vk::SampleCountFlagBits msaaSamples = vk::SampleCountFlagBits::e1;

  std::vector<vk::raii::Semaphore> presentCompleteSemaphores;
  std::vector<vk::raii::Semaphore> renderFinishedSemaphores;
  std::vector<vk::raii::Fence> inFlightFences;

  std::vector<vk::raii::Buffer> tlasBuffers;
  std::vector<vk::raii::DeviceMemory> tlasBuffersMemory;
  std::vector<vk::raii::Buffer> tlasScratchBuffers;
  std::vector<vk::raii::DeviceMemory> tlasScratchBuffersMemory;
  std::vector<vk::raii::AccelerationStructureKHR> tlasHandles;
  std::vector<vk::raii::Buffer> instancesBuffers;
  std::vector<vk::raii::DeviceMemory> instancesBuffersMemory;
  std::vector<void *> instancesBuffersMapped;
  uint32_t blasInstancesCount = 0;

  std::vector<vk::raii::Buffer> instanceDataBuffers;
  std::vector<vk::raii::DeviceMemory> instanceDataBuffersMemory;
  std::vector<void *> instanceDataBuffersMapped;

  std::vector<vk::raii::Buffer> lightBuffers;
  std::vector<vk::raii::DeviceMemory> lightBuffersMemory;
  std::vector<void *> lightBuffersMapped;

  uint32_t frameIndex = 0;

  // Méthodes d'initialisation
  void initWindow();
  void initVulkan();
  void mainLoop();
  void cleanup();

  void processInput(GLFWwindow *window);
  void mouse(double xposIn, double yposIn);
  void scroll(double yoffset);

  static void mouseCallback(GLFWwindow *window, double xpos, double ypos) {
    auto app = static_cast<VulkanApp *>(glfwGetWindowUserPointer(window));
    if (app) {
      app->mouse(xpos, ypos);
    }
  }

  static void scrollCallback(GLFWwindow *window, double xoffset,
                             double yoffset) {
    auto app = static_cast<VulkanApp *>(glfwGetWindowUserPointer(window));
    if (app) {
      app->scroll(yoffset);
    }
  }

  // Méthodes Vulkan
  void createInstance();
  void setupDebugMessenger();
  void populateDebugMessengerCreateInfo(
      vk::DebugUtilsMessengerCreateInfoEXT &createInfo);

  void createSurface();
  void pickPhysicalDevice();
  void createLogicalDevice();

  void createSwapChain();
  void createImageViews();
  void createDescriptorSetLayout();
  void createGraphicsPipeline();
  void createBackgroundPipeline();

  void createCommandPool();
  void createCommandBuffers();

  void transition_image_layout(uint32_t imageIndex, vk::ImageLayout old_layout,
                               vk::ImageLayout new_layout,
                               vk::AccessFlags2 src_access_mask,
                               vk::AccessFlags2 dst_access_mask,
                               vk::PipelineStageFlags2 src_stage_mask,
                               vk::PipelineStageFlags2 dst_stage_mask,
                               vk::ImageAspectFlags image_aspect_flags,
                               uint32_t mipLevels = 1);
  void transition_image_layout(
      const vk::raii::Image *image, vk::ImageLayout old_layout,
      vk::ImageLayout new_layout, vk::AccessFlags2 src_access_mask,
      vk::AccessFlags2 dst_access_mask, vk::PipelineStageFlags2 src_stage_mask,
      vk::PipelineStageFlags2 dst_stage_mask,
      vk::ImageAspectFlags image_aspect_flags, uint32_t mipLevels = 1);

  void createSyncObjects();
  void createUniformBuffers();
  void createLightBuffers();

  void createBackgroundTexture();

  void createDescriptorPool();
  void createDescriptorSets();

  void createRenderTargets(vk::Extent2D renderExtent, vk::Extent2D displayExtent);
  void createReflectionResources();
  void createGIResources();
  void createTransmissiveResources();
  void createTonemapResources();
  void createBlurMipsResources();
  void generateBackgroundHDRMipmaps(vk::raii::CommandBuffer &commandBuffer);
  void initReconstructionBackend();
  void rebuildReconstructionPipeline();

  void loadModels();

  void createTlas();
  void updateTlasInstances(uint32_t currentFrame);

  void drawFrame();
  void updateUniformBuffer(uint32_t currentImage);
  void recordCommandBuffer(uint32_t imageIndex);

  void recreateSwapChain();
  void cleanupSwapChain();

  // Méthodes utilitaires
  vk::SurfaceFormatKHR chooseSwapSurfaceFormat(
      std::vector<vk::SurfaceFormatKHR> const &availableFormats);
  vk::PresentModeKHR chooseSwapPresentMode(
      std::vector<vk::PresentModeKHR> const &availablePresentModes);
  vk::Extent2D chooseSwapExtent(vk::SurfaceCapabilitiesKHR const &capabilities);
  uint32_t chooseSwapMinImageCount(
      vk::SurfaceCapabilitiesKHR const &surfaceCapabilities);

  vk::Format findSupportedFormat(const std::vector<vk::Format> &candidates,
                                 vk::ImageTiling tiling,
                                 vk::FormatFeatureFlags features);
  vk::Format findDepthFormat();

  vk::SampleCountFlagBits getMaxUsableSampleCount();

  void generateMipmaps(vk::raii::CommandBuffer &commandBuffer,
                       vk::raii::Image &image, vk::Format imageFormat,
                       int32_t texWidth, int32_t texHeight, uint32_t mipLevels);

  [[nodiscard]] vk::raii::ShaderModule
  createShaderModule(const std::vector<char> &code) const;

  static VKAPI_ATTR VkBool32 VKAPI_CALL
  debugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT messageSeverity,
                VkDebugUtilsMessageTypeFlagsEXT messageType,
                const VkDebugUtilsMessengerCallbackDataEXT *pCallbackData,
                void *pUserData);
};