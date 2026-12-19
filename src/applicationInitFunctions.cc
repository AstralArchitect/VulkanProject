#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <glm/gtc/quaternion.hpp>

#include "imgui_internal.h"
#include "vulkan_app.hpp"
#include "modular_denoiser_backend.hh"

#include "vulkan_utils.hpp"

#include "physics_world.hpp"

const std::vector<char const *> validationLayers = {"VK_LAYER_KHRONOS_validation"};

#ifdef NDEBUG
constexpr bool enableValidationLayers = false;
#else
constexpr bool enableValidationLayers = true;
#endif

#include "logic_engine.hh"

#include "sun_calc.hh"

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_vulkan.h"

#include "ngx_vk_extensions.hpp"

#include "graphics_settings.hh"

#ifdef _WIN32
#include <windows.h>

void sleep_ms(DWORD milliseconds)
{
    Sleep(milliseconds);
}

#else

#include <time.h>

void sleep_ms(unsigned long milliseconds)
{
    struct timespec ts;

    ts.tv_sec = milliseconds / 1000;
    ts.tv_nsec = (milliseconds % 1000) * 1000000;

    nanosleep(&ts, NULL);
}

#endif

bool isDeviceSuitable(vk::raii::PhysicalDevice const &physicalDevice, std::vector<const char *> const &requiredDeviceExtension);
std::vector<char> readFile(const std::string &filename);

static void framebufferResizeCallback(GLFWwindow *window, int width, int height)
{
    auto app = reinterpret_cast<VulkanApp *>(glfwGetWindowUserPointer(window));
    app->framebufferResized = true;
}

void VulkanApp::init(LogicEngine* logic)
{
    logicEngine = logic;
    initWindow();
    PhysicsWorld::global_init();
    physicsWorld = PhysicsWorld::create();
    initVulkan();
}

void VulkanApp::run()
{
    mainLoop();
    cleanup();
}

void VulkanApp::setFullscreen(bool enabled)
{
    if (enabled == isFullscreen || !window) {
        return;
    }

    if (enabled) {
        glfwGetWindowSize(window, &windowedWidth, &windowedHeight);
        glfwGetWindowPos(window, &windowedPosX, &windowedPosY);

        GLFWmonitor *monitor = glfwGetPrimaryMonitor();
        const GLFWvidmode *mode = monitor ? glfwGetVideoMode(monitor) : nullptr;
        if (monitor && mode) {
            glfwSetWindowMonitor(window, monitor, 0, 0, mode->width, mode->height, mode->refreshRate);
            isFullscreen = true;
            graphicsSettings.fullscreen = true;
        }
    } else {
        glfwSetWindowMonitor(
            window,
            nullptr,
            windowedPosX,
            windowedPosY,
            std::max(windowedWidth, 320),
            std::max(windowedHeight, 240),
            0);
        isFullscreen = false;
        graphicsSettings.fullscreen = false;
    }
}

vk::Extent2D VulkanApp::computeModularRenderExtent(vk::Extent2D displayExtent) const
{
    const uint32_t targetH = graphicsSettings.targetRenderHeight;
    if (targetH == 0 || targetH >= displayExtent.height || displayExtent.height == 0) {
        return displayExtent;
    }

    const double scale = static_cast<double>(targetH) / static_cast<double>(displayExtent.height);
    uint32_t w = static_cast<uint32_t>(std::lround(static_cast<double>(displayExtent.width) * scale));
    uint32_t h = targetH;

    // Dimensions paires (min 2) pour les blocs 2x2 de reflections.slang et les mipmaps
    w = std::max(2u, w & ~1u);
    h = std::max(2u, h & ~1u);

    w = std::min(w, displayExtent.width);
    h = std::min(h, displayExtent.height);

    return vk::Extent2D{.width = w, .height = h};
}

// process all input: query GLFW whether relevant keys are pressed/released this frame and react accordingly
// ---------------------------------------------------------------------------------------------------------
void VulkanApp::processInput(GLFWwindow *window)
{
    if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS)
        glfwSetWindowShouldClose(window, true);

    if (logicEngine) {
        logicEngine->updatePlayerMovement(window, physicsWorld.get(), deltaTime);
    }

    static bool f11PressedLastFrame = false;
    bool f11Pressed = glfwGetKey(window, GLFW_KEY_F11) == GLFW_PRESS;
    if (f11Pressed && !f11PressedLastFrame) {
        setFullscreen(!isFullscreen);
    }
    f11PressedLastFrame = f11Pressed;

    static bool tabPressedLastFrame = false;
    bool tabPressed = glfwGetKey(window, GLFW_KEY_TAB) == GLFW_PRESS;

    if (tabPressed && !tabPressedLastFrame) {
        uiMode = !uiMode;
        if (uiMode) {
            glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
        } else {
            glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
        }
    }
    tabPressedLastFrame = tabPressed;
}

// Mouse callback (Logique FPV / First Person View)
void VulkanApp::mouse(double xposIn, double yposIn) {
    if (uiMode) return;

    static double lastX = WIDTH / 2.0;
    static double lastY = HEIGHT / 2.0;
    static bool firstMouse = true;

    if (firstMouse)
    {
        lastX = xposIn;
        lastY = yposIn;
        firstMouse = false;
    }

    float xoffset = xposIn - lastX;
    float yoffset = lastY - yposIn; // inversé car les coordonnées Y vont du bas vers le haut
    lastX = xposIn;
    lastY = yposIn;

    camera->ProcessMouseMovement(xoffset, yoffset);
}

void VulkanApp::scroll(double yoffset) {
    camera->ProcessMouseScroll(static_cast<float>(yoffset));
}

void VulkanApp::initWindow()
{
    if (!glfwInit())
    {
        throw std::runtime_error("Échec de l'initialisation de GLFW");
    }

    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);

    window = glfwCreateWindow(WIDTH, HEIGHT, "RT App", nullptr, nullptr);
    glfwSetWindowUserPointer(window, this);
    glfwSetFramebufferSizeCallback(window, framebufferResizeCallback);
    glfwSetScrollCallback(window, scrollCallback);
    glfwSetCursorPosCallback(window, mouseCallback);
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);

    if (!window)
    {
        throw std::runtime_error("Échec de la création de la fenêtre GLFW");
    }
}

void VulkanApp::initVulkan()
{
    createInstance();
    setupDebugMessenger();
    createSurface();
    pickPhysicalDevice();
    createLogicalDevice();

    createSwapChain();
    createImageViews();

    createCommandPool();
    createCommandBuffers();

    textureManager.init(device, physicalDevice, commandPool, graphicsQueue);
    skinMgr = std::make_unique<SkinMgr>(device, physicalDevice);

    createDescriptorSetLayout();
    createGraphicsPipeline();
    createBackgroundPipeline();

    loadModels();
    createTlas();

    createLightBuffers();
    createUniformBuffers();
    rebuildReconstructionPipeline();
    createBackgroundTexture();

    createDescriptorPool();
    createDescriptorSets();
    createSyncObjects();

    initImGui();
}

void VulkanApp::createInstance()
{
    vk::ApplicationInfo appInfo{};

    appInfo.pApplicationName = "RT App";
    appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.pEngineName = "No Engine";
    appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.apiVersion = vk::ApiVersion14;

    // Get the required instance extensions from GLFW.
    uint32_t glfwExtensionCount = 0;
    auto glfwExtensions = glfwGetRequiredInstanceExtensions(&glfwExtensionCount);
    std::vector<const char *> extensions(glfwExtensions, glfwExtensions + glfwExtensionCount);

    if (enableValidationLayers)
    {
        extensions.push_back(vk::EXTDebugUtilsExtensionName);
    }

    // Check if the required extensions are supported.
    auto extensionProperties = context.enumerateInstanceExtensionProperties();
    for (auto const &extension : extensions)
    {
        if (std::ranges::none_of(extensionProperties, [extension](auto const &extensionProperty)
                                 { return strcmp(extensionProperty.extensionName, extension) == 0; }))
        {
            throw std::runtime_error("Required extension not supported: " + std::string(extension));
        }
    }

    std::vector<std::string> ngxInstExtStorage;
    NgxVkHelpers::appendRequiredInstanceExtensions(ngxInstExtStorage, extensions);

    vk::InstanceCreateInfo createInfo{};
    createInfo.pApplicationInfo = &appInfo;
    createInfo.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    createInfo.ppEnabledExtensionNames = extensions.data();

    vk::DebugUtilsMessengerCreateInfoEXT debugCreateInfo{};
    if (enableValidationLayers)
    {
        auto layerProperties = context.enumerateInstanceLayerProperties();
        for (const char *layerName : validationLayers)
        {
            if (std::ranges::none_of(layerProperties, [layerName](auto const &layerProperty)
                                     { return strcmp(layerProperty.layerName, layerName) == 0; }))
            {
                throw std::runtime_error("Validation layer requested, but not available: " + std::string(layerName));
            }
        }
        createInfo.enabledLayerCount = static_cast<uint32_t>(validationLayers.size());
        createInfo.ppEnabledLayerNames = validationLayers.data();

        populateDebugMessengerCreateInfo(debugCreateInfo);
        createInfo.pNext = (VkDebugUtilsMessengerCreateInfoEXT *)&debugCreateInfo;
    }

    instance = vk::raii::Instance(context, createInfo);
}

void VulkanApp::populateDebugMessengerCreateInfo(vk::DebugUtilsMessengerCreateInfoEXT &createInfo)
{
    createInfo.messageSeverity = vk::DebugUtilsMessageSeverityFlagBitsEXT::eVerbose |
                                 vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning |
                                 vk::DebugUtilsMessageSeverityFlagBitsEXT::eError;
    createInfo.messageType = vk::DebugUtilsMessageTypeFlagBitsEXT::eGeneral |
                             vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation |
                             vk::DebugUtilsMessageTypeFlagBitsEXT::ePerformance;
    createInfo.pfnUserCallback = reinterpret_cast<vk::PFN_DebugUtilsMessengerCallbackEXT>(debugCallback);
}

void VulkanApp::setupDebugMessenger()
{
    if (!enableValidationLayers)
        return;

    vk::DebugUtilsMessengerCreateInfoEXT createInfo{};
    populateDebugMessengerCreateInfo(createInfo);

    debugMessenger = vk::raii::DebugUtilsMessengerEXT(instance, createInfo);
}

VKAPI_ATTR VkBool32 VKAPI_CALL VulkanApp::debugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT messageSeverity, VkDebugUtilsMessageTypeFlagsEXT messageType,
    const VkDebugUtilsMessengerCallbackDataEXT *pCallbackData, void *pUserData)
{
    std::cerr << "validation layer: " << pCallbackData->pMessage << std::endl;

    return VK_FALSE;
}

void VulkanApp::pickPhysicalDevice()
{
    std::vector<vk::raii::PhysicalDevice> physicalDevices = instance.enumeratePhysicalDevices();

    bool deviceFound = false;

    for (auto &device : physicalDevices)
    {
        if (isDeviceSuitable(device, requiredDeviceExtension))
        {
            physicalDevice = std::move(device);
            msaaSamples = vk::SampleCountFlagBits::e1;
            deviceFound = true;
            break;
        }
    }

    if (!deviceFound)
    {
        throw std::runtime_error("failed to find a suitable GPU!");
    }
}

void VulkanApp::createLogicalDevice()
{
    std::vector<vk::QueueFamilyProperties> queueFamilyProperties = physicalDevice.getQueueFamilyProperties();

    for (uint32_t qfpIndex = 0; qfpIndex < queueFamilyProperties.size(); qfpIndex++)
    {
        if ((queueFamilyProperties[qfpIndex].queueFlags & vk::QueueFlagBits::eGraphics) &&
            physicalDevice.getSurfaceSupportKHR(qfpIndex, *surface))
        {
            // found a queue family that supports both graphics and present
            queueIndex = qfpIndex;
            break;
        }
    }
    if (queueIndex == ~0U)
    {
        throw std::runtime_error("Could not find a queue for graphics and present -> terminating");
    }

    auto graphicsQueueFamilyProperty = std::ranges::find_if(queueFamilyProperties, [](auto const &qfp)
                                                            { return (qfp.queueFlags & vk::QueueFlagBits::eGraphics) != static_cast<vk::QueueFlags>(0); });
    auto graphicsIndex =
        static_cast<uint32_t>(std::distance(queueFamilyProperties.begin(), graphicsQueueFamilyProperty));

    float queuePriority = 0.5f;
    vk::DeviceQueueCreateInfo deviceQueueCreateInfo{};
    deviceQueueCreateInfo.queueFamilyIndex = graphicsIndex;
    deviceQueueCreateInfo.queueCount = 1;
    deviceQueueCreateInfo.pQueuePriorities = &queuePriority;

    // Create a chain of feature structures
    vk::StructureChain<
        vk::PhysicalDeviceFeatures2,
        vk::PhysicalDeviceVulkan11Features,
        vk::PhysicalDeviceVulkan12Features,
        vk::PhysicalDeviceVulkan13Features,
        vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT,
        vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT,
        vk::PhysicalDeviceAccelerationStructureFeaturesKHR,
        vk::PhysicalDeviceRayQueryFeaturesKHR>
        featureChain = {
            {.features = {
                 .independentBlend = true,
                 .samplerAnisotropy = true,
                 .shaderSampledImageArrayDynamicIndexing = true,
                 .shaderInt16 = true}},
            {.shaderDrawParameters = true},
            {.shaderFloat16 = true, .descriptorBindingPartiallyBound = true, .runtimeDescriptorArray = false, .bufferDeviceAddress = true},
            {.synchronization2 = true, .dynamicRendering = true},
            {.extendedDynamicState = true},
            {.vertexInputDynamicState = true},
            {.accelerationStructure = true},
            {.rayQuery = true}};

    auto availProps = physicalDevice.enumerateDeviceExtensionProperties();
    std::vector<VkExtensionProperties> availVkProps;
    availVkProps.reserve(availProps.size());
    for (const auto &p : availProps)
    {
        availVkProps.push_back(static_cast<VkExtensionProperties>(p));
    }

    std::vector<const char *> enabledExts = requiredDeviceExtension;
    std::vector<std::string> ngxDevExtStorage;
    dlssSupported = NgxVkHelpers::appendSupportedDeviceExtensions(
        *instance, *physicalDevice, availVkProps, ngxDevExtStorage, enabledExts);

    vk::DeviceCreateInfo deviceCreateInfo{
        .pNext = &featureChain.get<vk::PhysicalDeviceFeatures2>(),
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &deviceQueueCreateInfo,
        .enabledExtensionCount = static_cast<uint32_t>(enabledExts.size()),
        .ppEnabledExtensionNames = enabledExts.data()};

    device = vk::raii::Device(physicalDevice, deviceCreateInfo);
    graphicsQueue = vk::raii::Queue(device, graphicsIndex, 0);
}

void VulkanApp::createSurface()
{
    VkSurfaceKHR _surface;
    if (glfwCreateWindowSurface(*instance, window, nullptr, &_surface) != 0)
    {
        throw std::runtime_error("failed to create window surface!");
    }
    surface = vk::raii::SurfaceKHR(instance, _surface);
}

void VulkanApp::createSwapChain()
{
    vk::SurfaceCapabilitiesKHR surfaceCapabilities = physicalDevice.getSurfaceCapabilitiesKHR(*surface);
    swapChainExtent = chooseSwapExtent(surfaceCapabilities);
    uint32_t minImageCount = chooseSwapMinImageCount(surfaceCapabilities);

    std::vector<vk::SurfaceFormatKHR> availableFormats = physicalDevice.getSurfaceFormatsKHR(*surface);
    swapChainSurfaceFormat = chooseSwapSurfaceFormat(availableFormats);

    std::vector<vk::PresentModeKHR> availablePresentModes = physicalDevice.getSurfacePresentModesKHR(*surface);

    vk::SwapchainCreateInfoKHR swapChainCreateInfo{
        .surface = *surface,
        .minImageCount = minImageCount,
        .imageFormat = swapChainSurfaceFormat.format,
        .imageColorSpace = swapChainSurfaceFormat.colorSpace,
        .imageExtent = swapChainExtent,
        .imageArrayLayers = 1,
        .imageUsage = vk::ImageUsageFlagBits::eColorAttachment | vk::ImageUsageFlagBits::eStorage,
        .imageSharingMode = vk::SharingMode::eExclusive,
        .preTransform = surfaceCapabilities.currentTransform,
        .compositeAlpha = vk::CompositeAlphaFlagBitsKHR::eOpaque,
        .presentMode = chooseSwapPresentMode(availablePresentModes),
        .clipped = true};

    swapChain = vk::raii::SwapchainKHR(device, swapChainCreateInfo);
    swapChainImages = swapChain.getImages();
}

void VulkanApp::createImageViews()
{
    assert(swapChainImageViews.empty());
    vk::ImageViewCreateInfo imageViewCreateInfo{.viewType = vk::ImageViewType::e2D,
                                                .format = swapChainSurfaceFormat.format,
                                                .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}};

    imageViewCreateInfo.components = {vk::ComponentSwizzle::eIdentity, vk::ComponentSwizzle::eIdentity,
                                      vk::ComponentSwizzle::eIdentity, vk::ComponentSwizzle::eIdentity};

    imageViewCreateInfo.subresourceRange = {
        .aspectMask = vk::ImageAspectFlagBits::eColor, .levelCount = 1, .layerCount = 1};

    for (auto &image : swapChainImages)
    {
        imageViewCreateInfo.image = image;
        swapChainImageViews.emplace_back(device, imageViewCreateInfo);
    }
}

void VulkanApp::createDescriptorSetLayout()
{
    std::array global_bindings = {
        vk::DescriptorSetLayoutBinding(0, vk::DescriptorType::eUniformBuffer, 1, vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eCompute, nullptr),
        vk::DescriptorSetLayoutBinding(1, vk::DescriptorType::eAccelerationStructureKHR, 1, vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eCompute, nullptr),
        vk::DescriptorSetLayoutBinding(2, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eCompute, nullptr),
        vk::DescriptorSetLayoutBinding(3, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eCompute, nullptr),
        vk::DescriptorSetLayoutBinding(4, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eFragment | vk::ShaderStageFlagBits::eCompute, nullptr),
    };

    std::array<vk::DescriptorSetLayoutBinding, global_bindings.size()> bindings = global_bindings;

    vk::DescriptorSetLayoutCreateInfo layoutInfo{.bindingCount = static_cast<uint32_t>(bindings.size()), .pBindings = bindings.data()};
    descriptorSetLayout = vk::raii::DescriptorSetLayout(device, layoutInfo);
}

void VulkanApp::createGraphicsPipeline()
{
    vk::raii::ShaderModule shaderModule = VulkanUtils::createShaderModule(VulkanUtils::readFile("builddir/shader.spv"), device);

    vk::PipelineShaderStageCreateInfo vertShaderStageInfo{
        .stage = vk::ShaderStageFlagBits::eVertex, .module = shaderModule, .pName = "vertMain"};

    vk::PipelineShaderStageCreateInfo fragShaderStageInfo{
        .stage = vk::ShaderStageFlagBits::eFragment, .module = shaderModule, .pName = "fragMain"};

    vk::PipelineShaderStageCreateInfo shaderStages[] = {vertShaderStageInfo, fragShaderStageInfo};

    std::vector<vk::DynamicState> dynamicStates = {vk::DynamicState::eViewport, vk::DynamicState::eScissor, vk::DynamicState::eVertexInputEXT};

    vk::PipelineDynamicStateCreateInfo dynamicState{
        .dynamicStateCount = static_cast<uint32_t>(dynamicStates.size()),
        .pDynamicStates = dynamicStates.data()};

    vk::PipelineVertexInputStateCreateInfo vertexInputInfo{};

    vk::PipelineInputAssemblyStateCreateInfo inputAssembly{.topology = vk::PrimitiveTopology::eTriangleList};

    vk::PipelineViewportStateCreateInfo viewportState{.viewportCount = 1, .scissorCount = 1};

    vk::PipelineRasterizationStateCreateInfo rasterizer{
        .depthClampEnable = vk::False,
        .rasterizerDiscardEnable = vk::False,
        .polygonMode = vk::PolygonMode::eFill,
        .cullMode = vk::CullModeFlagBits::eNone,
        .frontFace = vk::FrontFace::eCounterClockwise,
        .depthBiasEnable = vk::False,
        .lineWidth = 1.0f};

    vk::PipelineMultisampleStateCreateInfo multisampling{
        .rasterizationSamples = msaaSamples,
        .sampleShadingEnable = vk::False};

    std::array<vk::PipelineColorBlendAttachmentState, 6> colorBlendAttachments;
    for (auto &attachment : colorBlendAttachments)
    {
        attachment.blendEnable = vk::False;
        attachment.colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                                    vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA;
    }
    vk::PipelineColorBlendStateCreateInfo colorBlending{
        .logicOpEnable = vk::False,
        .logicOp = vk::LogicOp::eCopy,
        .attachmentCount = static_cast<uint32_t>(colorBlendAttachments.size()),
        .pAttachments = colorBlendAttachments.data()};

    vk::PipelineDepthStencilStateCreateInfo depthStencil{
        .depthTestEnable = vk::True,
        .depthWriteEnable = vk::True,
        .depthCompareOp = vk::CompareOp::eLess,
        .depthBoundsTestEnable = vk::False,
        .stencilTestEnable = vk::False};

    vk::PushConstantRange pushConstantRange{
        .stageFlags = vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment,
        .offset = 0,
        .size = sizeof(MeshPushConstants)};

    std::array<vk::DescriptorSetLayout, 2> layouts = {
        *descriptorSetLayout,                    // Set 0 (Caméra)
        *textureManager.getDescriptorSetLayout() // Set 1 (Textures)
    };
    
    vk::PipelineLayoutCreateInfo pipelineLayoutInfo{
        .setLayoutCount = static_cast<uint32_t>(layouts.size()),
        .pSetLayouts = layouts.data(),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pushConstantRange};

    vk::Format renderFormat = findSupportedFormat(
        {vk::Format::eR16G16B16A16Sfloat, vk::Format::eR8G8B8A8Unorm, vk::Format::eB8G8R8A8Unorm},
        vk::ImageTiling::eOptimal,
        vk::FormatFeatureFlagBits::eColorAttachment | vk::FormatFeatureFlagBits::eSampledImage);

    std::array<vk::Format, 6> colorFormats = {
        renderFormat,
        renderFormat,
        renderFormat,
        renderFormat,
        renderFormat,
        renderFormat
    };

    pipelineLayout = vk::raii::PipelineLayout(device, pipelineLayoutInfo);

    vk::StructureChain<vk::GraphicsPipelineCreateInfo, vk::PipelineRenderingCreateInfo> pipelineCreateInfoChain = {
        {.stageCount = 2,
         .pStages = shaderStages,
         .pVertexInputState = &vertexInputInfo,
         .pInputAssemblyState = &inputAssembly,
         .pViewportState = &viewportState,
         .pRasterizationState = &rasterizer,
         .pMultisampleState = &multisampling,
         .pDepthStencilState = &depthStencil,
         .pColorBlendState = &colorBlending,
         .pDynamicState = &dynamicState,
         .layout = pipelineLayout,
         .renderPass = nullptr},
        {.colorAttachmentCount = static_cast<uint32_t>(colorFormats.size()),
         .pColorAttachmentFormats = colorFormats.data(),
         .depthAttachmentFormat = findDepthFormat()}};

    graphicsPipeline =
        vk::raii::Pipeline(device, nullptr, pipelineCreateInfoChain.get<vk::GraphicsPipelineCreateInfo>());
}

void VulkanApp::createBackgroundPipeline()
{
    vk::raii::ShaderModule shaderModule = VulkanUtils::createShaderModule(VulkanUtils::readFile("builddir/background.spv"), device);

    vk::PipelineShaderStageCreateInfo vertShaderStageInfo{
        .stage = vk::ShaderStageFlagBits::eVertex, .module = shaderModule, .pName = "vertMain"};

    vk::PipelineShaderStageCreateInfo fragShaderStageInfo{
        .stage = vk::ShaderStageFlagBits::eFragment, .module = shaderModule, .pName = "fragMain"};

    vk::PipelineShaderStageCreateInfo shaderStages[] = {vertShaderStageInfo, fragShaderStageInfo};

    std::vector<vk::DynamicState> dynamicStates = {vk::DynamicState::eViewport, vk::DynamicState::eScissor};

    vk::PipelineDynamicStateCreateInfo dynamicState{
        .dynamicStateCount = static_cast<uint32_t>(dynamicStates.size()),
        .pDynamicStates = dynamicStates.data()};

    vk::PipelineVertexInputStateCreateInfo vertexInputInfo{};

    vk::PipelineInputAssemblyStateCreateInfo inputAssembly{.topology = vk::PrimitiveTopology::eTriangleList};

    vk::PipelineViewportStateCreateInfo viewportState{.viewportCount = 1, .scissorCount = 1};

    vk::PipelineRasterizationStateCreateInfo rasterizer{
        .depthClampEnable = vk::False,
        .rasterizerDiscardEnable = vk::False,
        .polygonMode = vk::PolygonMode::eFill,
        .cullMode = vk::CullModeFlagBits::eNone,
        .frontFace = vk::FrontFace::eCounterClockwise,
        .depthBiasEnable = vk::False,
        .lineWidth = 1.0f};

    vk::PipelineMultisampleStateCreateInfo multisampling{
        .rasterizationSamples = msaaSamples,
        .sampleShadingEnable = vk::False};

    std::array<vk::PipelineColorBlendAttachmentState, 6> colorBlendAttachments;
    for (int i = 0; i < 6; i++)
    {
        colorBlendAttachments[i].blendEnable = vk::False;
        if (i == 0) {
            colorBlendAttachments[i].colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                                                      vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA;
        } else {
            colorBlendAttachments[i].colorWriteMask = {};
        }
    }
    
    vk::PipelineColorBlendStateCreateInfo colorBlending{
        .logicOpEnable = vk::False,
        .logicOp = vk::LogicOp::eCopy,
        .attachmentCount = static_cast<uint32_t>(colorBlendAttachments.size()),
        .pAttachments = colorBlendAttachments.data()};

    vk::PipelineDepthStencilStateCreateInfo depthStencil{
        .depthTestEnable = vk::True,
        .depthWriteEnable = vk::False,
        .depthCompareOp = vk::CompareOp::eLessOrEqual, // Z = 1.0 passes
        .depthBoundsTestEnable = vk::False,
        .stencilTestEnable = vk::False};

    vk::Format renderFormat = findSupportedFormat(
        {vk::Format::eR16G16B16A16Sfloat, vk::Format::eR8G8B8A8Unorm, vk::Format::eB8G8R8A8Unorm},
        vk::ImageTiling::eOptimal,
        vk::FormatFeatureFlagBits::eColorAttachment | vk::FormatFeatureFlagBits::eSampledImage);

    std::array<vk::Format, 6> colorFormats = {
        renderFormat, renderFormat, renderFormat, renderFormat, renderFormat, renderFormat
    };

    vk::StructureChain<vk::GraphicsPipelineCreateInfo, vk::PipelineRenderingCreateInfo> pipelineCreateInfoChain = {
        {.stageCount = 2,
         .pStages = shaderStages,
         .pVertexInputState = &vertexInputInfo,
         .pInputAssemblyState = &inputAssembly,
         .pViewportState = &viewportState,
         .pRasterizationState = &rasterizer,
         .pMultisampleState = &multisampling,
         .pDepthStencilState = &depthStencil,
         .pColorBlendState = &colorBlending,
         .pDynamicState = &dynamicState,
         .layout = pipelineLayout,
         .renderPass = nullptr},
        {.colorAttachmentCount = static_cast<uint32_t>(colorFormats.size()),
         .pColorAttachmentFormats = colorFormats.data(),
         .depthAttachmentFormat = findDepthFormat()}};

    backgroundPipeline =
        vk::raii::Pipeline(device, nullptr, pipelineCreateInfoChain.get<vk::GraphicsPipelineCreateInfo>());
}

void VulkanApp::createCommandPool()
{
    vk::CommandPoolCreateInfo poolInfo{.flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
                                       .queueFamilyIndex = queueIndex};
    commandPool = vk::raii::CommandPool(device, poolInfo);
}

void VulkanApp::createCommandBuffers()
{
    vk::CommandBufferAllocateInfo allocInfo{.commandPool = commandPool,
                                            .level = vk::CommandBufferLevel::ePrimary,
                                            .commandBufferCount = static_cast<uint32_t>(MAX_FRAMES_IN_FLIGHT)};
    commandBuffers = vk::raii::CommandBuffers(device, allocInfo);
}

void VulkanApp::transition_image_layout(
    uint32_t imageIndex, vk::ImageLayout old_layout,
    vk::ImageLayout new_layout, vk::AccessFlags2 src_access_mask,
    vk::AccessFlags2 dst_access_mask,
    vk::PipelineStageFlags2 src_stage_mask,
    vk::PipelineStageFlags2 dst_stage_mask,
    vk::ImageAspectFlags image_aspect_flags,
    uint32_t mipLevels)
{
    vk::ImageMemoryBarrier2 barrier = {.srcStageMask = src_stage_mask,
                                       .srcAccessMask = src_access_mask,
                                       .dstStageMask = dst_stage_mask,
                                       .dstAccessMask = dst_access_mask,
                                       .oldLayout = old_layout,
                                       .newLayout = new_layout,
                                       .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                       .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                       .image = swapChainImages[imageIndex],
                                       .subresourceRange = {.aspectMask = image_aspect_flags,
                                                            .baseMipLevel = 0,
                                                            .levelCount = mipLevels,
                                                            .baseArrayLayer = 0,
                                                            .layerCount = 1}};
    vk::DependencyInfo dependency_info = {
        .dependencyFlags = {}, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &barrier};
    commandBuffers[frameIndex].pipelineBarrier2(dependency_info);
}

void VulkanApp::transition_image_layout(const vk::raii::Image *image, vk::ImageLayout old_layout, vk::ImageLayout new_layout, vk::AccessFlags2 src_access_mask, vk::AccessFlags2 dst_access_mask, vk::PipelineStageFlags2 src_stage_mask, vk::PipelineStageFlags2 dst_stage_mask, vk::ImageAspectFlags image_aspect_flags, uint32_t mipLevels)
{
    vk::ImageMemoryBarrier2 barrier = {.srcStageMask = src_stage_mask,
                                       .srcAccessMask = src_access_mask,
                                       .dstStageMask = dst_stage_mask,
                                       .dstAccessMask = dst_access_mask,
                                       .oldLayout = old_layout,
                                       .newLayout = new_layout,
                                       .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                       .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                       .image = *image,
                                       .subresourceRange = {.aspectMask = image_aspect_flags,
                                                            .baseMipLevel = 0,
                                                            .levelCount = mipLevels,
                                                            .baseArrayLayer = 0,
                                                            .layerCount = 1}};
    vk::DependencyInfo dependency_info = {
        .dependencyFlags = {}, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &barrier};
    commandBuffers[frameIndex].pipelineBarrier2(dependency_info);
}

void transitionImageLayout(vk::raii::CommandBuffer &commandBuffer, const vk::raii::Image &image,
                           vk::ImageLayout oldLayout, vk::ImageLayout newLayout, uint32_t mipLevels)
{
    vk::ImageMemoryBarrier barrier{
        .oldLayout = oldLayout,
        .newLayout = newLayout,
        .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
        .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
        .image = image,
        .subresourceRange = {.aspectMask = vk::ImageAspectFlagBits::eColor, .levelCount = mipLevels, .layerCount = 1}};

    vk::PipelineStageFlags sourceStage;
    vk::PipelineStageFlags destinationStage;

    if (oldLayout == vk::ImageLayout::eUndefined && newLayout == vk::ImageLayout::eTransferDstOptimal)
    {
        barrier.srcAccessMask = vk::AccessFlags{};
        barrier.dstAccessMask = vk::AccessFlagBits::eTransferWrite;

        sourceStage = vk::PipelineStageFlagBits::eTopOfPipe;
        destinationStage = vk::PipelineStageFlagBits::eTransfer;
    }
    else if (oldLayout == vk::ImageLayout::eTransferDstOptimal &&
             newLayout == vk::ImageLayout::eShaderReadOnlyOptimal)
    {
        barrier.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
        barrier.dstAccessMask = vk::AccessFlagBits::eShaderRead;

        sourceStage = vk::PipelineStageFlagBits::eTransfer;
        destinationStage = vk::PipelineStageFlagBits::eFragmentShader;
    }
    else
    {
        throw std::invalid_argument("unsupported layout transition!");
    }

    commandBuffer.pipelineBarrier(sourceStage, destinationStage, {}, {}, {}, barrier);
}

void VulkanApp::createSyncObjects()
{
    assert(presentCompleteSemaphores.empty() && renderFinishedSemaphores.empty() && inFlightFences.empty());

    for (size_t i = 0; i < swapChainImages.size(); i++)
    {
        renderFinishedSemaphores.emplace_back(device, vk::SemaphoreCreateInfo());
    }

    for (size_t i = 0; i < size_t(MAX_FRAMES_IN_FLIGHT); i++)
    {
        presentCompleteSemaphores.emplace_back(device, vk::SemaphoreCreateInfo());
        inFlightFences.emplace_back(device, vk::FenceCreateInfo{.flags = vk::FenceCreateFlagBits::eSignaled});
    }
}

void VulkanApp::createTlas()
{
    uint32_t maxInstances = 0;
    uint32_t maxPrimitives = 0;
    for (const auto &model : models)
    {
        maxInstances += model->getMeshInstanceCount();
        maxPrimitives += model->getPrimitiveInstanceCount();
    }
    if (maxInstances == 0)
        return;

    vk::DeviceSize bufferSize = sizeof(vk::AccelerationStructureInstanceKHR) * maxInstances;
    vk::DeviceSize instanceDataBufferSize = sizeof(InstanceData) * maxPrimitives;

    instancesBuffers.clear();
    instancesBuffersMemory.clear();
    instancesBuffersMapped.clear();
    instanceDataBuffers.clear();
    instanceDataBuffersMemory.clear();
    instanceDataBuffersMapped.clear();
    tlasBuffers.clear();
    tlasBuffersMemory.clear();
    tlasHandles.clear();
    tlasScratchBuffers.clear();
    tlasScratchBuffersMemory.clear();

    for (size_t i = 0; i < size_t(MAX_FRAMES_IN_FLIGHT); i++)
    {
        auto [instBuf, instMem] = VulkanUtils::createBuffer(
            device, physicalDevice, bufferSize,
            vk::BufferUsageFlagBits::eShaderDeviceAddress | vk::BufferUsageFlagBits::eAccelerationStructureBuildInputReadOnlyKHR,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
        instancesBuffers.push_back(std::move(instBuf));
        instancesBuffersMapped.push_back(instMem.mapMemory(0, bufferSize));
        instancesBuffersMemory.push_back(std::move(instMem));

        auto [dataBuf, dataMem] = VulkanUtils::createBuffer(
            device, physicalDevice, instanceDataBufferSize,
            vk::BufferUsageFlagBits::eStorageBuffer,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
        instanceDataBuffers.push_back(std::move(dataBuf));
        instanceDataBuffersMapped.push_back(dataMem.mapMemory(0, instanceDataBufferSize));
        instanceDataBuffersMemory.push_back(std::move(dataMem));

        vk::BufferDeviceAddressInfo instancesAddrInfo{.buffer = *instancesBuffers[i]};
        vk::DeviceAddress instancesDeviceAddress = device.getBufferAddress(instancesAddrInfo);
        vk::AccelerationStructureGeometryInstancesDataKHR instancesData{
            .arrayOfPointers = vk::False,
            .data = instancesDeviceAddress};
        vk::AccelerationStructureGeometryKHR geometry{
            .geometryType = vk::GeometryTypeKHR::eInstances,
            .geometry = instancesData};
        vk::AccelerationStructureBuildGeometryInfoKHR buildInfo{
            .type = vk::AccelerationStructureTypeKHR::eTopLevel,
            .flags = vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastBuild,
            .mode = vk::BuildAccelerationStructureModeKHR::eBuild,
            .geometryCount = 1,
            .pGeometries = &geometry};
        vk::AccelerationStructureBuildSizesInfoKHR buildSizes = device.getAccelerationStructureBuildSizesKHR(
            vk::AccelerationStructureBuildTypeKHR::eDevice,
            buildInfo,
            maxInstances);

        auto [tlBuf, tlMem] = VulkanUtils::createBuffer(
            device, physicalDevice, buildSizes.accelerationStructureSize,
            vk::BufferUsageFlagBits::eAccelerationStructureStorageKHR | vk::BufferUsageFlagBits::eShaderDeviceAddress,
            vk::MemoryPropertyFlagBits::eDeviceLocal);
        tlasBuffers.push_back(std::move(tlBuf));

        vk::AccelerationStructureCreateInfoKHR createInfo{
            .buffer = *tlasBuffers[i],
            .offset = 0,
            .size = buildSizes.accelerationStructureSize,
            .type = vk::AccelerationStructureTypeKHR::eTopLevel};
        tlasHandles.push_back(device.createAccelerationStructureKHR(createInfo));
        tlasBuffersMemory.push_back(std::move(tlMem));

        auto [scBuf, scMem] = VulkanUtils::createBuffer(
            device, physicalDevice, buildSizes.buildScratchSize,
            vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress,
            vk::MemoryPropertyFlagBits::eDeviceLocal);
        tlasScratchBuffers.push_back(std::move(scBuf));
        tlasScratchBuffersMemory.push_back(std::move(scMem));
    }
}

void VulkanApp::updateTlasInstances(uint32_t currentFrame)
{
    std::vector<vk::AccelerationStructureInstanceKHR> instances;
    std::vector<InstanceData> instanceData;

    uint32_t customIndexOffset = 0;
    for (const auto &model : models)
    {
        model->populateTlasInstances(instances, instanceData, device, customIndexOffset);
    }

    blasInstancesCount = static_cast<uint32_t>(instances.size());

    if (instances.empty() || currentFrame >= instancesBuffersMapped.size())
        return;

    std::memcpy(instancesBuffersMapped[currentFrame], instances.data(), sizeof(vk::AccelerationStructureInstanceKHR) * instances.size());
    if (!instanceData.empty())
    {
        std::memcpy(instanceDataBuffersMapped[currentFrame], instanceData.data(), sizeof(InstanceData) * instanceData.size());
    }
}

void VulkanApp::createLightBuffers() {
    vk::DeviceSize bufferSize = sizeof(Light) * MAX_LIGHTS;

    lightBuffers.clear();
    lightBuffersMemory.clear();
    lightBuffersMapped.clear();

    for (size_t i = 0; i < size_t(MAX_FRAMES_IN_FLIGHT); i++)
    {
        auto [buffer, bufferMem] = VulkanUtils::createBuffer(
            device,
            physicalDevice,
            bufferSize,
            vk::BufferUsageFlagBits::eStorageBuffer,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);

        lightBuffersMapped.emplace_back(bufferMem.mapMemory(0, bufferSize));
        lightBuffers.emplace_back(std::move(buffer));
        lightBuffersMemory.emplace_back(std::move(bufferMem));
    }
}

void VulkanApp::createUniformBuffers()
{
    cameraUniformBuffers.clear();
    cameraUniformBuffersMemory.clear();
    cameraUniformBuffersMapped.clear();

    vk::DeviceSize bufferSize = sizeof(CameraUBO);

    for (size_t i = 0; i < size_t(MAX_FRAMES_IN_FLIGHT); i++)
    {
        auto [buffer, bufferMem] = VulkanUtils::createBuffer(
            device,
            physicalDevice,
            bufferSize,
            vk::BufferUsageFlagBits::eUniformBuffer,
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);

        cameraUniformBuffersMapped.emplace_back(bufferMem.mapMemory(0, bufferSize));

        cameraUniformBuffers.emplace_back(std::move(buffer));
        cameraUniformBuffersMemory.emplace_back(std::move(bufferMem));
    }
}

void VulkanApp::createRenderTargets(vk::Extent2D renderExtent, vk::Extent2D displayExtent)
{
    vk::Format colorFormat = findSupportedFormat(
        {vk::Format::eR16G16B16A16Sfloat, vk::Format::eR8G8B8A8Unorm, vk::Format::eB8G8R8A8Unorm},
        vk::ImageTiling::eOptimal,
        vk::FormatFeatureFlagBits::eColorAttachment | vk::FormatFeatureFlagBits::eSampledImage);

    vk::Format gbufferFormat = findSupportedFormat(
        {vk::Format::eR16G16B16A16Sfloat, vk::Format::eR8G8B8A8Unorm, vk::Format::eB8G8R8A8Unorm},
        vk::ImageTiling::eOptimal,
        vk::FormatFeatureFlagBits::eColorAttachment | vk::FormatFeatureFlagBits::eSampledImage | vk::FormatFeatureFlagBits::eStorageImage);

    vk::Format depthFormat = findDepthFormat();

    renderTargets.create(
        device,
        physicalDevice,
        renderExtent,
        displayExtent,
        colorFormat,
        gbufferFormat,
        depthFormat,
        msaaSamples);
}

void VulkanApp::createReflectionResources()
{
    reflectionDescriptorSet = nullptr;
    reflectionDescriptorPool = nullptr;
    reflectionPipeline = nullptr;
    reflectionPipelineLayout = nullptr;
    reflectionDescriptorSetLayout = nullptr;

    std::array<vk::DescriptorSetLayoutBinding, 6> bindings = {
        vk::DescriptorSetLayoutBinding{.binding = 0, .descriptorType = vk::DescriptorType::eSampledImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 1, .descriptorType = vk::DescriptorType::eSampledImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 2, .descriptorType = vk::DescriptorType::eSampledImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 3, .descriptorType = vk::DescriptorType::eSampledImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 4, .descriptorType = vk::DescriptorType::eStorageImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 5, .descriptorType = vk::DescriptorType::eStorageImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute}
    };

    vk::DescriptorSetLayoutCreateInfo layoutInfo{
        .bindingCount = static_cast<uint32_t>(bindings.size()),
        .pBindings = bindings.data()};
    reflectionDescriptorSetLayout = vk::raii::DescriptorSetLayout(device, layoutInfo);

    std::array<vk::DescriptorSetLayout, 3> setLayouts = {
        *descriptorSetLayout,                    // Set 0 (Caméra, TLAS, InstanceData, Sky, Lights)
        *textureManager.getDescriptorSetLayout(), // Set 1 (Textures bindless)
        *reflectionDescriptorSetLayout           // Set 2 (G-Buffer + sorties réflexions)
    };

    vk::PipelineLayoutCreateInfo pipelineLayoutInfo{
        .setLayoutCount = static_cast<uint32_t>(setLayouts.size()),
        .pSetLayouts = setLayouts.data()};
    reflectionPipelineLayout = vk::raii::PipelineLayout(device, pipelineLayoutInfo);

    vk::raii::ShaderModule shaderModule = VulkanUtils::createShaderModule(VulkanUtils::readFile("builddir/reflections.spv"), device);
    vk::ComputePipelineCreateInfo pipelineInfo{
        .stage = vk::PipelineShaderStageCreateInfo{
            .stage = vk::ShaderStageFlagBits::eCompute,
            .module = *shaderModule,
            .pName = "main"},
        .layout = *reflectionPipelineLayout};
    reflectionPipeline = vk::raii::Pipeline(device, nullptr, pipelineInfo);

    std::array<vk::DescriptorPoolSize, 2> poolSizes = {
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eSampledImage, .descriptorCount = 4},
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eStorageImage, .descriptorCount = 2}
    };
    vk::DescriptorPoolCreateInfo poolInfo{
        .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
        .maxSets = 1,
        .poolSizeCount = static_cast<uint32_t>(poolSizes.size()),
        .pPoolSizes = poolSizes.data()};
    reflectionDescriptorPool = vk::raii::DescriptorPool(device, poolInfo);

    vk::DescriptorSetLayout rawLayout = *reflectionDescriptorSetLayout;
    vk::DescriptorSetAllocateInfo allocInfo{
        .descriptorPool = *reflectionDescriptorPool,
        .descriptorSetCount = 1,
        .pSetLayouts = &rawLayout};
    reflectionDescriptorSet = std::move(device.allocateDescriptorSets(allocInfo).front());

    vk::DescriptorImageInfo depthInfo{.imageView = *renderTargets.depth.view, .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::DescriptorImageInfo albedoInfo{.imageView = *renderTargets.albedoMetallic.view, .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::DescriptorImageInfo normalInfo{.imageView = *renderTargets.normal.view, .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::DescriptorImageInfo roughnessInfo{.imageView = *renderTargets.roughness.view, .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::DescriptorImageInfo outReflInfo{.imageView = *renderTargets.rawSpecular.view, .imageLayout = vk::ImageLayout::eGeneral};
    vk::DescriptorImageInfo outRayLenInfo{.imageView = *renderTargets.rayLength.view, .imageLayout = vk::ImageLayout::eGeneral};

    std::array<vk::WriteDescriptorSet, 6> writes = {
        vk::WriteDescriptorSet{.dstSet = *reflectionDescriptorSet, .dstBinding = 0, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage, .pImageInfo = &depthInfo},
        vk::WriteDescriptorSet{.dstSet = *reflectionDescriptorSet, .dstBinding = 1, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage, .pImageInfo = &albedoInfo},
        vk::WriteDescriptorSet{.dstSet = *reflectionDescriptorSet, .dstBinding = 2, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage, .pImageInfo = &normalInfo},
        vk::WriteDescriptorSet{.dstSet = *reflectionDescriptorSet, .dstBinding = 3, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage, .pImageInfo = &roughnessInfo},
        vk::WriteDescriptorSet{.dstSet = *reflectionDescriptorSet, .dstBinding = 4, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eStorageImage, .pImageInfo = &outReflInfo},
        vk::WriteDescriptorSet{.dstSet = *reflectionDescriptorSet, .dstBinding = 5, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eStorageImage, .pImageInfo = &outRayLenInfo}
    };
    device.updateDescriptorSets(writes, nullptr);
}

void VulkanApp::createGIResources()
{
    giDescriptorSet = nullptr;
    giDescriptorPool = nullptr;
    giPipeline = nullptr;
    giPipelineLayout = nullptr;
    giDescriptorSetLayout = nullptr;

    std::array<vk::DescriptorSetLayoutBinding, 9> bindings = {
        vk::DescriptorSetLayoutBinding{.binding = 0, .descriptorType = vk::DescriptorType::eSampledImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 1, .descriptorType = vk::DescriptorType::eSampledImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 2, .descriptorType = vk::DescriptorType::eSampledImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 3, .descriptorType = vk::DescriptorType::eStorageImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 4, .descriptorType = vk::DescriptorType::eStorageImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 5, .descriptorType = vk::DescriptorType::eStorageImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 6, .descriptorType = vk::DescriptorType::eSampledImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 7, .descriptorType = vk::DescriptorType::eStorageImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 8, .descriptorType = vk::DescriptorType::eStorageImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute}
    };

    vk::DescriptorSetLayoutCreateInfo layoutInfo{
        .bindingCount = static_cast<uint32_t>(bindings.size()),
        .pBindings = bindings.data()};
    giDescriptorSetLayout = vk::raii::DescriptorSetLayout(device, layoutInfo);

    std::array<vk::DescriptorSetLayout, 3> setLayouts = {
        *descriptorSetLayout,                     // Set 0 (Caméra, TLAS, InstanceData, Sky, Lights)
        *textureManager.getDescriptorSetLayout(), // Set 1 (Textures bindless)
        *giDescriptorSetLayout                    // Set 2 (G-Buffer + sorties GI)
    };

    vk::PipelineLayoutCreateInfo pipelineLayoutInfo{
        .setLayoutCount = static_cast<uint32_t>(setLayouts.size()),
        .pSetLayouts = setLayouts.data()};
    giPipelineLayout = vk::raii::PipelineLayout(device, pipelineLayoutInfo);

    vk::raii::ShaderModule shaderModule = VulkanUtils::createShaderModule(VulkanUtils::readFile("builddir/gi.spv"), device);
    vk::ComputePipelineCreateInfo pipelineInfo{
        .stage = vk::PipelineShaderStageCreateInfo{
            .stage = vk::ShaderStageFlagBits::eCompute,
            .module = *shaderModule,
            .pName = "main"},
        .layout = *giPipelineLayout};
    giPipeline = vk::raii::Pipeline(device, nullptr, pipelineInfo);

    std::array<vk::DescriptorPoolSize, 2> poolSizes = {
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eSampledImage, .descriptorCount = 4},
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eStorageImage, .descriptorCount = 5}
    };
    vk::DescriptorPoolCreateInfo poolInfo{
        .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
        .maxSets = 1,
        .poolSizeCount = static_cast<uint32_t>(poolSizes.size()),
        .pPoolSizes = poolSizes.data()};
    giDescriptorPool = vk::raii::DescriptorPool(device, poolInfo);

    vk::DescriptorSetLayout rawLayout = *giDescriptorSetLayout;
    vk::DescriptorSetAllocateInfo allocInfo{
        .descriptorPool = *giDescriptorPool,
        .descriptorSetCount = 1,
        .pSetLayouts = &rawLayout};
    giDescriptorSet = std::move(device.allocateDescriptorSets(allocInfo).front());

    vk::DescriptorImageInfo depthInfo{.imageView = *renderTargets.depth.view, .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::DescriptorImageInfo normalInfo{.imageView = *renderTargets.normal.view, .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::DescriptorImageInfo roughnessInfo{.imageView = *renderTargets.roughness.view, .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::DescriptorImageInfo outRawGiInfo{.imageView = *renderTargets.rawDiffuseGI.view, .imageLayout = vk::ImageLayout::eGeneral};
    vk::DescriptorImageInfo outViewZInfo{.imageView = *renderTargets.viewZ.view, .imageLayout = vk::ImageLayout::eGeneral};
    vk::DescriptorImageInfo outNormalRoughnessInfo{.imageView = *renderTargets.normalRoughness.view, .imageLayout = vk::ImageLayout::eGeneral};
    vk::DescriptorImageInfo directColorInfo{.imageView = *renderTargets.directLighting.view, .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::DescriptorImageInfo outShadowPenumbraInfo{.imageView = *renderTargets.rawShadowPenumbra.view, .imageLayout = vk::ImageLayout::eGeneral};
    vk::DescriptorImageInfo outShadowTranslucencyInfo{.imageView = *renderTargets.rawShadowTranslucency.view, .imageLayout = vk::ImageLayout::eGeneral};

    std::array<vk::WriteDescriptorSet, 9> writes = {
        vk::WriteDescriptorSet{.dstSet = *giDescriptorSet, .dstBinding = 0, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage, .pImageInfo = &depthInfo},
        vk::WriteDescriptorSet{.dstSet = *giDescriptorSet, .dstBinding = 1, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage, .pImageInfo = &normalInfo},
        vk::WriteDescriptorSet{.dstSet = *giDescriptorSet, .dstBinding = 2, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage, .pImageInfo = &roughnessInfo},
        vk::WriteDescriptorSet{.dstSet = *giDescriptorSet, .dstBinding = 3, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eStorageImage, .pImageInfo = &outRawGiInfo},
        vk::WriteDescriptorSet{.dstSet = *giDescriptorSet, .dstBinding = 4, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eStorageImage, .pImageInfo = &outViewZInfo},
        vk::WriteDescriptorSet{.dstSet = *giDescriptorSet, .dstBinding = 5, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eStorageImage, .pImageInfo = &outNormalRoughnessInfo},
        vk::WriteDescriptorSet{.dstSet = *giDescriptorSet, .dstBinding = 6, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage, .pImageInfo = &directColorInfo},
        vk::WriteDescriptorSet{.dstSet = *giDescriptorSet, .dstBinding = 7, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eStorageImage, .pImageInfo = &outShadowPenumbraInfo},
        vk::WriteDescriptorSet{.dstSet = *giDescriptorSet, .dstBinding = 8, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eStorageImage, .pImageInfo = &outShadowTranslucencyInfo}
    };
    device.updateDescriptorSets(writes, nullptr);
}

void VulkanApp::createTransmissiveResources()
{
    transmissiveDescriptorSet = nullptr;
    transmissivePipeline = nullptr;
    transmissivePipelineLayout = nullptr;
    transmissiveDescriptorSetLayout = nullptr;
    transmissiveDescriptorPool = nullptr;
    transmissiveBgSampler = nullptr;

    vk::SamplerCreateInfo bgSamplerInfo{
        .magFilter = vk::Filter::eLinear,
        .minFilter = vk::Filter::eLinear,
        .mipmapMode = vk::SamplerMipmapMode::eLinear,
        .addressModeU = vk::SamplerAddressMode::eClampToEdge,
        .addressModeV = vk::SamplerAddressMode::eClampToEdge,
        .addressModeW = vk::SamplerAddressMode::eClampToEdge,
        .mipLodBias = 0.0f,
        .anisotropyEnable = vk::False,
        .maxAnisotropy = 1.0f,
        .compareEnable = vk::False,
        .minLod = 0.0f,
        .maxLod = static_cast<float>(renderTargets.backgroundHDR.mipLevels)};
    transmissiveBgSampler = vk::raii::Sampler(device, bgSamplerInfo);

    std::array<vk::DescriptorSetLayoutBinding, 2> bindings = {
        vk::DescriptorSetLayoutBinding{.binding = 0, .descriptorType = vk::DescriptorType::eCombinedImageSampler, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eFragment},
        vk::DescriptorSetLayoutBinding{.binding = 1, .descriptorType = vk::DescriptorType::eSampledImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eFragment}
    };

    vk::DescriptorSetLayoutCreateInfo layoutInfo{
        .bindingCount = static_cast<uint32_t>(bindings.size()),
        .pBindings = bindings.data()};
    transmissiveDescriptorSetLayout = vk::raii::DescriptorSetLayout(device, layoutInfo);

    vk::PushConstantRange pushConstantRange{
        .stageFlags = vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment,
        .offset = 0,
        .size = sizeof(MeshPushConstants)};

    std::array<vk::DescriptorSetLayout, 3> setLayouts = {
        *descriptorSetLayout,                     // Set 0 (Caméra, TLAS, InstanceData, Sky, Lights)
        *textureManager.getDescriptorSetLayout(), // Set 1 (Textures bindless)
        *transmissiveDescriptorSetLayout          // Set 2 (backgroundHDR mipmappé + viewZ)
    };

    vk::PipelineLayoutCreateInfo pipelineLayoutInfo{
        .setLayoutCount = static_cast<uint32_t>(setLayouts.size()),
        .pSetLayouts = setLayouts.data(),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pushConstantRange};
    transmissivePipelineLayout = vk::raii::PipelineLayout(device, pipelineLayoutInfo);

    vk::raii::ShaderModule shaderModule = VulkanUtils::createShaderModule(VulkanUtils::readFile("builddir/transmissive.spv"), device);
    vk::PipelineShaderStageCreateInfo vertShaderStageInfo{
        .stage = vk::ShaderStageFlagBits::eVertex, .module = shaderModule, .pName = "vertMain"};
    vk::PipelineShaderStageCreateInfo fragShaderStageInfo{
        .stage = vk::ShaderStageFlagBits::eFragment, .module = shaderModule, .pName = "fragMain"};
    vk::PipelineShaderStageCreateInfo shaderStages[] = {vertShaderStageInfo, fragShaderStageInfo};

    std::vector<vk::DynamicState> dynamicStates = {
        vk::DynamicState::eViewport,
        vk::DynamicState::eScissor,
        vk::DynamicState::eVertexInputEXT};

    vk::PipelineDynamicStateCreateInfo dynamicState{
        .dynamicStateCount = static_cast<uint32_t>(dynamicStates.size()),
        .pDynamicStates = dynamicStates.data()};

    vk::PipelineVertexInputStateCreateInfo vertexInputInfo{};
    vk::PipelineInputAssemblyStateCreateInfo inputAssembly{.topology = vk::PrimitiveTopology::eTriangleList};
    vk::PipelineViewportStateCreateInfo viewportState{.viewportCount = 1, .scissorCount = 1};

    vk::PipelineRasterizationStateCreateInfo rasterizer{
        .depthClampEnable = vk::False,
        .rasterizerDiscardEnable = vk::False,
        .polygonMode = vk::PolygonMode::eFill,
        .cullMode = vk::CullModeFlagBits::eNone,
        .frontFace = vk::FrontFace::eCounterClockwise,
        .depthBiasEnable = vk::False,
        .lineWidth = 1.0f};

    vk::PipelineMultisampleStateCreateInfo multisampling{
        .rasterizationSamples = msaaSamples,
        .sampleShadingEnable = vk::False};

    vk::PipelineColorBlendAttachmentState colorBlendAttachment{
        .blendEnable = vk::False,
        .colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                          vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA};
    vk::PipelineColorBlendStateCreateInfo colorBlending{
        .logicOpEnable = vk::False,
        .logicOp = vk::LogicOp::eCopy,
        .attachmentCount = 1,
        .pAttachments = &colorBlendAttachment};

    vk::PipelineDepthStencilStateCreateInfo depthStencil{
        .depthTestEnable = vk::True,
        .depthWriteEnable = vk::True,
        .depthCompareOp = vk::CompareOp::eLessOrEqual,
        .depthBoundsTestEnable = vk::False,
        .stencilTestEnable = vk::False};

    vk::Format hdrFormat = vk::Format::eR16G16B16A16Sfloat;
    vk::StructureChain<vk::GraphicsPipelineCreateInfo, vk::PipelineRenderingCreateInfo> pipelineCreateInfoChain = {
        {.stageCount = 2,
         .pStages = shaderStages,
         .pVertexInputState = &vertexInputInfo,
         .pInputAssemblyState = &inputAssembly,
         .pViewportState = &viewportState,
         .pRasterizationState = &rasterizer,
         .pMultisampleState = &multisampling,
         .pDepthStencilState = &depthStencil,
         .pColorBlendState = &colorBlending,
         .pDynamicState = &dynamicState,
         .layout = *transmissivePipelineLayout,
         .renderPass = nullptr},
        {.colorAttachmentCount = 1,
         .pColorAttachmentFormats = &hdrFormat,
         .depthAttachmentFormat = findDepthFormat()}};

    transmissivePipeline = vk::raii::Pipeline(device, nullptr, pipelineCreateInfoChain.get<vk::GraphicsPipelineCreateInfo>());

    std::array<vk::DescriptorPoolSize, 2> poolSizes = {
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eCombinedImageSampler, .descriptorCount = 1},
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eSampledImage, .descriptorCount = 1}
    };
    vk::DescriptorPoolCreateInfo poolInfo{
        .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
        .maxSets = 1,
        .poolSizeCount = static_cast<uint32_t>(poolSizes.size()),
        .pPoolSizes = poolSizes.data()};
    transmissiveDescriptorPool = vk::raii::DescriptorPool(device, poolInfo);

    vk::DescriptorSetLayout rawLayout = *transmissiveDescriptorSetLayout;
    vk::DescriptorSetAllocateInfo allocInfo{
        .descriptorPool = *transmissiveDescriptorPool,
        .descriptorSetCount = 1,
        .pSetLayouts = &rawLayout};
    transmissiveDescriptorSet = std::move(device.allocateDescriptorSets(allocInfo).front());

    vk::DescriptorImageInfo bgInfo{
        .sampler = *transmissiveBgSampler,
        .imageView = *renderTargets.backgroundHDR.view,
        .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
    vk::DescriptorImageInfo viewZInfo{
        .imageView = *renderTargets.viewZ.view,
        .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};

    std::array<vk::WriteDescriptorSet, 2> writes = {
        vk::WriteDescriptorSet{.dstSet = *transmissiveDescriptorSet, .dstBinding = 0, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eCombinedImageSampler, .pImageInfo = &bgInfo},
        vk::WriteDescriptorSet{.dstSet = *transmissiveDescriptorSet, .dstBinding = 1, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage, .pImageInfo = &viewZInfo}
    };
    device.updateDescriptorSets(writes, nullptr);
}

void VulkanApp::createTonemapResources()
{
    tonemapDescriptorSets.clear();
    tonemapPipeline = nullptr;
    tonemapPipelineLayout = nullptr;
    tonemapDescriptorSetLayout = nullptr;
    tonemapDescriptorPool = nullptr;
    tonemapSampler = nullptr;

    vk::SamplerCreateInfo samplerInfo{
        .magFilter = vk::Filter::eLinear,
        .minFilter = vk::Filter::eLinear,
        .mipmapMode = vk::SamplerMipmapMode::eNearest,
        .addressModeU = vk::SamplerAddressMode::eClampToEdge,
        .addressModeV = vk::SamplerAddressMode::eClampToEdge,
        .addressModeW = vk::SamplerAddressMode::eClampToEdge,
        .mipLodBias = 0.0f,
        .anisotropyEnable = vk::False,
        .maxAnisotropy = 1.0f,
        .compareEnable = vk::False,
        .minLod = 0.0f,
        .maxLod = 0.0f};
    tonemapSampler = vk::raii::Sampler(device, samplerInfo);

    std::array<vk::DescriptorSetLayoutBinding, 2> bindings = {
        vk::DescriptorSetLayoutBinding{.binding = 0, .descriptorType = vk::DescriptorType::eCombinedImageSampler, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 1, .descriptorType = vk::DescriptorType::eStorageImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute}
    };

    vk::DescriptorSetLayoutCreateInfo layoutInfo{
        .bindingCount = static_cast<uint32_t>(bindings.size()),
        .pBindings = bindings.data()};
    tonemapDescriptorSetLayout = vk::raii::DescriptorSetLayout(device, layoutInfo);

    vk::PushConstantRange pushConstantRange{
        .stageFlags = vk::ShaderStageFlagBits::eCompute,
        .offset = 0,
        .size = sizeof(uint32_t)};

    vk::PipelineLayoutCreateInfo pipelineLayoutInfo{
        .setLayoutCount = 1,
        .pSetLayouts = &(*tonemapDescriptorSetLayout),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pushConstantRange};
    tonemapPipelineLayout = vk::raii::PipelineLayout(device, pipelineLayoutInfo);

    vk::raii::ShaderModule shaderModule = VulkanUtils::createShaderModule(VulkanUtils::readFile("builddir/tonemap.spv"), device);
    vk::ComputePipelineCreateInfo pipelineInfo{
        .stage = vk::PipelineShaderStageCreateInfo{
            .stage = vk::ShaderStageFlagBits::eCompute,
            .module = *shaderModule,
            .pName = "main"},
        .layout = *tonemapPipelineLayout};
    tonemapPipeline = vk::raii::Pipeline(device, nullptr, pipelineInfo);

    const uint32_t imageCount = static_cast<uint32_t>(swapChainImageViews.size());
    std::array<vk::DescriptorPoolSize, 2> poolSizes = {
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eCombinedImageSampler, .descriptorCount = imageCount},
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eStorageImage, .descriptorCount = imageCount}
    };
    vk::DescriptorPoolCreateInfo poolInfo{
        .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
        .maxSets = imageCount,
        .poolSizeCount = static_cast<uint32_t>(poolSizes.size()),
        .pPoolSizes = poolSizes.data()};
    tonemapDescriptorPool = vk::raii::DescriptorPool(device, poolInfo);

    std::vector<vk::DescriptorSetLayout> layouts(imageCount, *tonemapDescriptorSetLayout);
    vk::DescriptorSetAllocateInfo allocInfo{
        .descriptorPool = *tonemapDescriptorPool,
        .descriptorSetCount = imageCount,
        .pSetLayouts = layouts.data()};
    tonemapDescriptorSets = device.allocateDescriptorSets(allocInfo);

    TrackedImage* tonemapSource = reconstructionBackend
        ? reconstructionBackend->getTonemapSource(renderTargets)
        : &renderTargets.opaqueSceneHDR;
    if (!tonemapSource) {
        tonemapSource = &renderTargets.opaqueSceneHDR;
    }

    for (uint32_t i = 0; i < imageCount; ++i) {
        vk::DescriptorImageInfo hdrInfo{
            .sampler = *tonemapSampler,
            .imageView = *tonemapSource->view,
            .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
        vk::DescriptorImageInfo swapchainInfo{
            .imageView = *swapChainImageViews[i],
            .imageLayout = vk::ImageLayout::eGeneral};

        std::array<vk::WriteDescriptorSet, 2> writes = {
            vk::WriteDescriptorSet{.dstSet = *tonemapDescriptorSets[i], .dstBinding = 0, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eCombinedImageSampler, .pImageInfo = &hdrInfo},
            vk::WriteDescriptorSet{.dstSet = *tonemapDescriptorSets[i], .dstBinding = 1, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eStorageImage, .pImageInfo = &swapchainInfo}
        };
        device.updateDescriptorSets(writes, nullptr);
    }
}

void VulkanApp::createBlurMipsResources()
{
    blurMipsDescriptorSets.clear();
    blurMipsPipeline = nullptr;
    blurMipsPipelineLayout = nullptr;
    blurMipsDescriptorSetLayout = nullptr;
    blurMipsDescriptorPool = nullptr;
    blurMipsSampler = nullptr;

    const uint32_t mipLevels = renderTargets.backgroundHDR.mipLevels;
    if (mipLevels <= 1) {
        return;
    }

    vk::SamplerCreateInfo samplerInfo{
        .magFilter = vk::Filter::eLinear,
        .minFilter = vk::Filter::eLinear,
        .mipmapMode = vk::SamplerMipmapMode::eNearest,
        .addressModeU = vk::SamplerAddressMode::eClampToEdge,
        .addressModeV = vk::SamplerAddressMode::eClampToEdge,
        .addressModeW = vk::SamplerAddressMode::eClampToEdge,
        .mipLodBias = 0.0f,
        .anisotropyEnable = vk::False,
        .maxAnisotropy = 1.0f,
        .compareEnable = vk::False,
        .minLod = 0.0f,
        .maxLod = 0.0f};
    blurMipsSampler = vk::raii::Sampler(device, samplerInfo);

    std::array<vk::DescriptorSetLayoutBinding, 2> bindings = {
        vk::DescriptorSetLayoutBinding{.binding = 0, .descriptorType = vk::DescriptorType::eCombinedImageSampler, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 1, .descriptorType = vk::DescriptorType::eStorageImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute}
    };

    vk::DescriptorSetLayoutCreateInfo layoutInfo{
        .bindingCount = static_cast<uint32_t>(bindings.size()),
        .pBindings = bindings.data()};
    blurMipsDescriptorSetLayout = vk::raii::DescriptorSetLayout(device, layoutInfo);

    vk::PushConstantRange pushConstantRange{
        .stageFlags = vk::ShaderStageFlagBits::eCompute,
        .offset = 0,
        .size = sizeof(uint32_t) * 3};

    vk::PipelineLayoutCreateInfo pipelineLayoutInfo{
        .setLayoutCount = 1,
        .pSetLayouts = &(*blurMipsDescriptorSetLayout),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pushConstantRange};
    blurMipsPipelineLayout = vk::raii::PipelineLayout(device, pipelineLayoutInfo);

    vk::raii::ShaderModule shaderModule = VulkanUtils::createShaderModule(VulkanUtils::readFile("builddir/blur_mips.spv"), device);
    vk::ComputePipelineCreateInfo pipelineInfo{
        .stage = vk::PipelineShaderStageCreateInfo{
            .stage = vk::ShaderStageFlagBits::eCompute,
            .module = *shaderModule,
            .pName = "main"},
        .layout = *blurMipsPipelineLayout};
    blurMipsPipeline = vk::raii::Pipeline(device, nullptr, pipelineInfo);

    const uint32_t passCount = (mipLevels - 1) * 2;
    std::array<vk::DescriptorPoolSize, 2> poolSizes = {
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eCombinedImageSampler, .descriptorCount = passCount},
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eStorageImage, .descriptorCount = passCount}
    };
    vk::DescriptorPoolCreateInfo poolInfo{
        .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
        .maxSets = passCount,
        .poolSizeCount = static_cast<uint32_t>(poolSizes.size()),
        .pPoolSizes = poolSizes.data()};
    blurMipsDescriptorPool = vk::raii::DescriptorPool(device, poolInfo);

    std::vector<vk::DescriptorSetLayout> layouts(passCount, *blurMipsDescriptorSetLayout);
    vk::DescriptorSetAllocateInfo allocInfo{
        .descriptorPool = *blurMipsDescriptorPool,
        .descriptorSetCount = passCount,
        .pSetLayouts = layouts.data()};
    blurMipsDescriptorSets = device.allocateDescriptorSets(allocInfo);

    for (uint32_t mip = 1; mip < mipLevels; ++mip) {
        const uint32_t hIdx = (mip - 1) * 2;
        const uint32_t vIdx = hIdx + 1;

        vk::DescriptorImageInfo hSrcInfo{
            .sampler = *blurMipsSampler,
            .imageView = *renderTargets.backgroundHDRMipViews[mip - 1],
            .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
        vk::DescriptorImageInfo hDstInfo{
            .imageView = *renderTargets.backgroundHDRScratchMipViews[mip],
            .imageLayout = vk::ImageLayout::eGeneral};
        std::array<vk::WriteDescriptorSet, 2> hWrites = {
            vk::WriteDescriptorSet{.dstSet = *blurMipsDescriptorSets[hIdx], .dstBinding = 0, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eCombinedImageSampler, .pImageInfo = &hSrcInfo},
            vk::WriteDescriptorSet{.dstSet = *blurMipsDescriptorSets[hIdx], .dstBinding = 1, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eStorageImage, .pImageInfo = &hDstInfo}
        };
        device.updateDescriptorSets(hWrites, nullptr);

        vk::DescriptorImageInfo vSrcInfo{
            .sampler = *blurMipsSampler,
            .imageView = *renderTargets.backgroundHDRScratchMipViews[mip],
            .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal};
        vk::DescriptorImageInfo vDstInfo{
            .imageView = *renderTargets.backgroundHDRMipViews[mip],
            .imageLayout = vk::ImageLayout::eGeneral};
        std::array<vk::WriteDescriptorSet, 2> vWrites = {
            vk::WriteDescriptorSet{.dstSet = *blurMipsDescriptorSets[vIdx], .dstBinding = 0, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eCombinedImageSampler, .pImageInfo = &vSrcInfo},
            vk::WriteDescriptorSet{.dstSet = *blurMipsDescriptorSets[vIdx], .dstBinding = 1, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eStorageImage, .pImageInfo = &vDstInfo}
        };
        device.updateDescriptorSets(vWrites, nullptr);
    }
}

void VulkanApp::initReconstructionBackend()
{
    vk::Extent2D renderExtent = swapChainExtent;
    reconstructionLastError.clear();

    try {
        if (activeReconstructionMode == ReconstructionMode::Modular) {
            if (!dynamic_cast<ModularDenoiserBackend*>(reconstructionBackend.get())) {
                reconstructionBackend = std::make_unique<ModularDenoiserBackend>(device, physicalDevice, commandPool, graphicsQueue);
            }
            renderExtent = computeModularRenderExtent(swapChainExtent);
        }
#ifdef ENABLE_DLSS
        else if (activeReconstructionMode == ReconstructionMode::DlssRR) {
            if (!dlssSupported) {
                throw std::runtime_error("DLSS est indisponible sur ce GPU/driver");
            }
            auto* dlss = dynamic_cast<DlssRRBackend*>(reconstructionBackend.get());
            if (!dlss) {
                auto newDlss = std::make_unique<DlssRRBackend>(instance, physicalDevice, device, commandPool, graphicsQueue);
                if (!newDlss->isAvailable()) {
                    throw std::runtime_error("le provider NVIDIA DLSS n'a pas pu etre initialise");
                }
                dlss = newDlss.get();
                reconstructionBackend = std::move(newDlss);
            }
            dlss->setQualityMode(pendingDlssQuality);
            dlss->setModelPreset(pendingDlssPreset);
            renderExtent = dlss->queryOptimalRenderExtent(swapChainExtent, pendingDlssQuality);
        }
#endif
#ifdef ENABLE_FSR
        else if (activeReconstructionMode == ReconstructionMode::Fsr3 ||
                 activeReconstructionMode == ReconstructionMode::Fsr4) {
            const FsrVersion requestedVersion = activeReconstructionMode == ReconstructionMode::Fsr3
                ? FsrVersion::FSR3
                : FsrVersion::FSR4;
            auto* fsr = dynamic_cast<FsrBackend*>(reconstructionBackend.get());
            if (!fsr || fsr->getVersion() != requestedVersion) {
                auto newFsr = std::make_unique<FsrBackend>(
                    device, physicalDevice, commandPool, graphicsQueue,
                    requestedVersion, pendingFsrQuality);
                fsr = newFsr.get();
                reconstructionBackend = std::move(newFsr);
            }
            fsr->setQualityMode(pendingFsrQuality);
            renderExtent = fsr->queryOptimalRenderExtent(swapChainExtent);
        }
#endif
        else {
            throw std::runtime_error("le backend de reconstruction selectionne n'est pas compile");
        }

        // Crée renderTargets avec renderExtent (interne) et swapChainExtent (affichage)
        createRenderTargets(renderExtent, swapChainExtent);
        createReflectionResources();
        createGIResources();
        reconstructionBackend->resize(
            renderExtent, swapChainExtent, renderTargets,
            static_cast<uint32_t>(swapChainImageViews.size()));
        if (!reconstructionBackend->isAvailable()) {
            throw std::runtime_error("le backend de reconstruction n'a pas pu etre initialise");
        }
    } catch (const std::exception& e) {
        if (activeReconstructionMode == ReconstructionMode::Modular) {
            throw;
        }

        const ReconstructionMode failedMode = activeReconstructionMode;
        std::cerr << "[Reconstruction] Echec d'initialisation, bascule sur Modulaire (FFX + NRD) : "
                  << e.what() << std::endl;
        reconstructionLastError = e.what();
        activeReconstructionMode = ReconstructionMode::Modular;
        pendingReconstructionMode = ReconstructionMode::Modular;
        if (failedMode == ReconstructionMode::DlssRR) {
            dlssSupported = false;
        }

        reconstructionBackend.reset();
        reconstructionBackend = std::make_unique<ModularDenoiserBackend>(
            device, physicalDevice, commandPool, graphicsQueue);
        renderExtent = computeModularRenderExtent(swapChainExtent);
        createRenderTargets(renderExtent, swapChainExtent);
        createReflectionResources();
        createGIResources();
        reconstructionBackend->resize(
            renderExtent, swapChainExtent, renderTargets,
            static_cast<uint32_t>(swapChainImageViews.size()));
    }

    // Les upscalers temporels nécessitent un biais négatif ; le mode Modulaire
    // conserve un biais nul pour éviter le scintillement de son upscale spatial.
    const float mipBias = (useTemporalUpscaling() && renderExtent.width < swapChainExtent.width)
        ? (std::log2(static_cast<float>(renderExtent.width) / static_cast<float>(swapChainExtent.width)) - 1.0f)
        : 0.0f;
    textureManager.setMipLodBias(mipBias);
}

void VulkanApp::rebuildReconstructionPipeline()
{
    initReconstructionBackend();
    createTransmissiveResources();
    createTonemapResources();
    createBlurMipsResources();
}

void VulkanApp::createDescriptorPool()
{
    // We need MAX_FRAMES_IN_FLIGHT descriptor sets for both the camera UBO and the TLAS
    std::array poolSize{
        vk::DescriptorPoolSize(vk::DescriptorType::eUniformBuffer, MAX_FRAMES_IN_FLIGHT),
        vk::DescriptorPoolSize(vk::DescriptorType::eAccelerationStructureKHR, MAX_FRAMES_IN_FLIGHT),
        vk::DescriptorPoolSize(vk::DescriptorType::eStorageBuffer, MAX_FRAMES_IN_FLIGHT * 2),
        vk::DescriptorPoolSize(vk::DescriptorType::eCombinedImageSampler, MAX_FRAMES_IN_FLIGHT)};
    vk::DescriptorPoolCreateInfo poolInfo{
        .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
        .maxSets = static_cast<uint32_t>(MAX_FRAMES_IN_FLIGHT),
        .poolSizeCount = static_cast<uint32_t>(poolSize.size()),
        .pPoolSizes = poolSize.data()};
    descriptorPool = vk::raii::DescriptorPool(device, poolInfo);
}

void VulkanApp::createDescriptorSets()
{
    std::vector<vk::DescriptorSetLayout> layouts(MAX_FRAMES_IN_FLIGHT, *descriptorSetLayout);
    vk::DescriptorSetAllocateInfo allocInfo{
        .descriptorPool = *descriptorPool,
        .descriptorSetCount = static_cast<uint32_t>(layouts.size()),
        .pSetLayouts = layouts.data()};

    cameraDescriptorSets.clear();
    cameraDescriptorSets = device.allocateDescriptorSets(allocInfo);

    for (size_t i = 0; i < size_t(MAX_FRAMES_IN_FLIGHT); i++)
    {
        // Binding 0 : La Caméra
        vk::DescriptorBufferInfo bufferInfo{
            .buffer = *cameraUniformBuffers[i],
            .offset = 0,
            .range = sizeof(CameraUBO)};

        // Binding 1 : La TLAS (Acceleration Structure)
        vk::AccelerationStructureKHR rawTlas = *tlasHandles[i];
        vk::WriteDescriptorSetAccelerationStructureKHR asInfo{
            .accelerationStructureCount = 1,
            .pAccelerationStructures = &rawTlas};

        vk::DescriptorBufferInfo instanceDataInfo{
            .buffer = *instanceDataBuffers[i],
            .offset = 0,
            .range = VK_WHOLE_SIZE};

        vk::DescriptorImageInfo imageInfo{
            .sampler = *backgroundTexture.sampler,
            .imageView = *backgroundTexture.imageView,
            .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal
        };

        vk::DescriptorBufferInfo lightBufferInfo{
            .buffer = *lightBuffers[i],
            .offset = 0,
            .range = sizeof(Light) * MAX_LIGHTS
        };

        std::array descriptorWrites{
            vk::WriteDescriptorSet{
                .dstSet = *cameraDescriptorSets[i],
                .dstBinding = 0,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = vk::DescriptorType::eUniformBuffer,
                .pBufferInfo = &bufferInfo},
            vk::WriteDescriptorSet{
                .pNext = &asInfo,
                .dstSet = *cameraDescriptorSets[i],
                .dstBinding = 1,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = vk::DescriptorType::eAccelerationStructureKHR},
            vk::WriteDescriptorSet{
                .dstSet = *cameraDescriptorSets[i],
                .dstBinding = 2,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = vk::DescriptorType::eStorageBuffer,
                .pBufferInfo = &instanceDataInfo},
            vk::WriteDescriptorSet{
                .dstSet = *cameraDescriptorSets[i],
                .dstBinding = 3,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = vk::DescriptorType::eCombinedImageSampler,
                .pImageInfo = &imageInfo},
            vk::WriteDescriptorSet{
                .dstSet = *cameraDescriptorSets[i],
                .dstBinding = 4,
                .dstArrayElement = 0,
                .descriptorCount = 1,
                .descriptorType = vk::DescriptorType::eStorageBuffer,
                .pBufferInfo = &lightBufferInfo}
            };

        device.updateDescriptorSets(descriptorWrites, {});
    }
}

void VulkanApp::cleanupSwapChain()
{
    swapChainImageViews.clear();
    swapChain = nullptr;
}

void VulkanApp::recreateSwapChain()
{
    int width = 0, height = 0;
    glfwGetFramebufferSize(window, &width, &height);
    
    while (width == 0 || height == 0)
    {
        glfwGetFramebufferSize(window, &width, &height);
        glfwWaitEvents();
    }

    device.waitIdle();

    cleanupSwapChain();
    createSwapChain();
    createImageViews();
    rebuildReconstructionPipeline();
}

void VulkanApp::cleanup()
{
    if (*device) {
        device.waitIdle();
    }

    cleanupImGui();

    reconstructionBackend.reset();

    physicsEntities.clear();
    models.clear();

    physicsWorld.reset();
    PhysicsWorld::global_shutdown();

    // Release all Vulkan resources before destroying the GLFW window / X11 Display,
    // so vkDestroySwapchainKHR / vkDestroySurfaceKHR never touch a closed Display*.
    lightBuffersMapped.clear();
    lightBuffers.clear();
    lightBuffersMemory.clear();

    instanceDataBuffersMapped.clear();
    instanceDataBuffers.clear();
    instanceDataBuffersMemory.clear();

    instancesBuffersMapped.clear();
    instancesBuffers.clear();
    instancesBuffersMemory.clear();

    tlasHandles.clear();
    tlasScratchBuffers.clear();
    tlasScratchBuffersMemory.clear();
    tlasBuffers.clear();
    tlasBuffersMemory.clear();

    inFlightFences.clear();
    renderFinishedSemaphores.clear();
    presentCompleteSemaphores.clear();

    cameraDescriptorSets.clear();
    descriptorPool = nullptr;
    cameraUniformBuffersMapped.clear();
    cameraUniformBuffers.clear();
    cameraUniformBuffersMemory.clear();

    backgroundTexture.cleanup();

    reflectionDescriptorSet = nullptr;
    reflectionPipeline = nullptr;
    reflectionPipelineLayout = nullptr;
    reflectionDescriptorSetLayout = nullptr;
    reflectionDescriptorPool = nullptr;

    giDescriptorSet = nullptr;
    giPipeline = nullptr;
    giPipelineLayout = nullptr;
    giDescriptorSetLayout = nullptr;
    giDescriptorPool = nullptr;

    transmissiveDescriptorSet = nullptr;
    transmissivePipeline = nullptr;
    transmissivePipelineLayout = nullptr;
    transmissiveDescriptorSetLayout = nullptr;
    transmissiveDescriptorPool = nullptr;
    transmissiveBgSampler = nullptr;

    tonemapDescriptorSets.clear();
    tonemapPipeline = nullptr;
    tonemapPipelineLayout = nullptr;
    tonemapDescriptorSetLayout = nullptr;
    tonemapDescriptorPool = nullptr;
    tonemapSampler = nullptr;

    blurMipsDescriptorSets.clear();
    blurMipsPipeline = nullptr;
    blurMipsPipelineLayout = nullptr;
    blurMipsDescriptorSetLayout = nullptr;
    blurMipsDescriptorPool = nullptr;
    blurMipsSampler = nullptr;

    renderTargets.reset();

    skinMgr.reset();
    textureManager.cleanup();

    commandBuffers.clear();
    commandPool = nullptr;

    backgroundPipeline = nullptr;
    graphicsPipeline = nullptr;
    pipelineLayout = nullptr;
    descriptorSetLayout = nullptr;

    swapChainImageViews.clear();
    swapChainImages.clear();
    swapChain = nullptr;

    surface = nullptr;
    graphicsQueue = nullptr;
    device = nullptr;
    physicalDevice = nullptr;
    debugMessenger = nullptr;
    instance = nullptr;

    if (window) {
        glfwDestroyWindow(window);
        window = nullptr;
    }
    glfwTerminate();
}

void VulkanApp::generateMipmaps(
    vk::raii::CommandBuffer &commandBuffer,
    vk::raii::Image &image,
    vk::Format imageFormat,
    int32_t texWidth,
    int32_t texHeight,
    uint32_t mipLevels)
{
    vk::FormatProperties formatProperties = physicalDevice.getFormatProperties(imageFormat);

    if (!(formatProperties.optimalTilingFeatures & vk::FormatFeatureFlagBits::eSampledImageFilterLinear))
    {
        throw std::runtime_error("texture image format does not support linear blitting!");
    }

    vk::ImageMemoryBarrier barrier = {
        .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
        .dstAccessMask = vk::AccessFlagBits::eTransferRead,
        .oldLayout = vk::ImageLayout::eTransferDstOptimal,
        .newLayout = vk::ImageLayout::eTransferSrcOptimal,
        .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
        .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
        .image = image,
        .subresourceRange = {
            .aspectMask = vk::ImageAspectFlagBits::eColor,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1}};

    int32_t mipWidth = texWidth;
    int32_t mipHeight = texHeight;

    for (uint32_t i = 1; i < mipLevels; i++)
    {
        barrier.subresourceRange.baseMipLevel = i - 1;
        barrier.oldLayout = vk::ImageLayout::eTransferDstOptimal;
        barrier.newLayout = vk::ImageLayout::eTransferSrcOptimal;
        barrier.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
        barrier.dstAccessMask = vk::AccessFlagBits::eTransferRead;

        commandBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eTransfer, {}, {}, {}, barrier);

        vk::ImageBlit blit = {
            .srcSubresource = {.aspectMask = vk::ImageAspectFlagBits::eColor, .mipLevel = i - 1, .layerCount = 1},
            .srcOffsets = std::array<vk::Offset3D, 2>({{}, {mipWidth, mipHeight, 1}}),
            .dstSubresource = {.aspectMask = vk::ImageAspectFlagBits::eColor, .mipLevel = i, .layerCount = 1},
            .dstOffsets = std::array<vk::Offset3D, 2>({{}, {1 < mipWidth ? mipWidth / 2 : 1, 1 < mipHeight ? mipHeight / 2 : 1, 1}})};

        commandBuffer.blitImage(image, vk::ImageLayout::eTransferSrcOptimal, image, vk::ImageLayout::eTransferDstOptimal, blit, vk::Filter::eLinear);

        barrier.oldLayout = vk::ImageLayout::eTransferSrcOptimal;
        barrier.newLayout = vk::ImageLayout::eShaderReadOnlyOptimal;
        barrier.srcAccessMask = vk::AccessFlagBits::eTransferRead;
        barrier.dstAccessMask = vk::AccessFlagBits::eShaderRead;

        commandBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eFragmentShader, {}, {}, {}, barrier);

        if (1 < mipWidth)
        {
            mipWidth /= 2;
        }
        if (1 < mipHeight)
        {
            mipHeight /= 2;
        }
    }

    barrier.subresourceRange.baseMipLevel = mipLevels - 1;
    barrier.oldLayout = vk::ImageLayout::eTransferDstOptimal;
    barrier.newLayout = vk::ImageLayout::eShaderReadOnlyOptimal;
    barrier.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
    barrier.dstAccessMask = vk::AccessFlagBits::eShaderRead;

    commandBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eFragmentShader, {}, {}, {}, barrier);
}

// Le backend GLFW d'ImGui appelle glfwGetX11Display() pour détecter Wayland.
// Quand GLFW est compilé en Wayland seul (-Dglfw:display-api=wayland), ce symbole
// n'existe pas : on fournit un stub "weak" qui renvoie NULL. Si GLFW est compilé
// avec X11, la vraie définition (strong) prend le dessus automatiquement.
extern "C" __attribute__((weak)) void* glfwGetX11Display(void) { return nullptr; }

void VulkanApp::initImGui()
{
    std::vector<vk::DescriptorPoolSize> poolSizes = {
        { vk::DescriptorType::eCombinedImageSampler, 1000 },
        { vk::DescriptorType::eSampledImage, 1000 },
        { vk::DescriptorType::eStorageImage, 1000 },
        { vk::DescriptorType::eUniformBuffer, 1000 },
        { vk::DescriptorType::eStorageBuffer, 1000 }
    };

    vk::DescriptorPoolCreateInfo poolInfo{
        .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
        .maxSets = 1000 * static_cast<uint32_t>(poolSizes.size()),
        .poolSizeCount = static_cast<uint32_t>(poolSizes.size()),
        .pPoolSizes = poolSizes.data()
    };

    imguiDescriptorPool = vk::raii::DescriptorPool(device, poolInfo);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO(); (void)io;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;

    ImGui::StyleColorsDark();

    ImGui_ImplGlfw_InitForVulkan(window, true);

    VkFormat colorFormat = static_cast<VkFormat>(swapChainSurfaceFormat.format);

    VkPipelineRenderingCreateInfoKHR pipelineRenderingCreateInfo = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR,
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = &colorFormat
    };

    ImGui_ImplVulkan_InitInfo init_info = {};
    init_info.Instance = *instance;
    init_info.PhysicalDevice = *physicalDevice;
    init_info.Device = *device;
    init_info.QueueFamily = queueIndex;
    init_info.Queue = *graphicsQueue;
    init_info.PipelineCache = VK_NULL_HANDLE;
    init_info.DescriptorPool = *imguiDescriptorPool;
    init_info.MinImageCount = static_cast<uint32_t>(swapChainImages.size());
    init_info.ImageCount = static_cast<uint32_t>(swapChainImages.size());
    
    // Configuration du Dynamic Rendering sous PipelineInfoMain (ImGui 1.92+)
    init_info.UseDynamicRendering = true;
    init_info.PipelineInfoMain.PipelineRenderingCreateInfo = pipelineRenderingCreateInfo;
    init_info.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;

    ImGui_ImplVulkan_Init(&init_info);
}

void VulkanApp::cleanupImGui()
{
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    imguiDescriptorPool = nullptr;
}

static void applyCustomTheme(int themeIndex) {
    if (themeIndex == 0) {
        ImGui::StyleColorsDark();
    } else if (themeIndex == 1) {
        ImGui::StyleColorsLight();
    } else if (themeIndex == 2) {
        ImGui::StyleColorsClassic();
    } else if (themeIndex == 3) {
        ImGuiStyle& style = ImGui::GetStyle();
        ImVec4* colors = style.Colors;
        colors[ImGuiCol_Text]                  = ImVec4(1.00f, 1.00f, 1.00f, 1.00f);
        colors[ImGuiCol_TextDisabled]          = ImVec4(0.50f, 0.50f, 0.50f, 1.00f);
        colors[ImGuiCol_WindowBg]              = ImVec4(0.10f, 0.10f, 0.14f, 0.94f);
        colors[ImGuiCol_ChildBg]               = ImVec4(0.00f, 0.00f, 0.00f, 0.00f);
        colors[ImGuiCol_PopupBg]               = ImVec4(0.14f, 0.14f, 0.19f, 0.94f);
        colors[ImGuiCol_Border]                = ImVec4(0.30f, 0.25f, 0.45f, 0.60f);
        colors[ImGuiCol_FrameBg]               = ImVec4(0.18f, 0.17f, 0.26f, 0.60f);
        colors[ImGuiCol_FrameBgHovered]        = ImVec4(0.28f, 0.25f, 0.42f, 0.50f);
        colors[ImGuiCol_FrameBgActive]         = ImVec4(0.38f, 0.32f, 0.55f, 0.70f);
        colors[ImGuiCol_TitleBg]               = ImVec4(0.08f, 0.07f, 0.14f, 1.00f);
        colors[ImGuiCol_TitleBgActive]         = ImVec4(0.22f, 0.18f, 0.40f, 1.00f);
        colors[ImGuiCol_TitleBgCollapsed]      = ImVec4(0.00f, 0.00f, 0.00f, 0.50f);
        colors[ImGuiCol_CheckMark]             = ImVec4(0.90f, 0.70f, 0.20f, 1.00f);
        colors[ImGuiCol_SliderGrab]            = ImVec4(0.90f, 0.70f, 0.20f, 1.00f);
        colors[ImGuiCol_SliderGrabActive]      = ImVec4(1.00f, 0.80f, 0.30f, 1.00f);
        colors[ImGuiCol_Button]                = ImVec4(0.24f, 0.20f, 0.40f, 0.85f);
        colors[ImGuiCol_ButtonHovered]         = ImVec4(0.36f, 0.30f, 0.58f, 1.00f);
        colors[ImGuiCol_ButtonActive]          = ImVec4(0.48f, 0.40f, 0.72f, 1.00f);
        colors[ImGuiCol_Header]                = ImVec4(0.24f, 0.20f, 0.40f, 0.75f);
        colors[ImGuiCol_HeaderHovered]         = ImVec4(0.36f, 0.30f, 0.58f, 0.85f);
        colors[ImGuiCol_HeaderActive]          = ImVec4(0.48f, 0.40f, 0.72f, 1.00f);
        colors[ImGuiCol_Tab]                   = ImVec4(0.18f, 0.15f, 0.28f, 0.85f);
        colors[ImGuiCol_TabHovered]            = ImVec4(0.36f, 0.30f, 0.58f, 0.85f);
        colors[ImGuiCol_TabActive]             = ImVec4(0.30f, 0.24f, 0.50f, 1.00f);
    }
}

void applyPreset(QualityPreset preset) {
    GraphicsSettings settings;

    switch (preset) {
        case QualityPreset::Low:
            settings.preset = QualityPreset::Low;
            settings.reflectionRoughnessCutoff = 0.35;
            settings.giMaxDistance = 15.0f;
            settings.maxLocalLights = 3;
            settings.fullResReflections = false;
            break;
        case QualityPreset::Medium:
            settings.preset = QualityPreset::Medium;
            settings.reflectionRoughnessCutoff = 0.55;
            settings.giMaxDistance = 30.0f;
            settings.maxLocalLights = 4;
            settings.fullResReflections = false;
            break;
        case QualityPreset::High:
            settings.preset = QualityPreset::High;
            settings.reflectionRoughnessCutoff = 0.72;
            settings.giMaxDistance = 50.0f;
            settings.maxLocalLights = 8;
            settings.fullResReflections = true;
            break;
        case QualityPreset::Ultra:
            settings.preset = QualityPreset::Ultra;
            settings.reflectionRoughnessCutoff = 0.90;
            settings.giMaxDistance = 80.0f;
            settings.maxLocalLights = 10;
            settings.fullResReflections = true;
            break;
        case QualityPreset::Custom:
            // Appliquer les paramètres personnalisés
            break;
    }
}

void VulkanApp::renderUI()
{
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    // Historique FPS
    fpsHistory[fpsHistoryOffset] = ImGui::GetIO().Framerate;
    fpsHistoryOffset = (fpsHistoryOffset + 1) % 1000;

    // Masquer le panneau de paramètres lorsque l'on est en jeu (uiMode == false)
    if (!uiMode) {
        ImGui::Render();
        return;
    }

    // Positionnement et dimensionnement à 3/4 de la fenêtre (75% width & height)
    ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImVec2 workPos = viewport->WorkPos;
    ImVec2 workSize = viewport->WorkSize;

    float winWidth = workSize.x * 0.75f;
    float winHeight = workSize.y * 0.75f;
    float posX = workPos.x + (workSize.x - winWidth) * 0.5f;
    float posY = workPos.y + (workSize.y - winHeight) * 0.5f;

    ImGui::SetNextWindowPos(ImVec2(posX, posY), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(winWidth, winHeight), ImGuiCond_Always);

    ImGuiWindowFlags windowFlags = ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse;

    if (ImGui::Begin("Paramètres - Moteur Vulkan", nullptr, windowFlags)) {
        // En-tête : Information et bouton pour fermer le menu
        ImGui::TextColored(ImVec4(0.4f, 0.8f, 1.0f, 1.0f), "Panneau de Réglages");
        ImGui::SameLine(ImGui::GetWindowWidth() - 200);
        if (ImGui::Button("Fermer les Réglages (TAB)", ImVec2(180, 0))) {
            uiMode = false;
            glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
        }
        ImGui::Separator();

        if (ImGui::BeginTabBar("ControlTabs", ImGuiTabBarFlags_None)) {

            // TAB 1: GRAPHISMES & SHADERS
            if (ImGui::BeginTabItem("Graphismes")) {
                const char* modes[] = {
                    "Modulaire (AMD FFX + NVIDIA NRD)",
                    "NVIDIA DLSS",
                    "AMD FSR 3",
                    "AMD FSR 4 (Windows)"
                };
                int currentMode = static_cast<int>(pendingReconstructionMode);
                if (currentMode < 0 || currentMode >= IM_ARRAYSIZE(modes)) {
                    currentMode = 0;
                }
                auto modeAvailable = [this](int mode) {
                    switch (static_cast<ReconstructionMode>(mode)) {
                        case ReconstructionMode::Modular:
                            return true;
                        case ReconstructionMode::DlssRR:
#ifdef ENABLE_DLSS
                            return dlssSupported;
#else
                            return false;
#endif
                        case ReconstructionMode::Fsr3:
#ifdef ENABLE_FSR3
                            return true;
#else
                            return false;
#endif
                        case ReconstructionMode::Fsr4:
#ifdef ENABLE_FSR4
                            return true;
#else
                            return false;
#endif
                    }
                    return false;
                };

                if (ImGui::BeginCombo("Backend de reconstruction", modes[currentMode])) {
                    for (int i = 0; i < IM_ARRAYSIZE(modes); ++i) {
                        const bool available = modeAvailable(i);
                        if (!available) ImGui::BeginDisabled();
                        if (ImGui::Selectable(modes[i], currentMode == i)) {
                            pendingReconstructionMode = static_cast<ReconstructionMode>(i);
                            reconstructionRebuildPending = true;
                        }
                        if (currentMode == i) ImGui::SetItemDefaultFocus();
                        if (!available) ImGui::EndDisabled();
                    }
                    ImGui::EndCombo();
                }

                const char* activeBackendName = "aucun";
                if (reconstructionBackend) {
                    if (reconstructionBackend->isAvailable()) {
                        activeBackendName = reconstructionBackend->getName();
                    }
#ifdef ENABLE_FSR
                    else if (dynamic_cast<FsrBackend*>(reconstructionBackend.get())) {
                        activeBackendName = "Modulaire (secours, sans FSR)";
                    }
#endif
                }
                ImGui::Text("Backend demande : %s", modes[static_cast<int>(activeReconstructionMode)]);
                ImGui::Text("Backend actif : %s", activeBackendName);
                if (pendingReconstructionMode != activeReconstructionMode) {
                    ImGui::TextDisabled("Changement demande, application a la prochaine frame");
                }
                if (!dlssSupported) {
                    ImGui::TextDisabled("DLSS indisponible sur ce GPU/driver");
                }
#if !defined(ENABLE_FSR3)
                ImGui::TextDisabled("FSR 3 non compile : SDK AMD 1.1.4 requis");
#endif
#if !defined(ENABLE_FSR4)
#ifdef _WIN32
                ImGui::TextDisabled("FSR 4 non compile : SDK et DLL AMD signees requis");
#else
                ImGui::TextDisabled("FSR 4 : Windows uniquement, avec les DLL AMD signees");
#endif
#endif
                if (!reconstructionLastError.empty()) {
                    ImGui::TextWrapped("Dernier echec du backend demande : %s", reconstructionLastError.c_str());
                }

                if (reconstructionBackend) {
                    reconstructionBackend->renderDebugUI();
#ifdef ENABLE_DLSS
                    if (auto* dlss = dynamic_cast<DlssRRBackend*>(reconstructionBackend.get())) {
                        if (dlss->consumeConfigChanged()) {
                            pendingDlssQuality = dlss->getQualityMode();
                            pendingDlssPreset = dlss->getModelPreset();
                            reconstructionRebuildPending = true;
                        }
                    }
#endif
#ifdef ENABLE_FSR
                    if (auto* fsr = dynamic_cast<FsrBackend*>(reconstructionBackend.get())) {
                        if (fsr->consumeConfigChanged()) {
                            pendingFsrQuality = fsr->getQualityMode();
                            reconstructionRebuildPending = true;
                        }
                    }
#endif
                }

                ImGui::Separator();
                ImGui::TextColored(ImVec4(0.8f, 0.8f, 0.8f, 1.0f), "--- Paramètres de Résolution & Rendu ---");

                bool fullscreenUi = isFullscreen;
                if (ImGui::Checkbox("Plein écran (F11)", &fullscreenUi)) {
                    setFullscreen(fullscreenUi);
                }

                // Sélecteur de résolution interne pour le mode Modulaire (permet ex. 1080p en plein écran 4K)
                const bool temporalSelected = pendingReconstructionMode != ReconstructionMode::Modular;
                uint32_t maxSelectableHeight = swapChainExtent.height;
                uint32_t refAspectW = swapChainExtent.width;
                uint32_t refAspectH = swapChainExtent.height;
                if (GLFWmonitor *monitor = glfwGetPrimaryMonitor()) {
                    if (const GLFWvidmode *vidMode = glfwGetVideoMode(monitor)) {
                        if (static_cast<uint32_t>(vidMode->height) > maxSelectableHeight) {
                            maxSelectableHeight = static_cast<uint32_t>(vidMode->height);
                            if (!isFullscreen) {
                                refAspectW = static_cast<uint32_t>(vidMode->width);
                                refAspectH = static_cast<uint32_t>(vidMode->height);
                            }
                        }
                    }
                }

                static constexpr std::array<uint32_t, 6> kStandardHeights = {2160u, 1440u, 1080u, 900u, 720u, 540u};
                std::vector<uint32_t> heightChoices;
                std::vector<std::string> heightLabels;
                heightChoices.push_back(0u);
                heightLabels.push_back("Natif (" + std::to_string(swapChainExtent.width) + "x" + std::to_string(swapChainExtent.height) + ")");

                const double refAspect = (refAspectH > 0) ? (static_cast<double>(refAspectW) / static_cast<double>(refAspectH)) : (16.0 / 9.0);
                for (uint32_t h : kStandardHeights) {
                    if (h < maxSelectableHeight) {
                        uint32_t approxW = std::max(2u, static_cast<uint32_t>(std::lround(static_cast<double>(h) * refAspect)) & ~1u);
                        heightChoices.push_back(h);
                        std::string label = std::to_string(h) + "p (" + std::to_string(approxW) + "x" + std::to_string(h) + ")";
                        if (h >= swapChainExtent.height) {
                            label += " [plein écran]";
                        }
                        heightLabels.push_back(std::move(label));
                    }
                }

                int selectedIdx = 0;
                for (size_t i = 0; i < heightChoices.size(); ++i) {
                    if (heightChoices[i] == graphicsSettings.targetRenderHeight) {
                        selectedIdx = static_cast<int>(i);
                        break;
                    }
                }

                if (temporalSelected) ImGui::BeginDisabled();
                if (ImGui::BeginCombo("Résolution de rendu", heightLabels[selectedIdx].c_str())) {
                    for (size_t i = 0; i < heightChoices.size(); ++i) {
                        const bool isSelected = (static_cast<int>(i) == selectedIdx);
                        if (ImGui::Selectable(heightLabels[i].c_str(), isSelected)) {
                            graphicsSettings.targetRenderHeight = heightChoices[i];
                            reconstructionRebuildPending = true;
                        }
                        if (isSelected) {
                            ImGui::SetItemDefaultFocus();
                        }
                    }
                    ImGui::EndCombo();
                }
                if (temporalSelected) {
                    ImGui::EndDisabled();
                    ImGui::TextDisabled("(En mode DLSS/FSR, la résolution de rendu est gérée par le mode qualité)");
                }

                const float renderScalePct = (renderTargets.displayExtent.height > 0)
                    ? (100.0f * static_cast<float>(renderTargets.renderExtent.height) / static_cast<float>(renderTargets.displayExtent.height))
                    : 100.0f;
                ImGui::Text("Résolution Rendu : %u x %u px (%.0f%%)",
                            renderTargets.renderExtent.width,
                            renderTargets.renderExtent.height,
                            renderScalePct);
                ImGui::Text("Résolution Affichage : %u x %u px",
                            renderTargets.displayExtent.width,
                            renderTargets.displayExtent.height);
                if (!useTemporalUpscaling() &&
                    (renderTargets.renderExtent.width < renderTargets.displayExtent.width ||
                     renderTargets.renderExtent.height < renderTargets.displayExtent.height)) {
                    ImGui::TextColored(ImVec4(0.4f, 0.9f, 0.5f, 1.0f), "Upscaling spatial actif : Catmull-Rom 5-taps");
                } else if (useFsrBackend()) {
                    ImGui::TextColored(ImVec4(0.4f, 0.9f, 0.5f, 1.0f), "Upscaling temporel FSR actif : sortie a la resolution d'affichage");
                }

                ImGui::Separator();
                ImGui::TextColored(ImVec4(0.8f, 0.8f, 0.8f, 1.0f), "--- Fréquence d'Affichage ---");
                ImGui::Text("Taux de rafraîchissement (FPS) : %.1f", ImGui::GetIO().Framerate);
                ImGui::Text("Temps d'affichage (Frametime) : %.3f ms", 1000.0f / ImGui::GetIO().Framerate);
                ImGui::PlotLines("Historique FPS", fpsHistory, 1000, fpsHistoryOffset, nullptr, 0.0f, 90.0f, ImVec2(0, 70));
                
                ImGui::Separator();
                ImGui::Text("Résolution Swapchain : %u x %u px", swapChainExtent.width, swapChainExtent.height);
                ImGui::Text("Modèles 3D chargés : %zu", models.size());
            

                ImGui::EndTabItem();
            }

            // TAB 2: SOLEIL & CIEL
            if (ImGui::BeginTabItem("Soleil & Ciel")) {
                ImGui::TextColored(ImVec4(1.0f, 0.9f, 0.4f, 1.0f), "--- Simulation du Soleil ---");

                float h = static_cast<float>(logicEngine->hourUTC);
                if (ImGui::SliderFloat("Heure (UTC)", &h, 0.0f, 23.99f, "%.2f h")) {
                    logicEngine->hourUTC = static_cast<double>(h);
                }

                ImGui::Checkbox("Cycle Jour / Nuit automatique", &logicEngine->autoTimeCycle);
                if (logicEngine->autoTimeCycle) {
                    ImGui::SliderFloat("Vitesse du cycle", &logicEngine->timeCycleSpeed, 0.1f, 10.0f, "x%.1f");
                }

                ImGui::Separator();
                ImGui::TextColored(ImVec4(0.8f, 0.8f, 0.8f, 1.0f), "--- Date Calendrière ---");
                ImGui::InputInt("Jour", &logicEngine->day);
                logicEngine->day = std::clamp(logicEngine->day, 1, 31);

                ImGui::InputInt("Mois", &logicEngine->month);
                logicEngine->month = std::clamp(logicEngine->month, 1, 12);

                ImGui::InputInt("Année", &logicEngine->year);
                logicEngine->year = std::clamp(logicEngine->year, 1900, 2100);

                ImGui::Separator();
                ImGui::TextColored(ImVec4(0.8f, 0.8f, 0.8f, 1.0f), "--- Position Géographique ---");
                float lat = static_cast<float>(logicEngine->latitude);
                if (ImGui::SliderFloat("Latitude (°)", &lat, -90.0f, 90.0f, "%.2f°")) {
                    logicEngine->latitude = static_cast<double>(lat);
                }
                float lon = static_cast<float>(logicEngine->longitude);
                if (ImGui::SliderFloat("Longitude (°)", &lon, -180.0f, 180.0f, "%.2f°")) {
                    logicEngine->longitude = static_cast<double>(lon);
                }

                ImGui::Text("Villes prédéfinies :");
                if (ImGui::Button("Paris")) { logicEngine->latitude = 48.8566; logicEngine->longitude = 2.3522; }
                ImGui::SameLine();
                if (ImGui::Button("Tokyo")) { logicEngine->latitude = 35.6762; logicEngine->longitude = 139.6503; }
                ImGui::SameLine();
                if (ImGui::Button("New York")) { logicEngine->latitude = 40.7128; logicEngine->longitude = -74.0060; }
                ImGui::SameLine();
                if (ImGui::Button("Équateur")) { logicEngine->latitude = 0.0; logicEngine->longitude = 0.0; }

                ImGui::Separator();
                glm::vec3 sunDir = SunCalc::calculateSunDirection(
                    logicEngine->year, logicEngine->month, logicEngine->day,
                    logicEngine->hourUTC, logicEngine->latitude, logicEngine->longitude);
                ImGui::Text("Direction du Soleil : (%.2f, %.2f, %.2f)", sunDir.x, sunDir.y, sunDir.z);
                float elevationDeg = std::asin(std::clamp(sunDir.y, -1.0f, 1.0f)) * (180.0f / 3.14159265f);
                ImGui::Text("Élévation du Soleil : %.1f° (%s)", elevationDeg, elevationDeg > 0.0f ? "Jour" : "Nuit");

                ImGui::EndTabItem();
            }

            // TAB 4: THÈME & INTERFACE
            if (ImGui::BeginTabItem("Interface UI")) {
                ImGui::TextColored(ImVec4(0.9f, 0.9f, 0.9f, 1.0f), "--- Style Visuel Dear ImGui ---");
                
                const char* themes[] = { "Sombre (Dark)", "Clair (Light)", "Classique (Classic)", "Moderne Violet/Or" };
                if (ImGui::Combo("Thème de l'UI", &currentThemeIndex, themes, IM_ARRAYSIZE(themes))) {
                    applyCustomTheme(currentThemeIndex);
                }

                ImGui::Separator();
                ImGui::SliderFloat("Opacité de la Fenêtre (Alpha)", &ImGui::GetStyle().Alpha, 0.2f, 1.0f, "%.2f");
                ImGui::SliderFloat("Arrondi des Coins (Rounding)", &ImGui::GetStyle().WindowRounding, 0.0f, 12.0f, "%.1f px");

                ImGui::EndTabItem();
            }

            ImGui::EndTabBar();
        }
    }
    ImGui::End();

    ImGui::Render();
}
