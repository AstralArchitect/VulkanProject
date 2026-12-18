#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef ENABLE_FSR3
#include "fsr3_compat.h"
#endif

#include "fsr_backend.hh"

#include <glm/gtc/type_ptr.hpp>

#include "imgui.h"
#include "modular_denoiser_backend.hh"
#include "vulkan_utils.hpp"

#ifdef ENABLE_FSR3
#include <FidelityFX/host/ffx_fsr3upscaler.h>
#include <FidelityFX/host/backends/vk/ffx_vk.h>
#endif

#ifdef ENABLE_FSR4
#include "fsr4_backend.hh"
#endif

#ifdef ENABLE_FSR3
// The upscaler-only SDK build does not include the frame-interpolation
// swapchain, but ffx_vk.cpp still publishes its callback in FfxInterface.
extern "C" FFX_API FfxErrorCode ffxSetFrameGenerationConfigToSwapchainVK(FfxFrameGenerationConfig const*)
{
    return FFX_ERROR_INVALID_ARGUMENT;
}
#endif

namespace {

constexpr vk::ImageUsageFlags kFsrImageUsage =
    vk::ImageUsageFlagBits::eStorage |
    vk::ImageUsageFlagBits::eSampled |
    vk::ImageUsageFlagBits::eTransferSrc |
    vk::ImageUsageFlagBits::eTransferDst;

float qualityRatio(FsrQualityMode quality)
{
    switch (quality) {
        case FsrQualityMode::NativeAA: return 1.0f;
        case FsrQualityMode::Quality: return 1.5f;
        case FsrQualityMode::Balanced: return 1.7f;
        case FsrQualityMode::Performance: return 2.0f;
        case FsrQualityMode::UltraPerformance: return 3.0f;
    }
    return 1.5f;
}

const char* qualityName(FsrQualityMode quality)
{
    switch (quality) {
        case FsrQualityMode::NativeAA: return "Native AA";
        case FsrQualityMode::Quality: return "Quality";
        case FsrQualityMode::Balanced: return "Balanced";
        case FsrQualityMode::Performance: return "Performance";
        case FsrQualityMode::UltraPerformance: return "Ultra Performance";
    }
    return "Quality";
}

vk::Extent2D extentForQuality(vk::Extent2D displayExtent, FsrQualityMode quality)
{
    const float ratio = qualityRatio(quality);
    const uint32_t width = std::max(1u, static_cast<uint32_t>(displayExtent.width / ratio));
    const uint32_t height = std::max(1u, static_cast<uint32_t>(displayExtent.height / ratio));
    return {
        .width = std::min(width, displayExtent.width),
        .height = std::min(height, displayExtent.height),
    };
}

struct PreparePushConstants {
    uint32_t width;
    uint32_t height;
};

#ifdef ENABLE_FSR3
FfxFsr3UpscalerQualityMode toFsr3Quality(FsrQualityMode quality)
{
    switch (quality) {
        case FsrQualityMode::NativeAA: return FFX_FSR3UPSCALER_QUALITY_MODE_NATIVEAA;
        case FsrQualityMode::Quality: return FFX_FSR3UPSCALER_QUALITY_MODE_QUALITY;
        case FsrQualityMode::Balanced: return FFX_FSR3UPSCALER_QUALITY_MODE_BALANCED;
        case FsrQualityMode::Performance: return FFX_FSR3UPSCALER_QUALITY_MODE_PERFORMANCE;
        case FsrQualityMode::UltraPerformance: return FFX_FSR3UPSCALER_QUALITY_MODE_ULTRA_PERFORMANCE;
    }
    return FFX_FSR3UPSCALER_QUALITY_MODE_QUALITY;
}

vk::Format toVkFormat(FfxSurfaceFormat format)
{
    switch (format) {
        case FFX_SURFACE_FORMAT_R32_FLOAT: return vk::Format::eR32Sfloat;
        case FFX_SURFACE_FORMAT_R32_UINT: return vk::Format::eR32Uint;
        case FFX_SURFACE_FORMAT_R16G16_FLOAT: return vk::Format::eR16G16Sfloat;
        case FFX_SURFACE_FORMAT_R16G16B16A16_FLOAT: return vk::Format::eR16G16B16A16Sfloat;
        case FFX_SURFACE_FORMAT_R8_UNORM: return vk::Format::eR8Unorm;
        case FFX_SURFACE_FORMAT_R8G8B8A8_UNORM: return vk::Format::eR8G8B8A8Unorm;
        default: throw std::runtime_error("Unsupported FSR shared-resource format");
    }
}

void fsrMessage(FfxMsgType type, const wchar_t* message)
{
    std::wstring_convert<std::codecvt_utf8<wchar_t>, wchar_t> converter;
    const std::string text = converter.to_bytes(message ? message : L"");
    std::cerr << "[FSR 3] " << (type == FFX_MESSAGE_TYPE_ERROR ? "error: " : "warning: ") << text << std::endl;
}

VkImageCreateInfo imageCreateInfo(const TrackedImage& image, VkImageUsageFlags usage)
{
    VkImageCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    createInfo.imageType = VK_IMAGE_TYPE_2D;
    createInfo.format = static_cast<VkFormat>(image.format);
    createInfo.extent = {image.extent.width, image.extent.height, 1};
    createInfo.mipLevels = image.mipLevels;
    createInfo.arrayLayers = 1;
    createInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    createInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    createInfo.usage = usage;
    createInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    createInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    return createInfo;
}

vk::ImageUsageFlags imageUsageForDescription(const FfxResourceDescription& resource)
{
    vk::ImageUsageFlags usage = kFsrImageUsage;
    if ((resource.usage & FFX_RESOURCE_USAGE_RENDERTARGET) != 0) {
        usage |= vk::ImageUsageFlagBits::eColorAttachment;
    }
    if ((resource.usage & FFX_RESOURCE_USAGE_DEPTHTARGET) != 0) {
        usage |= vk::ImageUsageFlagBits::eDepthStencilAttachment;
    }
    return usage;
}
#endif

} // namespace

struct FsrBackend::Impl {
    Impl(
        vk::raii::Device& device,
        vk::raii::PhysicalDevice& physicalDevice,
        vk::raii::CommandPool& commandPool,
        vk::raii::Queue& graphicsQueue,
        FsrVersion version,
        FsrQualityMode quality);
    ~Impl();

    void resize(
        vk::Extent2D renderExtent,
        vk::Extent2D displayExtent,
        const RenderTargets& rt,
        uint32_t swapchainImageCount,
        FsrQualityMode quality);
    void destroyContext();
    void createPrepareResources(uint32_t swapchainImageCount);
    void updatePrepareDescriptor(uint32_t imageIndex, const RenderTargets& rt);
    void prepareInputs(vk::raii::CommandBuffer& cmd, const FrameContext& ctx, RenderTargets& rt);
    void postTransmissivePass(vk::raii::CommandBuffer& cmd, const FrameContext& ctx, RenderTargets& rt);
    bool getJitterOffset(vk::Extent2D renderExtent, vk::Extent2D displayExtent, uint32_t frameCounter, glm::vec2& offset) const;
    vk::Extent2D optimalRenderExtent(vk::Extent2D displayExtent, FsrQualityMode quality) const;
    std::string runtimeVersion() const;

    vk::raii::Device* device = nullptr;
    vk::raii::PhysicalDevice* physicalDevice = nullptr;
    vk::raii::CommandPool* commandPool = nullptr;
    vk::raii::Queue* graphicsQueue = nullptr;
    FsrVersion version;
    FsrQualityMode quality;
    bool available = false;
    bool needReset = true;
    bool sharpening = true;
    float sharpness = 0.35f;
    vk::Extent2D renderExtent{0, 0};
    vk::Extent2D displayExtent{0, 0};

    TrackedImage output;
    TrackedImage fsrDepth;
    TrackedImage fsrMotionVectors;

    vk::raii::DescriptorPool preparePool = nullptr;
    vk::raii::DescriptorSetLayout prepareLayout = nullptr;
    vk::raii::PipelineLayout preparePipelineLayout = nullptr;
    vk::raii::Pipeline preparePipeline = nullptr;
    std::vector<vk::raii::DescriptorSet> prepareSets;

#ifdef ENABLE_FSR3
    FfxFsr3UpscalerContext context{};
    bool contextCreated = false;
    FfxInterface backendInterface{};
    VkDeviceContext deviceContext{};
    std::vector<std::max_align_t> scratchStorage;
    FfxFsr3UpscalerSharedResourceDescriptions sharedDescriptions{};
    TrackedImage dilatedDepth;
    TrackedImage dilatedMotionVectors;
    TrackedImage reconstructedPrevNearestDepth;

    void createFsr3Context();
    void dispatchFsr3(vk::raii::CommandBuffer& cmd, const FrameContext& ctx, RenderTargets& rt);
    FfxResource wrapImage(
        const TrackedImage& image,
        VkImageUsageFlags usage,
        FfxResourceStates state,
        const wchar_t* name,
        FfxResourceUsage additionalUsage = FFX_RESOURCE_USAGE_READ_ONLY) const;
    void createSharedImage(TrackedImage& image, const FfxCreateResourceDescription& description);
#endif

#ifdef ENABLE_FSR4
    Fsr4State* fsr4State = nullptr;
#endif

    // Declared last so the modular backend is released before the Vulkan
    // resources it references when this implementation is destroyed.
    std::unique_ptr<ModularDenoiserBackend> composition;
};

FsrBackend::Impl::Impl(
    vk::raii::Device& device,
    vk::raii::PhysicalDevice& physicalDevice,
    vk::raii::CommandPool& commandPool,
    vk::raii::Queue& graphicsQueue,
    FsrVersion version,
    FsrQualityMode quality)
    : device(&device),
      physicalDevice(&physicalDevice),
      commandPool(&commandPool),
      graphicsQueue(&graphicsQueue),
      version(version),
      quality(quality),
      composition(std::make_unique<ModularDenoiserBackend>(device, physicalDevice, commandPool, graphicsQueue))
{
#if !defined(ENABLE_FSR3)
    if (version == FsrVersion::FSR3) {
        throw std::runtime_error("FSR 3 support was not compiled (enable_fsr and the AMD 1.1.4 SDK are required)");
    }
#endif
#if !defined(ENABLE_FSR4)
    if (version == FsrVersion::FSR4) {
        throw std::runtime_error("FSR 4 is available only in the Windows build with the signed AMD Vulkan provider");
    }
#endif
}

FsrBackend::Impl::~Impl()
{
    if (device && **device) {
        device->waitIdle();
    }
    destroyContext();
    composition.reset();
}

void FsrBackend::Impl::destroyContext()
{
    available = false;
#ifdef ENABLE_FSR3
    if (version == FsrVersion::FSR3 && contextCreated) {
        ffxFsr3UpscalerContextDestroy(&context);
        contextCreated = false;
    }
#endif
#ifdef ENABLE_FSR4
    if (version == FsrVersion::FSR4 && fsr4State) {
        destroyFsr4State(fsr4State);
        fsr4State = nullptr;
    }
#endif
}

vk::Extent2D FsrBackend::Impl::optimalRenderExtent(vk::Extent2D displayExtent, FsrQualityMode quality) const
{
#ifdef ENABLE_FSR3
    if (version == FsrVersion::FSR3) {
        uint32_t width = displayExtent.width;
        uint32_t height = displayExtent.height;
        const FfxErrorCode result = ffxFsr3UpscalerGetRenderResolutionFromQualityMode(
            &width, &height, displayExtent.width, displayExtent.height, toFsr3Quality(quality));
        if (result == FFX_OK && width > 0 && height > 0) {
            return {width, height};
        }
    }
#endif
    return extentForQuality(displayExtent, quality);
}

std::string FsrBackend::Impl::runtimeVersion() const
{
#ifdef ENABLE_FSR3
    if (version == FsrVersion::FSR3) {
        return std::to_string(FFX_FSR3UPSCALER_VERSION_MAJOR) + "." +
               std::to_string(FFX_FSR3UPSCALER_VERSION_MINOR) + "." +
               std::to_string(FFX_FSR3UPSCALER_VERSION_PATCH);
    }
#endif
#ifdef ENABLE_FSR4
    if (version == FsrVersion::FSR4) {
        return fsr4ProviderVersion(fsr4State);
    }
#endif
    return "indisponible";
}

bool FsrBackend::Impl::getJitterOffset(
    vk::Extent2D renderExtent,
    vk::Extent2D displayExtent,
    uint32_t frameCounter,
    glm::vec2& offset) const
{
    if (!available) {
        return false;
    }
#ifdef ENABLE_FSR3
    if (version == FsrVersion::FSR3) {
        const int32_t phaseCount = ffxFsr3UpscalerGetJitterPhaseCount(
            static_cast<int32_t>(renderExtent.width), static_cast<int32_t>(displayExtent.width));
        if (phaseCount <= 0) {
            return false;
        }
        float x = 0.0f;
        float y = 0.0f;
        const FfxErrorCode result = ffxFsr3UpscalerGetJitterOffset(
            &x, &y, static_cast<int32_t>(frameCounter), phaseCount);
        if (result != FFX_OK) {
            return false;
        }
        offset = {x, y};
        return true;
    }
#endif
#ifdef ENABLE_FSR4
    if (version == FsrVersion::FSR4) {
        return fsr4GetJitterOffset(
            fsr4State, renderExtent, displayExtent, frameCounter, offset);
    }
#endif
    return false;
}

void FsrBackend::Impl::createPrepareResources(uint32_t swapchainImageCount)
{
    prepareSets.clear();
    preparePipeline = nullptr;
    preparePipelineLayout = nullptr;
    prepareLayout = nullptr;
    preparePool = nullptr;

    std::array<vk::DescriptorSetLayoutBinding, 4> bindings = {
        vk::DescriptorSetLayoutBinding{.binding = 0, .descriptorType = vk::DescriptorType::eSampledImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 1, .descriptorType = vk::DescriptorType::eSampledImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 2, .descriptorType = vk::DescriptorType::eStorageImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
        vk::DescriptorSetLayoutBinding{.binding = 3, .descriptorType = vk::DescriptorType::eStorageImage, .descriptorCount = 1, .stageFlags = vk::ShaderStageFlagBits::eCompute},
    };
    prepareLayout = vk::raii::DescriptorSetLayout(*device, vk::DescriptorSetLayoutCreateInfo{
        .bindingCount = static_cast<uint32_t>(bindings.size()), .pBindings = bindings.data()});

    vk::PushConstantRange pushRange{
        .stageFlags = vk::ShaderStageFlagBits::eCompute,
        .offset = 0,
        .size = sizeof(PreparePushConstants),
    };
    preparePipelineLayout = vk::raii::PipelineLayout(*device, vk::PipelineLayoutCreateInfo{
        .setLayoutCount = 1,
        .pSetLayouts = &(*prepareLayout),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pushRange,
    });

    vk::raii::ShaderModule shader = VulkanUtils::createShaderModule(
        VulkanUtils::readFile("builddir/fsr_prepare.spv"), *device);
    preparePipeline = vk::raii::Pipeline(*device, nullptr, vk::ComputePipelineCreateInfo{
        .stage = vk::PipelineShaderStageCreateInfo{
            .stage = vk::ShaderStageFlagBits::eCompute,
            .module = *shader,
            .pName = "main",
        },
        .layout = *preparePipelineLayout,
    });

    std::array<vk::DescriptorPoolSize, 2> poolSizes = {
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eSampledImage, .descriptorCount = swapchainImageCount * 2},
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eStorageImage, .descriptorCount = swapchainImageCount * 2},
    };
    preparePool = vk::raii::DescriptorPool(*device, vk::DescriptorPoolCreateInfo{
        .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
        .maxSets = swapchainImageCount,
        .poolSizeCount = static_cast<uint32_t>(poolSizes.size()),
        .pPoolSizes = poolSizes.data(),
    });
    std::vector<vk::DescriptorSetLayout> layouts(swapchainImageCount, *prepareLayout);
    prepareSets = device->allocateDescriptorSets(vk::DescriptorSetAllocateInfo{
        .descriptorPool = *preparePool,
        .descriptorSetCount = swapchainImageCount,
        .pSetLayouts = layouts.data(),
    });
}

void FsrBackend::Impl::updatePrepareDescriptor(uint32_t imageIndex, const RenderTargets& rt)
{
    vk::DescriptorImageInfo depthInfo{
        .imageView = *rt.depth.view,
        .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
    };
    vk::DescriptorImageInfo motionInfo{
        .imageView = *rt.motionVectors.view,
        .imageLayout = vk::ImageLayout::eShaderReadOnlyOptimal,
    };
    vk::DescriptorImageInfo outDepthInfo{
        .imageView = *fsrDepth.view,
        .imageLayout = vk::ImageLayout::eGeneral,
    };
    vk::DescriptorImageInfo outMotionInfo{
        .imageView = *fsrMotionVectors.view,
        .imageLayout = vk::ImageLayout::eGeneral,
    };
    const vk::DescriptorSet set = *prepareSets[imageIndex];
    std::array<vk::WriteDescriptorSet, 4> writes = {
        vk::WriteDescriptorSet{.dstSet = set, .dstBinding = 0, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage, .pImageInfo = &depthInfo},
        vk::WriteDescriptorSet{.dstSet = set, .dstBinding = 1, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eSampledImage, .pImageInfo = &motionInfo},
        vk::WriteDescriptorSet{.dstSet = set, .dstBinding = 2, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eStorageImage, .pImageInfo = &outDepthInfo},
        vk::WriteDescriptorSet{.dstSet = set, .dstBinding = 3, .descriptorCount = 1, .descriptorType = vk::DescriptorType::eStorageImage, .pImageInfo = &outMotionInfo},
    };
    device->updateDescriptorSets(writes, nullptr);
}

void FsrBackend::Impl::prepareInputs(vk::raii::CommandBuffer& cmd, const FrameContext& ctx, RenderTargets& rt)
{
    rt.depth.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal,
                        vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    rt.motionVectors.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal,
                                vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    fsrDepth.transition(cmd, vk::ImageLayout::eGeneral,
                        vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite, true);
    fsrMotionVectors.transition(cmd, vk::ImageLayout::eGeneral,
                                vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite, true);

    updatePrepareDescriptor(ctx.swapchainImageIndex, rt);
    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *preparePipeline);
    cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *preparePipelineLayout, 0,
                           *prepareSets[ctx.swapchainImageIndex], nullptr);
    cmd.pushConstants<PreparePushConstants>(*preparePipelineLayout, vk::ShaderStageFlagBits::eCompute, 0,
                                             PreparePushConstants{renderExtent.width, renderExtent.height});
    cmd.dispatch((renderExtent.width + 7) / 8, (renderExtent.height + 7) / 8, 1);

    fsrDepth.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal,
                        vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    fsrMotionVectors.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal,
                                vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
}

void FsrBackend::Impl::resize(
    vk::Extent2D newRenderExtent,
    vk::Extent2D newDisplayExtent,
    const RenderTargets& rt,
    uint32_t swapchainImageCount,
    FsrQualityMode newQuality)
{
    device->waitIdle();
    destroyContext();
    renderExtent = newRenderExtent;
    displayExtent = newDisplayExtent;
    quality = newQuality;
    needReset = true;

    output.create(*device, *physicalDevice, displayExtent, vk::Format::eR16G16B16A16Sfloat, kFsrImageUsage);
    fsrDepth.create(*device, *physicalDevice, renderExtent, vk::Format::eR32Sfloat, kFsrImageUsage);
    fsrMotionVectors.create(*device, *physicalDevice, renderExtent, vk::Format::eR16G16Sfloat, kFsrImageUsage);
    createPrepareResources(swapchainImageCount);

#ifdef ENABLE_FSR3
    if (version == FsrVersion::FSR3) {
        createFsr3Context();
    }
#endif
#ifdef ENABLE_FSR4
    if (version == FsrVersion::FSR4) {
        fsr4State = createFsr4State(
            *device, *physicalDevice, renderExtent, displayExtent);
        available = true;
        needReset = true;
    }
#endif

    composition->resize(renderExtent, displayExtent, rt, swapchainImageCount);
}

void FsrBackend::Impl::postTransmissivePass(vk::raii::CommandBuffer& cmd, const FrameContext& ctx, RenderTargets& rt)
{
    if (!available) {
        return;
    }
    prepareInputs(cmd, ctx, rt);
#ifdef ENABLE_FSR3
    if (version == FsrVersion::FSR3) {
        dispatchFsr3(cmd, ctx, rt);
        return;
    }
#endif
#ifdef ENABLE_FSR4
    if (version == FsrVersion::FSR4) {
        const bool dispatched = fsr4Dispatch(
            fsr4State, cmd, ctx, rt, output, fsrDepth, fsrMotionVectors,
            sharpening, sharpness, needReset || ctx.resetHistory);
        if (dispatched) {
            needReset = false;
        } else {
            available = false;
        }
        return;
    }
#endif
}

#ifdef ENABLE_FSR3
FfxResource FsrBackend::Impl::wrapImage(
    const TrackedImage& image,
    VkImageUsageFlags usage,
    FfxResourceStates state,
    const wchar_t* name,
    FfxResourceUsage additionalUsage) const
{
    const VkImage vkImage = static_cast<VkImage>(*image.image);
    const VkImageCreateInfo createInfo = imageCreateInfo(image, usage);
    const FfxResourceDescription description = ffxGetImageResourceDescriptionVK(vkImage, createInfo, additionalUsage);
    return ffxGetResourceVK(reinterpret_cast<void*>(vkImage), description, name, state);
}

void FsrBackend::Impl::createSharedImage(TrackedImage& image, const FfxCreateResourceDescription& description)
{
    const FfxResourceDescription& resource = description.resourceDescription;
    image.create(
        *device,
        *physicalDevice,
        vk::Extent2D{resource.width, resource.height},
        toVkFormat(resource.format),
        imageUsageForDescription(resource),
        vk::ImageAspectFlagBits::eColor,
        vk::SampleCountFlagBits::e1,
        std::max(1u, resource.mipCount));
}

void FsrBackend::Impl::createFsr3Context()
{
    deviceContext = VkDeviceContext{
        .vkDevice = static_cast<VkDevice>(**device),
        .vkPhysicalDevice = static_cast<VkPhysicalDevice>(**physicalDevice),
        .vkDeviceProcAddr = vkGetDeviceProcAddr,
    };
    FfxDevice ffxDevice = ffxGetDeviceVK(&deviceContext);
    const size_t scratchSize = ffxGetScratchMemorySizeVK(deviceContext.vkPhysicalDevice, 1);
    if (scratchSize == 0) {
        throw std::runtime_error("ffxGetScratchMemorySizeVK returned zero");
    }
    scratchStorage.resize((scratchSize + sizeof(std::max_align_t) - 1) / sizeof(std::max_align_t));
    FfxErrorCode result = ffxGetInterfaceVK(
        &backendInterface, ffxDevice, scratchStorage.data(), scratchSize, 1);
    if (result != FFX_OK) {
        throw std::runtime_error("ffxGetInterfaceVK failed: " + std::to_string(result));
    }

    std::memset(&context, 0, sizeof(context));
    FfxFsr3UpscalerContextDescription description{};
    description.flags = FFX_FSR3UPSCALER_ENABLE_HIGH_DYNAMIC_RANGE;
    description.maxRenderSize = {renderExtent.width, renderExtent.height};
    description.maxUpscaleSize = {displayExtent.width, displayExtent.height};
    description.fpMessage = &fsrMessage;
    description.backendInterface = backendInterface;
    result = ffxFsr3UpscalerContextCreate(&context, &description);
    if (result != FFX_OK) {
        throw std::runtime_error("ffxFsr3UpscalerContextCreate failed: " + std::to_string(result));
    }
    contextCreated = true;

    result = ffxFsr3UpscalerGetSharedResourceDescriptions(&context, &sharedDescriptions);
    if (result != FFX_OK) {
        throw std::runtime_error("ffxFsr3UpscalerGetSharedResourceDescriptions failed: " + std::to_string(result));
    }
    createSharedImage(dilatedDepth, sharedDescriptions.dilatedDepth);
    createSharedImage(dilatedMotionVectors, sharedDescriptions.dilatedMotionVectors);
    createSharedImage(reconstructedPrevNearestDepth, sharedDescriptions.reconstructedPrevNearestDepth);
    available = true;
    needReset = true;
}

void FsrBackend::Impl::dispatchFsr3(vk::raii::CommandBuffer& cmd, const FrameContext& ctx, RenderTargets& rt)
{
    rt.opaqueSceneHDR.transition(cmd, vk::ImageLayout::eShaderReadOnlyOptimal,
                                 vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    output.transition(cmd, vk::ImageLayout::eGeneral,
                      vk::PipelineStageFlagBits2::eComputeShader,
                      vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite, true);
    dilatedDepth.transition(cmd, vk::ImageLayout::eGeneral,
                            vk::PipelineStageFlagBits2::eComputeShader,
                            vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
    dilatedMotionVectors.transition(cmd, vk::ImageLayout::eGeneral,
                                    vk::PipelineStageFlagBits2::eComputeShader,
                                    vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
    reconstructedPrevNearestDepth.transition(cmd, vk::ImageLayout::eGeneral,
                                             vk::PipelineStageFlagBits2::eComputeShader,
                                             vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);

    auto color = wrapImage(rt.opaqueSceneHDR,
                           VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                           FFX_RESOURCE_STATE_COMPUTE_READ, L"FSR color");
    auto depth = wrapImage(fsrDepth, static_cast<VkImageUsageFlags>(kFsrImageUsage),
                           FFX_RESOURCE_STATE_COMPUTE_READ, L"FSR depth");
    auto motion = wrapImage(fsrMotionVectors, static_cast<VkImageUsageFlags>(kFsrImageUsage),
                            FFX_RESOURCE_STATE_COMPUTE_READ, L"FSR motion vectors");
    const FfxResourceDescription& dilatedDepthDescription = sharedDescriptions.dilatedDepth.resourceDescription;
    const FfxResourceDescription& dilatedMotionDescription = sharedDescriptions.dilatedMotionVectors.resourceDescription;
    const FfxResourceDescription& previousDepthDescription = sharedDescriptions.reconstructedPrevNearestDepth.resourceDescription;
    auto dilatedDepthResource = wrapImage(dilatedDepth, static_cast<VkImageUsageFlags>(imageUsageForDescription(dilatedDepthDescription)),
                                          FFX_RESOURCE_STATE_UNORDERED_ACCESS, L"FSR dilated depth", dilatedDepthDescription.usage);
    auto dilatedMotionResource = wrapImage(dilatedMotionVectors, static_cast<VkImageUsageFlags>(imageUsageForDescription(dilatedMotionDescription)),
                                           FFX_RESOURCE_STATE_UNORDERED_ACCESS, L"FSR dilated motion", dilatedMotionDescription.usage);
    auto previousDepthResource = wrapImage(reconstructedPrevNearestDepth, static_cast<VkImageUsageFlags>(imageUsageForDescription(previousDepthDescription)),
                                           FFX_RESOURCE_STATE_UNORDERED_ACCESS, L"FSR previous depth", previousDepthDescription.usage);
    auto outputResource = wrapImage(output, static_cast<VkImageUsageFlags>(kFsrImageUsage),
                                    FFX_RESOURCE_STATE_UNORDERED_ACCESS, L"FSR output", FFX_RESOURCE_USAGE_UAV);

    FfxFsr3UpscalerDispatchDescription dispatch{};
    dispatch.commandList = ffxGetCommandListVK(static_cast<VkCommandBuffer>(*cmd));
    dispatch.color = color;
    dispatch.depth = depth;
    dispatch.motionVectors = motion;
    dispatch.dilatedDepth = dilatedDepthResource;
    dispatch.dilatedMotionVectors = dilatedMotionResource;
    dispatch.reconstructedPrevNearestDepth = previousDepthResource;
    dispatch.output = outputResource;
    // Les lignes du target Vulkan suivent NDC Y ; le déplacement projeté est
    // donc rapporté avec le signe Y mémoire attendu par FSR.
    dispatch.jitterOffset = {ctx.jitterOffset.x, -ctx.jitterOffset.y};
    dispatch.motionVectorScale = {static_cast<float>(renderExtent.width), static_cast<float>(renderExtent.height)};
    dispatch.renderSize = {renderExtent.width, renderExtent.height};
    dispatch.upscaleSize = {displayExtent.width, displayExtent.height};
    dispatch.enableSharpening = sharpening;
    dispatch.sharpness = sharpness;
    dispatch.frameTimeDelta = ctx.deltaTimeMs;
    dispatch.preExposure = 1.0f;
    dispatch.reset = needReset || ctx.resetHistory;
    dispatch.cameraNear = ctx.cameraNear;
    dispatch.cameraFar = ctx.cameraFar;
    dispatch.cameraFovAngleVertical = ctx.cameraFovAngleVertical;
    dispatch.viewSpaceToMetersFactor = 1.0f;

    const FfxErrorCode result = ffxFsr3UpscalerContextDispatch(&context, &dispatch);
    if (result != FFX_OK) {
        std::cerr << "[FSR 3] dispatch failed: " << result << std::endl;
        available = false;
        return;
    }
    needReset = false;

    // The VK backend restores imported resources to their initial state at
    // the end of dispatch. Keep TrackedImage's CPU-side state in sync.
    rt.opaqueSceneHDR.overrideTrackedState(vk::ImageLayout::eShaderReadOnlyOptimal,
                                           vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    fsrDepth.overrideTrackedState(vk::ImageLayout::eShaderReadOnlyOptimal,
                                  vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    fsrMotionVectors.overrideTrackedState(vk::ImageLayout::eShaderReadOnlyOptimal,
                                          vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderRead);
    output.overrideTrackedState(vk::ImageLayout::eGeneral,
                                vk::PipelineStageFlagBits2::eComputeShader,
                                vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
    dilatedDepth.overrideTrackedState(vk::ImageLayout::eGeneral,
                                      vk::PipelineStageFlagBits2::eComputeShader,
                                      vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
    dilatedMotionVectors.overrideTrackedState(vk::ImageLayout::eGeneral,
                                              vk::PipelineStageFlagBits2::eComputeShader,
                                              vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
    reconstructedPrevNearestDepth.overrideTrackedState(vk::ImageLayout::eGeneral,
                                                       vk::PipelineStageFlagBits2::eComputeShader,
                                                       vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
}
#endif

FsrBackend::FsrBackend(
    vk::raii::Device& device,
    vk::raii::PhysicalDevice& physicalDevice,
    vk::raii::CommandPool& commandPool,
    vk::raii::Queue& graphicsQueue,
    FsrVersion version,
    FsrQualityMode quality)
    : m_impl(std::make_unique<Impl>(device, physicalDevice, commandPool, graphicsQueue, version, quality)),
      m_version(version),
      m_quality(quality)
{
}

FsrBackend::~FsrBackend() = default;

const char* FsrBackend::getName() const
{
    return m_version == FsrVersion::FSR3 ? "AMD FSR 3" : "AMD FSR 4";
}

bool FsrBackend::isAvailable() const
{
    return m_impl && m_impl->available;
}

std::string FsrBackend::getRuntimeVersion() const
{
    return m_impl ? m_impl->runtimeVersion() : "indisponible";
}

vk::Extent2D FsrBackend::queryOptimalRenderExtent(vk::Extent2D displayExtent) const
{
    return m_impl ? m_impl->optimalRenderExtent(displayExtent, m_quality) : displayExtent;
}

bool FsrBackend::consumeConfigChanged()
{
    const bool changed = m_configChangedFromUI;
    m_configChangedFromUI = false;
    return changed;
}

void FsrBackend::resetHistory()
{
    if (m_impl) {
        m_impl->needReset = true;
    }
}

bool FsrBackend::getJitterOffset(
    vk::Extent2D renderExtent,
    vk::Extent2D displayExtent,
    uint32_t frameCounter,
    glm::vec2& offset) const
{
    return m_impl && m_impl->getJitterOffset(renderExtent, displayExtent, frameCounter, offset);
}

void FsrBackend::resize(
    vk::Extent2D renderExtent,
    vk::Extent2D displayExtent,
    const RenderTargets& rt,
    uint32_t swapchainImageCount)
{
    m_impl->resize(renderExtent, displayExtent, rt, swapchainImageCount, m_quality);
}

void FsrBackend::updateFrameConstants(const FrameContext& ctx)
{
    if (m_impl && ctx.resetHistory) {
        m_impl->needReset = true;
    }
    if (m_impl && m_impl->composition) {
        m_impl->composition->updateFrameConstants(ctx);
    }
}

void FsrBackend::execute(vk::raii::CommandBuffer& cmd, const FrameContext& ctx, RenderTargets& rt)
{
    if (m_impl && m_impl->composition) {
        m_impl->composition->execute(cmd, ctx, rt);
    }
}

void FsrBackend::postTransmissivePass(vk::raii::CommandBuffer& cmd, const FrameContext& ctx, RenderTargets& rt)
{
    if (m_impl) {
        m_impl->postTransmissivePass(cmd, ctx, rt);
    }
}

TrackedImage* FsrBackend::getTonemapSource(RenderTargets& rt)
{
    if (m_impl && m_impl->available && m_impl->output.isValid()) {
        return &m_impl->output;
    }
    return &rt.opaqueSceneHDR;
}

void FsrBackend::renderDebugUI()
{
    ImGui::TextColored(ImVec4(0.4f, 0.8f, 1.0f, 1.0f), "--- Backend : %s ---", getName());
    ImGui::Text("Statut : %s", isAvailable() ? "actif" : "indisponible");
    ImGui::Text("Version : %s", getRuntimeVersion().c_str());
    ImGui::Text("Resolution : %ux%u -> %ux%u",
                m_impl ? m_impl->renderExtent.width : 0, m_impl ? m_impl->renderExtent.height : 0,
                m_impl ? m_impl->displayExtent.width : 0, m_impl ? m_impl->displayExtent.height : 0);

    int quality = static_cast<int>(m_quality);
    const char* qualities[] = {"Native AA", "Quality", "Balanced", "Performance", "Ultra Performance"};
    if (ImGui::Combo("Qualite FSR", &quality, qualities, IM_ARRAYSIZE(qualities))) {
        m_quality = static_cast<FsrQualityMode>(quality);
        m_configChangedFromUI = true;
        if (m_impl) m_impl->needReset = true;
    }
    if (m_impl) {
        ImGui::Checkbox("Sharpening FSR", &m_impl->sharpening);
        ImGui::SliderFloat("Sharpening intensity", &m_impl->sharpness, 0.0f, 1.0f, "%.2f");
        if (ImGui::Button("Reset historique FSR")) {
            m_impl->needReset = true;
        }
    }
    ImGui::TextDisabled("Qualite selectionnee : %s", qualityName(m_quality));
}
