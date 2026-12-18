#include "fsr4_backend.hh"

#include <algorithm>
#include <codecvt>
#include <cstring>
#include <iostream>
#include <locale>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#if !defined(_WINDOWS) && !defined(PLATFORM_WINDOWS)
#define _WINDOWS
#endif
#include <ffx_api_loader.h>
#include <vk/ffx_api_vk.h>
#include <ffx_upscale.h>

struct Fsr4State {
    HMODULE loader = nullptr;
    ffxFunctions functions{};
    ffxContext context = nullptr;

    VkDeviceContext deviceContext{};
    ffxCreateBackendVKDesc backendDesc{};
    ffxCreateContextDescUpscale createDesc{};
    ffxCreateContextDescUpscaleVersion versionDesc{};
    std::string providerVersion;

    ~Fsr4State()
    {
        if (context && functions.DestroyContext) {
            functions.DestroyContext(&context, nullptr);
        }
        context = nullptr;
        if (loader) {
            FreeLibrary(loader);
            loader = nullptr;
        }
    }
};

namespace {

std::string wideToUtf8(const wchar_t* value)
{
    if (!value) {
        return {};
    }
    std::wstring_convert<std::codecvt_utf8_utf16<wchar_t>, wchar_t> converter;
    return converter.to_bytes(value);
}

void fsr4Message(uint32_t type, const wchar_t* message)
{
    std::cerr << "[FSR 4] "
              << (type == FFX_API_MESSAGE_TYPE_ERROR ? "error: " : "warning: ")
              << wideToUtf8(message) << std::endl;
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

FfxApiResource wrapImage(
    const TrackedImage& image,
    VkImageUsageFlags usage,
    uint32_t state,
    uint32_t additionalUsage = FFX_API_RESOURCE_USAGE_READ_ONLY)
{
    const VkImage vkImage = static_cast<VkImage>(*image.image);
    const VkImageCreateInfo createInfo = imageCreateInfo(image, usage);
    const FfxApiResourceDescription description =
        ffxApiGetImageResourceDescriptionVK(vkImage, createInfo, additionalUsage);
    return ffxApiGetResourceVK(reinterpret_cast<void*>(vkImage), description, state);
}

FfxApiResource nullResource()
{
    return ffxApiGetResourceVK(
        nullptr, FfxApiResourceDescription{}, FFX_API_RESOURCE_STATE_COMPUTE_READ);
}

bool isFsr4ProviderName(const char* name)
{
    if (!name) {
        return false;
    }
    const std::string value(name);
    return value.find("FSR 4") != std::string::npos ||
           value.find("FSR4") != std::string::npos ||
           value.find("FidelityFX Super Resolution 4") != std::string::npos;
}

std::string versionListError(
    const std::vector<uint64_t>& ids,
    const std::vector<const char*>& names,
    size_t count)
{
    std::string result;
    for (size_t i = 0; i < count; ++i) {
        if (!result.empty()) {
            result += ", ";
        }
        result += names[i] ? names[i] : "(nom indisponible)";
        result += " [0x" + std::to_string(ids[i]) + "]";
    }
    return result;
}

} // namespace

Fsr4State* createFsr4State(
    vk::raii::Device& device,
    vk::raii::PhysicalDevice& physicalDevice,
    vk::Extent2D renderExtent,
    vk::Extent2D displayExtent)
{
    auto state = std::make_unique<Fsr4State>();
    state->loader = LoadLibraryA("amd_fidelityfx_loader_vk.dll");
    if (!state->loader) {
        throw std::runtime_error(
            "impossible de charger amd_fidelityfx_loader_vk.dll ; "
            "copiez les DLL AMD signed à côté de l'exécutable");
    }

    ffxLoadFunctions(&state->functions, state->loader);
    if (!state->functions.CreateContext || !state->functions.DestroyContext ||
        !state->functions.Configure || !state->functions.Query ||
        !state->functions.Dispatch) {
        throw std::runtime_error("les cinq entrées de l'API AMD FSR sont introuvables");
    }

    state->deviceContext = VkDeviceContext{
        .vkDevice = static_cast<VkDevice>(*device),
        .vkPhysicalDevice = static_cast<VkPhysicalDevice>(*physicalDevice),
        .vkDeviceProcAddr = vkGetDeviceProcAddr,
    };

    // Enumerate providers for diagnostics, but leave selection to the loader:
    // AMD's default chooses the newest application or driver provider.
    ffxQueryDescGetVersions versionQuery{};
    versionQuery.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
    versionQuery.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
    versionQuery.device = &state->deviceContext;
    uint64_t versionCount = 0;
    versionQuery.outputCount = &versionCount;
    ffxReturnCode_t result = state->functions.Query(nullptr, &versionQuery.header);
    if (result != FFX_API_RETURN_OK || versionCount == 0) {
        throw std::runtime_error("aucun provider AMD Upscale n'est disponible");
    }

    std::vector<uint64_t> versionIds(static_cast<size_t>(versionCount));
    std::vector<const char*> versionNames(static_cast<size_t>(versionCount), nullptr);
    uint64_t capacity = versionCount;
    versionQuery.outputCount = &capacity;
    versionQuery.versionIds = versionIds.data();
    versionQuery.versionNames = versionNames.data();
    result = state->functions.Query(nullptr, &versionQuery.header);
    if (result != FFX_API_RETURN_OK || capacity > versionIds.size()) {
        throw std::runtime_error("échec de l'énumération des versions AMD Upscale");
    }
    const size_t availableCount = static_cast<size_t>(std::min<uint64_t>(capacity, versionIds.size()));
    bool hasFsr4Provider = false;
    for (size_t i = 0; i < availableCount; ++i) {
        if (isFsr4ProviderName(versionNames[i])) {
            hasFsr4Provider = true;
            break;
        }
    }
    if (!hasFsr4Provider) {
        throw std::runtime_error(
            "aucun provider FSR 4 n'est disponible ; versions disponibles : " +
            versionListError(versionIds, versionNames, availableCount));
    }

    state->backendDesc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK;
    state->backendDesc.deviceContext = state->deviceContext;

    state->createDesc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
    state->createDesc.flags = FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE;
    state->createDesc.maxRenderSize = {renderExtent.width, renderExtent.height};
    state->createDesc.maxUpscaleSize = {displayExtent.width, displayExtent.height};
    state->createDesc.fpMessage = &fsr4Message;

    state->versionDesc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE_VERSION;
    state->versionDesc.version = FFX_UPSCALER_VERSION;

    // Keep this chain and all descriptors in Fsr4State until DestroyContext.
    // No ffxOverrideVersion: automatic selection remains enabled.
    state->createDesc.header.pNext = &state->backendDesc.header;
    state->backendDesc.header.pNext = &state->versionDesc.header;
    state->versionDesc.header.pNext = nullptr;

    result = state->functions.CreateContext(
        &state->context, &state->createDesc.header, nullptr);
    if (result != FFX_API_RETURN_OK || !state->context) {
        throw std::runtime_error(
            "ffxCreateContext FSR 4 a échoué avec le code " +
            std::to_string(result));
    }

    ffxQueryGetProviderVersion providerQuery{};
    providerQuery.header.type = FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION;
    result = state->functions.Query(&state->context, &providerQuery.header);
    if (result != FFX_API_RETURN_OK || !providerQuery.versionName) {
        throw std::runtime_error("impossible de lire la version du provider FSR 4");
    }
    state->providerVersion = providerQuery.versionName;
    if (!isFsr4ProviderName(providerQuery.versionName)) {
        throw std::runtime_error(
            "le provider actif n'est pas FSR 4 : " +
            state->providerVersion);
    }

    return state.release();
}

void destroyFsr4State(Fsr4State* state)
{
    delete state;
}

std::string fsr4ProviderVersion(const Fsr4State* state)
{
    return state && !state->providerVersion.empty()
        ? state->providerVersion
        : std::string("provider non initialise");
}

bool fsr4GetJitterOffset(
    Fsr4State* state,
    vk::Extent2D renderExtent,
    vk::Extent2D displayExtent,
    uint32_t frameCounter,
    glm::vec2& offset)
{
    if (!state || !state->context || !state->functions.Query) {
        return false;
    }

    int32_t phaseCount = 0;
    ffxQueryDescUpscaleGetJitterPhaseCount phase{};
    phase.header.type = FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTERPHASECOUNT;
    phase.renderWidth = renderExtent.width;
    phase.displayWidth = displayExtent.width;
    phase.pOutPhaseCount = &phaseCount;
    if (state->functions.Query(&state->context, &phase.header) != FFX_API_RETURN_OK ||
        phaseCount <= 0) {
        return false;
    }

    float x = 0.0f;
    float y = 0.0f;
    ffxQueryDescUpscaleGetJitterOffset jitter{};
    jitter.header.type = FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTEROFFSET;
    jitter.index = static_cast<int32_t>(frameCounter);
    jitter.phaseCount = phaseCount;
    jitter.pOutX = &x;
    jitter.pOutY = &y;
    if (state->functions.Query(&state->context, &jitter.header) != FFX_API_RETURN_OK) {
        return false;
    }

    offset = {x, y};
    return true;
}

bool fsr4Dispatch(
    Fsr4State* state,
    vk::raii::CommandBuffer& cmd,
    const FrameContext& ctx,
    RenderTargets& rt,
    TrackedImage& output,
    TrackedImage& depth,
    TrackedImage& motionVectors,
    bool sharpening,
    float sharpness,
    bool reset)
{
    if (!state || !state->context || !state->functions.Dispatch ||
        !rt.opaqueSceneHDR.isValid() || !output.isValid() ||
        !depth.isValid() || !motionVectors.isValid()) {
        return false;
    }

    rt.opaqueSceneHDR.transition(
        cmd, vk::ImageLayout::eShaderReadOnlyOptimal,
        vk::PipelineStageFlagBits2::eComputeShader,
        vk::AccessFlagBits2::eShaderRead);
    depth.transition(
        cmd, vk::ImageLayout::eShaderReadOnlyOptimal,
        vk::PipelineStageFlagBits2::eComputeShader,
        vk::AccessFlagBits2::eShaderRead);
    motionVectors.transition(
        cmd, vk::ImageLayout::eShaderReadOnlyOptimal,
        vk::PipelineStageFlagBits2::eComputeShader,
        vk::AccessFlagBits2::eShaderRead);
    output.transition(
        cmd, vk::ImageLayout::eGeneral,
        vk::PipelineStageFlagBits2::eComputeShader,
        vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
        true);

    ffxDispatchDescUpscale dispatch{};
    dispatch.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
    dispatch.commandList = reinterpret_cast<void*>(static_cast<VkCommandBuffer>(*cmd));
    dispatch.color = wrapImage(
        rt.opaqueSceneHDR,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        FFX_API_RESOURCE_STATE_COMPUTE_READ);
    dispatch.depth = wrapImage(
        depth, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
        FFX_API_RESOURCE_STATE_COMPUTE_READ);
    dispatch.motionVectors = wrapImage(
        motionVectors, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
        FFX_API_RESOURCE_STATE_COMPUTE_READ);
    dispatch.exposure = nullResource();
    dispatch.reactive = nullResource();
    dispatch.transparencyAndComposition = nullResource();
    dispatch.output = wrapImage(
        output,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        FFX_API_RESOURCE_STATE_UNORDERED_ACCESS,
        FFX_API_RESOURCE_USAGE_UAV);
    dispatch.jitterOffset = {ctx.jitterOffset.x, -ctx.jitterOffset.y};
    dispatch.motionVectorScale = {
        static_cast<float>(rt.renderExtent.width),
        static_cast<float>(rt.renderExtent.height)};
    dispatch.renderSize = {rt.renderExtent.width, rt.renderExtent.height};
    dispatch.upscaleSize = {rt.displayExtent.width, rt.displayExtent.height};
    dispatch.enableSharpening = sharpening;
    dispatch.sharpness = sharpness;
    dispatch.frameTimeDelta = ctx.deltaTimeMs;
    dispatch.preExposure = 1.0f;
    dispatch.reset = reset;
    dispatch.cameraNear = ctx.cameraNear;
    dispatch.cameraFar = ctx.cameraFar;
    dispatch.cameraFovAngleVertical = ctx.cameraFovAngleVertical;
    dispatch.viewSpaceToMetersFactor = 1.0f;
    dispatch.flags = 0;

    const ffxReturnCode_t result = state->functions.Dispatch(
        &state->context, &dispatch.header);
    if (result != FFX_API_RETURN_OK) {
        std::cerr << "[FSR 4] dispatch failed: " << result << std::endl;
        return false;
    }

    // Keep the engine's CPU-side layout tracking aligned with the imported
    // resource states after the provider has recorded its barriers.
    rt.opaqueSceneHDR.overrideTrackedState(
        vk::ImageLayout::eShaderReadOnlyOptimal,
        vk::PipelineStageFlagBits2::eComputeShader,
        vk::AccessFlagBits2::eShaderRead);
    depth.overrideTrackedState(
        vk::ImageLayout::eShaderReadOnlyOptimal,
        vk::PipelineStageFlagBits2::eComputeShader,
        vk::AccessFlagBits2::eShaderRead);
    motionVectors.overrideTrackedState(
        vk::ImageLayout::eShaderReadOnlyOptimal,
        vk::PipelineStageFlagBits2::eComputeShader,
        vk::AccessFlagBits2::eShaderRead);
    output.overrideTrackedState(
        vk::ImageLayout::eGeneral,
        vk::PipelineStageFlagBits2::eComputeShader,
        vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
    return true;
}
