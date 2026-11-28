#include "nrd_mgr.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <string>

#include <glm/gtc/type_ptr.hpp>

NRDMgr::NRDMgr(
    vk::raii::Device& device,
    vk::raii::PhysicalDevice& physicalDevice,
    uint32_t width,
    uint32_t height,
    uint32_t maxFramesInFlight)
    : m_device(&device),
      m_physicalDevice(&physicalDevice),
      m_width(width),
      m_height(height),
      m_maxFramesInFlight(std::max(maxFramesInFlight, 1u))
{
    m_reblurSettings.enableAntiFirefly = true;
    m_sigmaSettings.maxStabilizedFrameNum = 5;

    const std::array<nrd::DenoiserDesc, 2> denoiserDescs = {
        nrd::DenoiserDesc{
            .identifier = kDiffuseDenoiserId,
            .denoiser = nrd::Denoiser::REBLUR_DIFFUSE},
        nrd::DenoiserDesc{
            .identifier = kShadowDenoiserId,
            .denoiser = nrd::Denoiser::SIGMA_SHADOW_TRANSLUCENCY}};

    const nrd::InstanceCreationDesc creationDesc{
        .allocationCallbacks = {},
        .denoisers = denoiserDescs.data(),
        .denoisersNum = static_cast<uint32_t>(denoiserDescs.size())};

    if (nrd::CreateInstance(creationDesc, m_instance) != nrd::Result::SUCCESS || !m_instance) {
        throw std::runtime_error("Failed to create NRD instance!");
    }

    createTexturePools();
    createSamplersAndConstantBuffer();
    createPipelines();
    createPerFrameDescriptorPools();
}

NRDMgr::~NRDMgr()
{
    m_frameSets.clear();
    m_framePools.clear();

    m_pipelines.clear();
    m_pipelineLayouts.clear();
    m_set0Layouts.clear();

    m_set1 = nullptr;
    m_set1Pool = nullptr;
    m_set1Layout = nullptr;

    if (m_cbMapped && *m_cbMemory) {
        m_cbMemory.unmapMemory();
        m_cbMapped = nullptr;
    }
    m_cbBuffer = nullptr;
    m_cbMemory = nullptr;

    m_samplers.clear();

    for (auto& img : m_transientPool) {
        img.reset();
    }
    for (auto& img : m_permanentPool) {
        img.reset();
    }
    m_transientPool.clear();
    m_permanentPool.clear();

    if (m_instance) {
        nrd::DestroyInstance(*m_instance);
        m_instance = nullptr;
    }
}

vk::Format NRDMgr::toVkFormat(nrd::Format format)
{
    switch (format) {
        case nrd::Format::R8_UNORM:             return vk::Format::eR8Unorm;
        case nrd::Format::R8_SNORM:             return vk::Format::eR8Snorm;
        case nrd::Format::R8_UINT:              return vk::Format::eR8Uint;
        case nrd::Format::R8_SINT:              return vk::Format::eR8Sint;
        case nrd::Format::RG8_UNORM:            return vk::Format::eR8G8Unorm;
        case nrd::Format::RG8_SNORM:            return vk::Format::eR8G8Snorm;
        case nrd::Format::RG8_UINT:             return vk::Format::eR8G8Uint;
        case nrd::Format::RG8_SINT:             return vk::Format::eR8G8Sint;
        case nrd::Format::RGBA8_UNORM:          return vk::Format::eR8G8B8A8Unorm;
        case nrd::Format::RGBA8_SNORM:          return vk::Format::eR8G8B8A8Snorm;
        case nrd::Format::RGBA8_UINT:           return vk::Format::eR8G8B8A8Uint;
        case nrd::Format::RGBA8_SINT:           return vk::Format::eR8G8B8A8Sint;
        case nrd::Format::RGBA8_SRGB:           return vk::Format::eR8G8B8A8Srgb;
        case nrd::Format::R16_UNORM:            return vk::Format::eR16Unorm;
        case nrd::Format::R16_SNORM:            return vk::Format::eR16Snorm;
        case nrd::Format::R16_UINT:             return vk::Format::eR16Uint;
        case nrd::Format::R16_SINT:             return vk::Format::eR16Sint;
        case nrd::Format::R16_SFLOAT:           return vk::Format::eR16Sfloat;
        case nrd::Format::RG16_UNORM:           return vk::Format::eR16G16Unorm;
        case nrd::Format::RG16_SNORM:           return vk::Format::eR16G16Snorm;
        case nrd::Format::RG16_UINT:            return vk::Format::eR16G16Uint;
        case nrd::Format::RG16_SINT:            return vk::Format::eR16G16Sint;
        case nrd::Format::RG16_SFLOAT:          return vk::Format::eR16G16Sfloat;
        case nrd::Format::RGBA16_UNORM:         return vk::Format::eR16G16B16A16Unorm;
        case nrd::Format::RGBA16_SNORM:         return vk::Format::eR16G16B16A16Snorm;
        case nrd::Format::RGBA16_UINT:          return vk::Format::eR16G16B16A16Uint;
        case nrd::Format::RGBA16_SINT:          return vk::Format::eR16G16B16A16Sint;
        case nrd::Format::RGBA16_SFLOAT:        return vk::Format::eR16G16B16A16Sfloat;
        case nrd::Format::R32_UINT:             return vk::Format::eR32Uint;
        case nrd::Format::R32_SINT:             return vk::Format::eR32Sint;
        case nrd::Format::R32_SFLOAT:           return vk::Format::eR32Sfloat;
        case nrd::Format::RG32_UINT:            return vk::Format::eR32G32Uint;
        case nrd::Format::RG32_SINT:            return vk::Format::eR32G32Sint;
        case nrd::Format::RG32_SFLOAT:          return vk::Format::eR32G32Sfloat;
        case nrd::Format::RGB32_UINT:           return vk::Format::eR32G32B32Uint;
        case nrd::Format::RGB32_SINT:           return vk::Format::eR32G32B32Sint;
        case nrd::Format::RGB32_SFLOAT:         return vk::Format::eR32G32B32Sfloat;
        case nrd::Format::RGBA32_UINT:          return vk::Format::eR32G32B32A32Uint;
        case nrd::Format::RGBA32_SINT:          return vk::Format::eR32G32B32A32Sint;
        case nrd::Format::RGBA32_SFLOAT:        return vk::Format::eR32G32B32A32Sfloat;
        case nrd::Format::R10_G10_B10_A2_UNORM: return vk::Format::eA2B10G10R10UnormPack32;
        case nrd::Format::R10_G10_B10_A2_UINT:  return vk::Format::eA2B10G10R10UintPack32;
        case nrd::Format::R11_G11_B10_UFLOAT:   return vk::Format::eB10G11R11UfloatPack32;
        case nrd::Format::R9_G9_B9_E5_UFLOAT:   return vk::Format::eE5B9G9R9UfloatPack32;
        default:
            throw std::runtime_error("Unsupported NRD texture format!");
    }
}

vk::DeviceSize NRDMgr::alignUp(vk::DeviceSize value, vk::DeviceSize alignment)
{
    if (alignment <= 1) {
        return value;
    }
    return (value + alignment - 1) & ~(alignment - 1);
}

void NRDMgr::createTexturePools()
{
    const nrd::InstanceDesc& desc = *nrd::GetInstanceDesc(*m_instance);
    constexpr vk::ImageUsageFlags poolUsage =
        vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eStorage;

    auto allocatePool = [&](const nrd::TextureDesc* poolDescs, uint32_t poolSize, std::vector<TrackedImage>& outPool) {
        outPool.resize(poolSize);
        for (uint32_t i = 0; i < poolSize; ++i) {
            const nrd::TextureDesc& td = poolDescs[i];
            const uint32_t div = std::max<uint32_t>(td.downsampleFactor, 1u);
            const uint32_t w = std::max<uint32_t>((m_width + div - 1u) / div, 1u);
            const uint32_t h = std::max<uint32_t>((m_height + div - 1u) / div, 1u);

            outPool[i].create(
                *m_device,
                *m_physicalDevice,
                vk::Extent2D{.width = w, .height = h},
                toVkFormat(td.format),
                poolUsage,
                vk::ImageAspectFlagBits::eColor,
                vk::SampleCountFlagBits::e1);
        }
    };

    allocatePool(desc.permanentPool, desc.permanentPoolSize, m_permanentPool);
    allocatePool(desc.transientPool, desc.transientPoolSize, m_transientPool);
}

void NRDMgr::createSamplersAndConstantBuffer()
{
    const nrd::LibraryDesc& libDesc = *nrd::GetLibraryDesc();
    const nrd::InstanceDesc& desc = *nrd::GetInstanceDesc(*m_instance);
    const nrd::SPIRVBindingOffsets& offsets = libDesc.spirvBindingOffsets;

    // 1. Samplers demandés par NRD (NEAREST_CLAMP, LINEAR_CLAMP)
    m_samplers.reserve(desc.samplersNum);
    for (uint32_t i = 0; i < desc.samplersNum; ++i) {
        const vk::Filter filter = (desc.samplers[i] == nrd::Sampler::NEAREST_CLAMP)
            ? vk::Filter::eNearest
            : vk::Filter::eLinear;
        const vk::SamplerMipmapMode mipMode = (desc.samplers[i] == nrd::Sampler::NEAREST_CLAMP)
            ? vk::SamplerMipmapMode::eNearest
            : vk::SamplerMipmapMode::eLinear;

        vk::SamplerCreateInfo samplerInfo{
            .magFilter = filter,
            .minFilter = filter,
            .mipmapMode = mipMode,
            .addressModeU = vk::SamplerAddressMode::eClampToEdge,
            .addressModeV = vk::SamplerAddressMode::eClampToEdge,
            .addressModeW = vk::SamplerAddressMode::eClampToEdge,
            .minLod = 0.0f,
            .maxLod = 16.0f};
        m_samplers.emplace_back(*m_device, samplerInfo);
    }

    // 2. Ring buffer constant buffer (dynamique par dispatch et par frame in flight)
    const vk::DeviceSize minAlign = std::max<vk::DeviceSize>(
        m_physicalDevice->getProperties().limits.minUniformBufferOffsetAlignment, 1);
    const vk::DeviceSize rawCbSize = std::max<vk::DeviceSize>(desc.constantBufferMaxDataSize, 64);
    m_cbSlotSize = alignUp(rawCbSize, minAlign);
    m_maxDispatchesPerFrame = std::max<uint32_t>(desc.descriptorPoolDesc.setsMaxNum, 16u) * 2u;

    const vk::DeviceSize totalCbSize = m_cbSlotSize * m_maxDispatchesPerFrame * m_maxFramesInFlight;
    std::tie(m_cbBuffer, m_cbMemory) = VulkanUtils::createBuffer(
        *m_device,
        *m_physicalDevice,
        totalCbSize,
        vk::BufferUsageFlagBits::eUniformBuffer,
        vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent);
    m_cbMapped = m_cbMemory.mapMemory(0, totalCbSize);

    // 3. Descriptor Set 1 partagé (samplers + dynamic UBO)
    std::vector<vk::DescriptorSetLayoutBinding> set1Bindings;
    set1Bindings.reserve(desc.samplersNum + 1);
    for (uint32_t i = 0; i < desc.samplersNum; ++i) {
        set1Bindings.push_back(vk::DescriptorSetLayoutBinding{
            .binding = offsets.samplerOffset + desc.samplersBaseRegisterIndex + i,
            .descriptorType = vk::DescriptorType::eSampler,
            .descriptorCount = 1,
            .stageFlags = vk::ShaderStageFlagBits::eCompute});
    }
    set1Bindings.push_back(vk::DescriptorSetLayoutBinding{
        .binding = offsets.constantBufferOffset + desc.constantBufferRegisterIndex,
        .descriptorType = vk::DescriptorType::eUniformBufferDynamic,
        .descriptorCount = 1,
        .stageFlags = vk::ShaderStageFlagBits::eCompute});

    vk::DescriptorSetLayoutCreateInfo set1LayoutInfo{
        .bindingCount = static_cast<uint32_t>(set1Bindings.size()),
        .pBindings = set1Bindings.data()};
    m_set1Layout = vk::raii::DescriptorSetLayout(*m_device, set1LayoutInfo);

    std::array<vk::DescriptorPoolSize, 2> set1PoolSizes = {
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eSampler, .descriptorCount = std::max(desc.samplersNum, 1u)},
        vk::DescriptorPoolSize{.type = vk::DescriptorType::eUniformBufferDynamic, .descriptorCount = 1}};
    vk::DescriptorPoolCreateInfo set1PoolInfo{
        .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
        .maxSets = 1,
        .poolSizeCount = static_cast<uint32_t>(set1PoolSizes.size()),
        .pPoolSizes = set1PoolSizes.data()};
    m_set1Pool = vk::raii::DescriptorPool(*m_device, set1PoolInfo);

    vk::DescriptorSetLayout rawSet1Layout = *m_set1Layout;
    vk::DescriptorSetAllocateInfo set1AllocInfo{
        .descriptorPool = *m_set1Pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &rawSet1Layout};
    m_set1 = std::move(m_device->allocateDescriptorSets(set1AllocInfo).front());

    std::vector<vk::DescriptorImageInfo> samplerInfos(desc.samplersNum);
    std::vector<vk::WriteDescriptorSet> writes;
    writes.reserve(desc.samplersNum + 1);

    for (uint32_t i = 0; i < desc.samplersNum; ++i) {
        samplerInfos[i] = vk::DescriptorImageInfo{.sampler = *m_samplers[i]};
        writes.push_back(vk::WriteDescriptorSet{
            .dstSet = *m_set1,
            .dstBinding = offsets.samplerOffset + desc.samplersBaseRegisterIndex + i,
            .descriptorCount = 1,
            .descriptorType = vk::DescriptorType::eSampler,
            .pImageInfo = &samplerInfos[i]});
    }

    vk::DescriptorBufferInfo cbInfo{
        .buffer = *m_cbBuffer,
        .offset = 0,
        .range = m_cbSlotSize};
    writes.push_back(vk::WriteDescriptorSet{
        .dstSet = *m_set1,
        .dstBinding = offsets.constantBufferOffset + desc.constantBufferRegisterIndex,
        .descriptorCount = 1,
        .descriptorType = vk::DescriptorType::eUniformBufferDynamic,
        .pBufferInfo = &cbInfo});

    m_device->updateDescriptorSets(writes, nullptr);
}

void NRDMgr::createPipelines()
{
    const nrd::LibraryDesc& libDesc = *nrd::GetLibraryDesc();
    const nrd::InstanceDesc& desc = *nrd::GetInstanceDesc(*m_instance);
    const nrd::SPIRVBindingOffsets& offsets = libDesc.spirvBindingOffsets;

    m_set0Layouts.reserve(desc.pipelinesNum);
    m_pipelineLayouts.reserve(desc.pipelinesNum);
    m_pipelines.reserve(desc.pipelinesNum);

    for (uint32_t p = 0; p < desc.pipelinesNum; ++p) {
        const nrd::PipelineDesc& pDesc = desc.pipelines[p];

        std::vector<vk::DescriptorSetLayoutBinding> set0Bindings;
        for (uint32_t r = 0; r < pDesc.resourceRangesNum; ++r) {
            const nrd::ResourceRangeDesc& range = pDesc.resourceRanges[r];
            const bool isStorage = (range.descriptorType == nrd::DescriptorType::STORAGE_TEXTURE);
            const uint32_t baseBinding = (isStorage ? offsets.storageTextureAndBufferOffset : offsets.textureOffset)
                + desc.resourcesBaseRegisterIndex;
            const vk::DescriptorType vkType = isStorage
                ? vk::DescriptorType::eStorageImage
                : vk::DescriptorType::eSampledImage;

            for (uint32_t j = 0; j < range.descriptorsNum; ++j) {
                set0Bindings.push_back(vk::DescriptorSetLayoutBinding{
                    .binding = baseBinding + j,
                    .descriptorType = vkType,
                    .descriptorCount = 1,
                    .stageFlags = vk::ShaderStageFlagBits::eCompute});
            }
        }

        vk::DescriptorSetLayoutCreateInfo set0LayoutInfo{
            .bindingCount = static_cast<uint32_t>(set0Bindings.size()),
            .pBindings = set0Bindings.data()};
        m_set0Layouts.emplace_back(*m_device, set0LayoutInfo);

        std::array<vk::DescriptorSetLayout, 2> setLayouts{};
        if (desc.resourcesSpaceIndex == 0 && desc.constantBufferAndSamplersSpaceIndex == 1) {
            setLayouts[0] = *m_set0Layouts.back();
            setLayouts[1] = *m_set1Layout;
        } else {
            setLayouts[desc.resourcesSpaceIndex] = *m_set0Layouts.back();
            setLayouts[desc.constantBufferAndSamplersSpaceIndex] = *m_set1Layout;
        }

        vk::PipelineLayoutCreateInfo pipelineLayoutInfo{
            .setLayoutCount = static_cast<uint32_t>(setLayouts.size()),
            .pSetLayouts = setLayouts.data()};
        m_pipelineLayouts.emplace_back(*m_device, pipelineLayoutInfo);

        if (!pDesc.computeShaderSPIRV.bytecode || pDesc.computeShaderSPIRV.size == 0) {
            throw std::runtime_error("NRD pipeline is missing embedded SPIR-V bytecode!");
        }

        vk::ShaderModuleCreateInfo shaderModuleInfo{
            .codeSize = static_cast<size_t>(pDesc.computeShaderSPIRV.size),
            .pCode = reinterpret_cast<const uint32_t*>(pDesc.computeShaderSPIRV.bytecode)};
        vk::raii::ShaderModule shaderModule(*m_device, shaderModuleInfo);

        vk::ComputePipelineCreateInfo pipelineInfo{
            .stage = vk::PipelineShaderStageCreateInfo{
                .stage = vk::ShaderStageFlagBits::eCompute,
                .module = *shaderModule,
                .pName = desc.shaderEntryPoint},
            .layout = *m_pipelineLayouts.back()};
        m_pipelines.emplace_back(*m_device, nullptr, pipelineInfo);
    }
}

void NRDMgr::createPerFrameDescriptorPools()
{
    const nrd::InstanceDesc& desc = *nrd::GetInstanceDesc(*m_instance);

    const uint32_t texCount = std::max<uint32_t>(desc.descriptorPoolDesc.totalTexturesNum, 16u) * 2u;
    const uint32_t uavCount = std::max<uint32_t>(desc.descriptorPoolDesc.totalStorageTexturesNum, 16u) * 2u;

    m_framePools.reserve(m_maxFramesInFlight);
    m_frameSets.resize(m_maxFramesInFlight);

    for (uint32_t f = 0; f < m_maxFramesInFlight; ++f) {
        std::array<vk::DescriptorPoolSize, 2> poolSizes = {
            vk::DescriptorPoolSize{.type = vk::DescriptorType::eSampledImage, .descriptorCount = texCount},
            vk::DescriptorPoolSize{.type = vk::DescriptorType::eStorageImage, .descriptorCount = uavCount}};
        vk::DescriptorPoolCreateInfo poolInfo{
            .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
            .maxSets = m_maxDispatchesPerFrame,
            .poolSizeCount = static_cast<uint32_t>(poolSizes.size()),
            .pPoolSizes = poolSizes.data()};
        m_framePools.emplace_back(*m_device, poolInfo);
    }
}

TrackedImage* NRDMgr::resolveResource(const nrd::ResourceDesc& resDesc, RenderTargets& rt)
{
    switch (resDesc.type) {
        case nrd::ResourceType::PERMANENT_POOL:
            return &m_permanentPool.at(resDesc.indexInPool);
        case nrd::ResourceType::TRANSIENT_POOL:
            return &m_transientPool.at(resDesc.indexInPool);
        case nrd::ResourceType::IN_MV:
            return &rt.motionVectors;
        case nrd::ResourceType::IN_NORMAL_ROUGHNESS:
            return &rt.normalRoughness;
        case nrd::ResourceType::IN_VIEWZ:
            return &rt.viewZ;
        case nrd::ResourceType::IN_DIFF_RADIANCE_HITDIST:
            return &rt.rawDiffuseGI;
        case nrd::ResourceType::OUT_DIFF_RADIANCE_HITDIST:
            return &rt.denoisedDiffuseGI;
        case nrd::ResourceType::IN_PENUMBRA:
            return &rt.rawShadowPenumbra;
        case nrd::ResourceType::IN_TRANSLUCENCY:
            return &rt.rawShadowTranslucency;
        case nrd::ResourceType::OUT_SHADOW_TRANSLUCENCY:
            return &rt.denoisedShadow;
        default:
            throw std::runtime_error(std::string("Unhandled NRD ResourceType: ") + nrd::GetResourceTypeString(resDesc.type));
    }
}

void NRDMgr::dispatch(
    vk::raii::CommandBuffer& cmd,
    const FrameContext& ctx,
    RenderTargets& rt,
    bool denoiseDiffuse,
    bool denoiseShadow)
{
    if (!denoiseDiffuse && !denoiseShadow) {
        return;
    }

    const nrd::LibraryDesc& libDesc = *nrd::GetLibraryDesc();
    const nrd::InstanceDesc& desc = *nrd::GetInstanceDesc(*m_instance);
    const nrd::SPIRVBindingOffsets& offsets = libDesc.spirvBindingOffsets;

    // 1. CommonSettings (NRD attend une projection Y-up STYLE_D3D et MV = prevUV - currUV)
    glm::mat4 nrdProj = ctx.proj;
    nrdProj[1][1] *= -1.0f;
    glm::mat4 nrdPrevProj = ctx.prevProj;
    nrdPrevProj[1][1] *= -1.0f;

    nrd::CommonSettings common{};
    std::memcpy(common.viewToClipMatrix, glm::value_ptr(nrdProj), sizeof(float) * 16);
    std::memcpy(common.viewToClipMatrixPrev, glm::value_ptr(nrdPrevProj), sizeof(float) * 16);
    std::memcpy(common.worldToViewMatrix, glm::value_ptr(ctx.view), sizeof(float) * 16);
    std::memcpy(common.worldToViewMatrixPrev, glm::value_ptr(ctx.prevView), sizeof(float) * 16);

    common.motionVectorScale[0] = -1.0f;
    common.motionVectorScale[1] = -1.0f;
    common.motionVectorScale[2] = 0.0f;

    common.resourceSize[0] = static_cast<uint16_t>(rt.renderExtent.width);
    common.resourceSize[1] = static_cast<uint16_t>(rt.renderExtent.height);
    common.resourceSizePrev[0] = common.resourceSize[0];
    common.resourceSizePrev[1] = common.resourceSize[1];
    common.rectSize[0] = common.resourceSize[0];
    common.rectSize[1] = common.resourceSize[1];
    common.rectSizePrev[0] = common.resourceSize[0];
    common.rectSizePrev[1] = common.resourceSize[1];

    common.timeDeltaBetweenFrames = (ctx.deltaTimeMs > 0.0f) ? ctx.deltaTimeMs : 16.66f;
    common.denoisingRange = 500000.0f;
    common.splitScreen = m_splitScreen;
    common.frameIndex = ctx.frameCounter;
    common.accumulationMode = m_needReset
        ? nrd::AccumulationMode::CLEAR_AND_RESTART
        : nrd::AccumulationMode::CONTINUE;
    common.isMotionVectorInWorldSpace = false;
    m_needReset = false;

    if (nrd::SetCommonSettings(*m_instance, common) != nrd::Result::SUCCESS) {
        throw std::runtime_error("nrd::SetCommonSettings failed!");
    }

    std::array<nrd::Identifier, 2> activeIdentifiers{};
    uint32_t activeCount = 0;

    if (denoiseDiffuse) {
        if (nrd::SetDenoiserSettings(*m_instance, kDiffuseDenoiserId, &m_reblurSettings) != nrd::Result::SUCCESS) {
            throw std::runtime_error("nrd::SetDenoiserSettings(REBLUR_DIFFUSE) failed!");
        }
        activeIdentifiers[activeCount++] = kDiffuseDenoiserId;
    }

    if (denoiseShadow) {
        m_sigmaSettings.lightDirection[0] = ctx.primaryLightDir.x;
        m_sigmaSettings.lightDirection[1] = ctx.primaryLightDir.y;
        m_sigmaSettings.lightDirection[2] = ctx.primaryLightDir.z;
        if (nrd::SetDenoiserSettings(*m_instance, kShadowDenoiserId, &m_sigmaSettings) != nrd::Result::SUCCESS) {
            throw std::runtime_error("nrd::SetDenoiserSettings(SIGMA_SHADOW_TRANSLUCENCY) failed!");
        }
        activeIdentifiers[activeCount++] = kShadowDenoiserId;
    }

    const nrd::DispatchDesc* dispatches = nullptr;
    uint32_t dispatchCount = 0;
    if (nrd::GetComputeDispatches(*m_instance, activeIdentifiers.data(), activeCount, dispatches, dispatchCount) != nrd::Result::SUCCESS) {
        throw std::runtime_error("nrd::GetComputeDispatches failed!");
    }

    const uint32_t frameSlot = ctx.frameIndex % m_maxFramesInFlight;
    m_frameSets[frameSlot].clear();
    m_frameSets[frameSlot].reserve(dispatchCount);

    uint32_t cbSlotCursor = 0;
    uint32_t currentDynOffset = static_cast<uint32_t>(frameSlot * m_maxDispatchesPerFrame * m_cbSlotSize);

    for (uint32_t d = 0; d < dispatchCount; ++d) {
        const nrd::DispatchDesc& dispatchDesc = dispatches[d];
        const nrd::PipelineDesc& pDesc = desc.pipelines[dispatchDesc.pipelineIndex];

        // Mise à jour du constant buffer dynamique si nécessaire
        if (dispatchDesc.constantBufferDataSize > 0 &&
            (!dispatchDesc.constantBufferDataMatchesPreviousDispatch || cbSlotCursor == 0)) {
            if (cbSlotCursor >= m_maxDispatchesPerFrame) {
                throw std::runtime_error("NRD constant buffer ring overflow!");
            }
            const vk::DeviceSize byteOffset =
                (static_cast<vk::DeviceSize>(frameSlot) * m_maxDispatchesPerFrame + cbSlotCursor) * m_cbSlotSize;
            std::memcpy(
                static_cast<uint8_t*>(m_cbMapped) + byteOffset,
                dispatchDesc.constantBufferData,
                dispatchDesc.constantBufferDataSize);
            currentDynOffset = static_cast<uint32_t>(byteOffset);
            ++cbSlotCursor;
        }

        // Allocation du DescriptorSet Set 0 pour ce dispatch
        vk::DescriptorSetLayout rawSet0Layout = *m_set0Layouts[dispatchDesc.pipelineIndex];
        vk::DescriptorSetAllocateInfo allocInfo{
            .descriptorPool = *m_framePools[frameSlot],
            .descriptorSetCount = 1,
            .pSetLayouts = &rawSet0Layout};
        m_frameSets[frameSlot].push_back(std::move(m_device->allocateDescriptorSets(allocInfo).front()));
        vk::DescriptorSet set0 = *m_frameSets[frameSlot].back();

        // Transitions automatiques via TrackedImage + écriture des descripteurs
        std::vector<vk::DescriptorImageInfo> imageInfos;
        imageInfos.reserve(dispatchDesc.resourcesNum);
        std::vector<vk::WriteDescriptorSet> writes;
        writes.reserve(dispatchDesc.resourcesNum);

        uint32_t resCursor = 0;
        for (uint32_t r = 0; r < pDesc.resourceRangesNum; ++r) {
            const nrd::ResourceRangeDesc& range = pDesc.resourceRanges[r];
            const bool isStorage = (range.descriptorType == nrd::DescriptorType::STORAGE_TEXTURE);
            const uint32_t baseBinding = (isStorage ? offsets.storageTextureAndBufferOffset : offsets.textureOffset)
                + desc.resourcesBaseRegisterIndex;

            for (uint32_t j = 0; j < range.descriptorsNum; ++j) {
                const nrd::ResourceDesc& resDesc = dispatchDesc.resources[resCursor++];
                TrackedImage* img = resolveResource(resDesc, rt);

                const vk::ImageLayout targetLayout = isStorage
                    ? vk::ImageLayout::eGeneral
                    : vk::ImageLayout::eShaderReadOnlyOptimal;
                const vk::AccessFlags2 targetAccess = isStorage
                    ? (vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite)
                    : vk::AccessFlagBits2::eShaderRead;

                img->transition(cmd, targetLayout, vk::PipelineStageFlagBits2::eComputeShader, targetAccess);

                imageInfos.push_back(vk::DescriptorImageInfo{
                    .imageView = *img->view,
                    .imageLayout = targetLayout});

                writes.push_back(vk::WriteDescriptorSet{
                    .dstSet = set0,
                    .dstBinding = baseBinding + j,
                    .descriptorCount = 1,
                    .descriptorType = isStorage ? vk::DescriptorType::eStorageImage : vk::DescriptorType::eSampledImage,
                    .pImageInfo = &imageInfos.back()});
            }
        }

        if (!writes.empty()) {
            m_device->updateDescriptorSets(writes, nullptr);
        }

        const vk::PipelineLayout pipelineLayout = *m_pipelineLayouts[dispatchDesc.pipelineIndex];
        cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *m_pipelines[dispatchDesc.pipelineIndex]);
        cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, pipelineLayout, desc.resourcesSpaceIndex, set0, nullptr);
        cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, pipelineLayout, desc.constantBufferAndSamplersSpaceIndex, *m_set1, currentDynOffset);

        cmd.dispatch(dispatchDesc.gridWidth, dispatchDesc.gridHeight, 1);
    }
}
