#pragma once

#if defined(__INTELLISENSE__) || !defined(USE_CPP20_MODULES)
#define VULKAN_HPP_NO_STRUCT_CONSTRUCTORS
#include <vulkan/vulkan_raii.hpp>
#else
#define VULKAN_HPP_NO_STRUCT_CONSTRUCTORS
import vulkan_hpp;
#endif

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#define GLM_ENABLE_EXPERIMENTAL
#include <glm/gtx/hash.hpp>

#include <stdexcept>
#include <utility>
#include <vector>

namespace VulkanUtils {

    // Find a memory type that fits the properties and type filter
    inline uint32_t findMemoryType(uint32_t typeFilter, vk::MemoryPropertyFlags properties, vk::raii::PhysicalDevice const & physicalDevice) {
        vk::PhysicalDeviceMemoryProperties memProperties = physicalDevice.getMemoryProperties();
        for (uint32_t i = 0; i < memProperties.memoryTypeCount; i++) {
            if ((typeFilter & (1 << i)) && (memProperties.memoryTypes[i].propertyFlags & properties) == properties) {
                return i;
            }
        }
        throw std::runtime_error("failed to find suitable memory type!");
    }

    // Create a Vulkan buffer and allocate memory for it
    inline std::pair<vk::raii::Buffer, vk::raii::DeviceMemory> createBuffer(
        vk::raii::Device const &device,
        vk::raii::PhysicalDevice const &physicalDevice,
        vk::DeviceSize size,
        vk::BufferUsageFlags usage,
        vk::MemoryPropertyFlags properties)
    {
        vk::BufferCreateInfo bufferInfo{
            .size = size,
            .usage = usage,
            .sharingMode = vk::SharingMode::eExclusive
        };
        vk::raii::Buffer buffer(device, bufferInfo);

        vk::MemoryRequirements memRequirements = buffer.getMemoryRequirements();
        
        vk::MemoryAllocateFlagsInfo allocFlagsInfo;
        if (usage & vk::BufferUsageFlagBits::eShaderDeviceAddress) {
            allocFlagsInfo.flags = vk::MemoryAllocateFlagBits::eDeviceAddress;
        }

        vk::MemoryAllocateInfo allocInfo{
            .pNext = (usage & vk::BufferUsageFlagBits::eShaderDeviceAddress) ? &allocFlagsInfo : nullptr,
            .allocationSize = memRequirements.size,
            .memoryTypeIndex = findMemoryType(memRequirements.memoryTypeBits, properties, physicalDevice)
        };
        vk::raii::DeviceMemory bufferMemory(device, allocInfo);

        buffer.bindMemory(*bufferMemory, 0);

        return {std::move(buffer), std::move(bufferMemory)};
    }

    // Begin a one-time command buffer
    inline vk::raii::CommandBuffer beginSingleTimeCommands(
        vk::raii::Device const &device,
        vk::raii::CommandPool const &commandPool)
    {
        vk::CommandBufferAllocateInfo allocInfo{
            .commandPool = *commandPool,
            .level = vk::CommandBufferLevel::ePrimary,
            .commandBufferCount = 1
        };
        vk::raii::CommandBuffer commandBuffer = std::move(vk::raii::CommandBuffers(device, allocInfo).front());

        vk::CommandBufferBeginInfo beginInfo{.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit};
        commandBuffer.begin(beginInfo);

        return commandBuffer;
    }

    // End and submit a one-time command buffer
    inline void endSingleTimeCommands(
        vk::raii::CommandBuffer &&commandBuffer,
        vk::raii::Queue const &graphicsQueue)
    {
        commandBuffer.end();

        vk::SubmitInfo submitInfo{.commandBufferCount = 1, .pCommandBuffers = &*commandBuffer};
        graphicsQueue.submit(submitInfo, nullptr);
        graphicsQueue.waitIdle();
    }

    // Copy buffer data from source to destination
    inline void copyBuffer(
        vk::raii::Device const &device,
        vk::raii::CommandPool const &commandPool,
        vk::raii::Queue const &graphicsQueue,
        vk::raii::Buffer &srcBuffer,
        vk::raii::Buffer &dstBuffer,
        vk::DeviceSize size)
    {
        vk::raii::CommandBuffer commandCopyBuffer = beginSingleTimeCommands(device, commandPool);
        commandCopyBuffer.copyBuffer(*srcBuffer, *dstBuffer, vk::BufferCopy{.size = size});
        endSingleTimeCommands(std::move(commandCopyBuffer), graphicsQueue);
    }

    // Create a Vulkan image and allocate memory for it
    inline std::pair<vk::raii::Image, vk::raii::DeviceMemory> createImage(
        vk::raii::Device const &device,
        vk::raii::PhysicalDevice const &physicalDevice,
        uint32_t width,
        uint32_t height,
        vk::Format format,
        vk::ImageTiling tiling,
        vk::ImageUsageFlags usage,
        vk::MemoryPropertyFlags properties,
        vk::SampleCountFlagBits numSamples = vk::SampleCountFlagBits::e1,
        uint32_t mipLevels = 1)
    {
        if (static_cast<uint32_t>(numSamples) == 0) {
            numSamples = vk::SampleCountFlagBits::e1;
        }

        vk::ImageCreateInfo imageInfo{};
        imageInfo.imageType = vk::ImageType::e2D;
        imageInfo.format = format;
        imageInfo.extent = vk::Extent3D{width, height, 1};
        imageInfo.mipLevels = mipLevels;
        imageInfo.arrayLayers = 1;
        imageInfo.samples = numSamples;
        imageInfo.tiling = tiling;
        imageInfo.usage = usage;
        imageInfo.sharingMode = vk::SharingMode::eExclusive;
        imageInfo.initialLayout = vk::ImageLayout::eUndefined;

        vk::raii::Image image(device, imageInfo);

        vk::MemoryRequirements memRequirements = image.getMemoryRequirements();
        vk::MemoryAllocateInfo allocInfo{
            .allocationSize = memRequirements.size,
            .memoryTypeIndex = findMemoryType(memRequirements.memoryTypeBits, properties, physicalDevice)
        };
        vk::raii::DeviceMemory imageMemory(device, allocInfo);
        image.bindMemory(*imageMemory, 0);

        return {std::move(image), std::move(imageMemory)};
    }

    // Create an image view
    inline vk::raii::ImageView createImageView(
        vk::raii::Device const &device,
        vk::Image const &image,
        vk::Format format,
        vk::ImageAspectFlags aspectFlags,
        uint32_t mipLevels = 1,
        uint32_t baseMipLevel = 0)
    {
        vk::ImageViewCreateInfo viewInfo{
            .image = image,
            .viewType = vk::ImageViewType::e2D,
            .format = format,
            .subresourceRange = {
                .aspectMask = aspectFlags,
                .baseMipLevel = baseMipLevel,
                .levelCount = mipLevels,
                .baseArrayLayer = 0,
                .layerCount = 1
            }
        };
        return vk::raii::ImageView(device, viewInfo);
    }

    // Free function to transition an image layout (standard pipeline barrier)
    inline void transitionImageLayout(
        vk::raii::CommandBuffer &commandBuffer,
        vk::Image const &image,
        vk::ImageLayout oldLayout,
        vk::ImageLayout newLayout,
        uint32_t mipLevels = 1)
    {
        vk::ImageMemoryBarrier barrier{
            .oldLayout = oldLayout,
            .newLayout = newLayout,
            .srcQueueFamilyIndex = vk::QueueFamilyIgnored,
            .dstQueueFamilyIndex = vk::QueueFamilyIgnored,
            .image = image,
            .subresourceRange = {
                .aspectMask = vk::ImageAspectFlagBits::eColor,
                .baseMipLevel = 0,
                .levelCount = mipLevels,
                .baseArrayLayer = 0,
                .layerCount = 1
            }
        };

        vk::PipelineStageFlags sourceStage;
        vk::PipelineStageFlags destinationStage;

        if (oldLayout == vk::ImageLayout::eUndefined && newLayout == vk::ImageLayout::eTransferDstOptimal)
        {
            barrier.srcAccessMask = vk::AccessFlags{};
            barrier.dstAccessMask = vk::AccessFlagBits::eTransferWrite;

            sourceStage = vk::PipelineStageFlagBits::eTopOfPipe;
            destinationStage = vk::PipelineStageFlagBits::eTransfer;
        }
        else if (oldLayout == vk::ImageLayout::eTransferDstOptimal && newLayout == vk::ImageLayout::eShaderReadOnlyOptimal)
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

    // Find supported format from candidates
    inline vk::Format findSupportedFormat(
        vk::raii::PhysicalDevice const &physicalDevice,
        const std::vector<vk::Format> &candidates,
        vk::ImageTiling tiling,
        vk::FormatFeatureFlags features)
    {
        for (const auto format : candidates)
        {
            vk::FormatProperties props = physicalDevice.getFormatProperties(format);
            if (
                ((tiling == vk::ImageTiling::eLinear) && ((props.linearTilingFeatures & features) == features)) ||
                ((tiling == vk::ImageTiling::eOptimal) && ((props.optimalTilingFeatures & features) == features)))
            {
                return format;
            }
        }
        throw std::runtime_error("failed to find supported format!");
    }

    inline void copyBufferToImage(vk::raii::CommandBuffer &commandBuffer, const vk::raii::Buffer &buffer, vk::raii::Image &image, uint32_t width, uint32_t height)
    {
        vk::BufferImageCopy region{.bufferOffset = 0,
                                .bufferRowLength = 0,
                                .bufferImageHeight = 0,
                                .imageSubresource = {.aspectMask = vk::ImageAspectFlagBits::eColor,
                                                        .mipLevel = 0,
                                                        .baseArrayLayer = 0,
                                                        .layerCount = 1},
                                .imageOffset = {0, 0, 0},
                                .imageExtent = {width, height, 1}};

        commandBuffer.copyBufferToImage(buffer, image, vk::ImageLayout::eTransferDstOptimal, region);
    }

    inline vk::TransformMatrixKHR glmToVkTransformMatrix(const glm::mat4& matrix) {
        vk::TransformMatrixKHR transform;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 4; ++c) {
                transform.matrix[r][c] = matrix[c][r]; // Transpose pour le format row-major
            }
        }
        return transform;
    }

    [[nodiscard]] vk::raii::ShaderModule createShaderModule(const std::vector<char>& code, const vk::raii::Device &device);

    std::vector<char> readFile(const std::string& filename);

    struct HDRImageData {
        int width = 0;
        int height = 0;
        int channels = 0;
        std::vector<float> pixels; // Données float 32 bits (RGBA)
    };

    struct BackgroundTexture {
        vk::raii::Image image = nullptr;
        vk::raii::DeviceMemory imageMemory = nullptr;
        vk::raii::ImageView imageView = nullptr;
        vk::raii::ImageView mip0CubeView = nullptr;
        vk::raii::Sampler sampler = nullptr;

        // Vues de stockage 2DArray par Mip Level pour le Compute Shader
        std::vector<vk::raii::ImageView> mipViews;

        // Ressources du Pipeline Compute pour le pré-filtrage
        vk::raii::DescriptorPool computeDescriptorPool = nullptr;
        vk::raii::DescriptorSetLayout computeDescriptorSetLayout = nullptr;
        vk::raii::PipelineLayout computePipelineLayout = nullptr;
        vk::raii::Pipeline computePipeline = nullptr;
        std::vector<vk::raii::DescriptorSet> computeDescriptorSets;

        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t mipLevels = 2;
        glm::vec3 sunDir = glm::vec3(0.0f, 0.5f, 1.0f);

        void create(
            const vk::raii::Device& device,
            const vk::raii::PhysicalDevice& physicalDevice,
            const vk::raii::CommandPool& commandPool,
            const vk::raii::Queue& graphicsQueue,
            const vk::raii::DescriptorSetLayout& cameraSetLayout,
            uint32_t cubeMapSize = 128,
            vk::Format format = vk::Format::eR16G16B16A16Sfloat,
            const std::string& shaderSpvPath = "builddir/sky_prefilter.spv");

        void update(
            const vk::raii::CommandBuffer& cmd,
            const vk::raii::DescriptorSet& cameraDescriptorSet);

        void cleanup() {
            computeDescriptorSets.clear();
            computePipeline = nullptr;
            computePipelineLayout = nullptr;
            computeDescriptorSetLayout = nullptr;
            computeDescriptorPool = nullptr;
            mipViews.clear();
            sampler = nullptr;
            mip0CubeView = nullptr;
            imageView = nullptr;
            image = nullptr;
            imageMemory = nullptr;
        }
    };

    void generateMipmaps(
        const vk::raii::PhysicalDevice& physicalDevice,
        vk::raii::CommandBuffer& commandBuffer,
        vk::raii::Image& image,
        vk::Format imageFormat,
        int32_t texWidth,
        int32_t texHeight,
        uint32_t mipLevels);

    BackgroundTexture createProceduralSkyCubemap(
        const vk::raii::Device& device,
        const vk::raii::PhysicalDevice& physicalDevice,
        const vk::raii::CommandPool& commandPool,
        const vk::raii::Queue& graphicsQueue,
        const vk::raii::DescriptorSetLayout& cameraSetLayout,
        uint32_t cubeMapSize = 128,
        vk::Format format = vk::Format::eR16G16B16A16Sfloat);

}