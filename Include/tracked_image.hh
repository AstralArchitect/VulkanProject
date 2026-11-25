#pragma once

#include "vulkan_utils.hpp"

struct TrackedImage {
    vk::raii::Image image = nullptr;
    vk::raii::DeviceMemory memory = nullptr;
    vk::raii::ImageView view = nullptr;

    vk::Format format = vk::Format::eUndefined;
    vk::Extent2D extent{0, 0};
    vk::ImageAspectFlags aspect = vk::ImageAspectFlagBits::eColor;
    uint32_t mipLevels = 1;

    vk::ImageLayout currentLayout = vk::ImageLayout::eUndefined;
    vk::PipelineStageFlags2 currentStage = vk::PipelineStageFlagBits2::eTopOfPipe;
    vk::AccessFlags2 currentAccess = {};

    bool isValid() const {
        return *image != nullptr && *view != nullptr;
    }

    void reset() {
        view = nullptr;
        image = nullptr;
        memory = nullptr;
        format = vk::Format::eUndefined;
        extent = vk::Extent2D{.width=0, .height=0};
        aspect = vk::ImageAspectFlagBits::eColor;
        mipLevels = 1;
        currentLayout = vk::ImageLayout::eUndefined;
        currentStage = vk::PipelineStageFlagBits2::eTopOfPipe;
        currentAccess = {};
    }

    void create(
        const vk::raii::Device& device,
        const vk::raii::PhysicalDevice& physicalDevice,
        vk::Extent2D imageExtent,
        vk::Format imageFormat,
        vk::ImageUsageFlags usage,
        vk::ImageAspectFlags aspectFlags = vk::ImageAspectFlagBits::eColor,
        vk::SampleCountFlagBits samples = vk::SampleCountFlagBits::e1,
        uint32_t mips = 1)
    {
        reset();
        format = imageFormat;
        extent = imageExtent;
        aspect = aspectFlags;
        mipLevels = mips;

        std::tie(image, memory) = VulkanUtils::createImage(
            device,
            physicalDevice,
            imageExtent.width,
            imageExtent.height,
            imageFormat,
            vk::ImageTiling::eOptimal,
            usage,
            vk::MemoryPropertyFlagBits::eDeviceLocal,
            samples,
            mips);

        view = VulkanUtils::createImageView(
            device,
            *image,
            imageFormat,
            aspectFlags,
            mips);
    }

    void transition(
        vk::raii::CommandBuffer& cmd,
        vk::ImageLayout newLayout,
        vk::PipelineStageFlags2 dstStage,
        vk::AccessFlags2 dstAccess,
        bool discardContents = false)
    {
        constexpr vk::AccessFlags2 kWriteAccessMask =
            vk::AccessFlagBits2::eShaderWrite |
            vk::AccessFlagBits2::eShaderStorageWrite |
            vk::AccessFlagBits2::eColorAttachmentWrite |
            vk::AccessFlagBits2::eDepthStencilAttachmentWrite |
            vk::AccessFlagBits2::eTransferWrite |
            vk::AccessFlagBits2::eMemoryWrite;

        const bool isReadOnly = (dstAccess & kWriteAccessMask) == vk::AccessFlags2{};
        const bool wasReadOnly = (currentAccess & kWriteAccessMask) == vk::AccessFlags2{};

        if (!discardContents &&
            currentLayout == newLayout &&
            isReadOnly &&
            wasReadOnly &&
            (currentStage & dstStage) == dstStage) {
            return;
        }

        vk::ImageLayout oldLayout = discardContents ? vk::ImageLayout::eUndefined : currentLayout;
        vk::PipelineStageFlags2 srcStage = currentStage;
        vk::AccessFlags2 srcAccess = currentAccess & kWriteAccessMask;

        vk::ImageMemoryBarrier2 barrier{
            .srcStageMask = srcStage,
            .srcAccessMask = srcAccess,
            .dstStageMask = dstStage,
            .dstAccessMask = dstAccess,
            .oldLayout = oldLayout,
            .newLayout = newLayout,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = *image,
            .subresourceRange = {
                .aspectMask = aspect,
                .baseMipLevel = 0,
                .levelCount = mipLevels,
                .baseArrayLayer = 0,
                .layerCount = 1}};

        vk::DependencyInfo depInfo{
            .dependencyFlags = {},
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = &barrier};
        cmd.pipelineBarrier2(depInfo);

        currentLayout = newLayout;
        currentStage = dstStage;
        currentAccess = dstAccess;
    }

    void overrideTrackedState(
        vk::ImageLayout layout,
        vk::PipelineStageFlags2 stage,
        vk::AccessFlags2 access)
    {
        currentLayout = layout;
        currentStage = stage;
        currentAccess = access;
    }
};
