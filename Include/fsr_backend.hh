#pragma once

#include <memory>
#include <string>

#include "reconstruction_backend.hh"

enum class FsrVersion : int {
    FSR3 = 0,
    FSR4 = 1,
};

enum class FsrQualityMode : int {
    NativeAA = 0,
    Quality = 1,
    Balanced = 2,
    Performance = 3,
    UltraPerformance = 4,
};

class FsrBackend final : public IReconstructionBackend {
public:
    FsrBackend(
        vk::raii::Device& device,
        vk::raii::PhysicalDevice& physicalDevice,
        vk::raii::CommandPool& commandPool,
        vk::raii::Queue& graphicsQueue,
        FsrVersion version,
        FsrQualityMode quality);
    ~FsrBackend() override;

    FsrBackend(const FsrBackend&) = delete;
    FsrBackend& operator=(const FsrBackend&) = delete;

    const char* getName() const override;
    bool isAvailable() const override;
    std::string getRuntimeVersion() const;
    FsrVersion getVersion() const { return m_version; }

    vk::Extent2D queryOptimalRenderExtent(vk::Extent2D displayExtent) const;
    FsrQualityMode getQualityMode() const { return m_quality; }
    void setQualityMode(FsrQualityMode quality) { m_quality = quality; }
    bool consumeConfigChanged();
    void resetHistory();

    // Returns the SDK's pixel-space Halton offset for the current frame.
    bool getJitterOffset(
        vk::Extent2D renderExtent,
        vk::Extent2D displayExtent,
        uint32_t frameCounter,
        glm::vec2& offset) const;

    void resize(
        vk::Extent2D renderExtent,
        vk::Extent2D displayExtent,
        const RenderTargets& rt,
        uint32_t swapchainImageCount) override;

    void updateFrameConstants(const FrameContext& ctx) override;

    // Compose the opaque HDR image with the existing modular denoisers.
    void execute(
        vk::raii::CommandBuffer& cmd,
        const FrameContext& ctx,
        RenderTargets& rt) override;

    // Upscale the composed opaque + transmissive HDR image.
    void postTransmissivePass(
        vk::raii::CommandBuffer& cmd,
        const FrameContext& ctx,
        RenderTargets& rt) override;

    TrackedImage* getTonemapSource(RenderTargets& rt) override;

    void renderDebugUI() override;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
    FsrVersion m_version;
    FsrQualityMode m_quality;
    bool m_configChangedFromUI = false;
};
