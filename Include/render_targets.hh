#pragma once

#include <algorithm>
#include <cmath>

#include "tracked_image.hh"
#include "vulkan/vulkan.hpp"

// Centralise toutes les images intermédiaires du pipeline de rendu.
// Sépare explicitement renderExtent (résolution de rendu interne, ex. DLSS Quality)
// de displayExtent (résolution de la fenêtre / swapchain).
struct RenderTargets {
    vk::Extent2D renderExtent{0, 0};
    vk::Extent2D displayExtent{0, 0};

    // --- G-Buffer & éclairage direct (produits par la passe géométrie à renderExtent) ---
    TrackedImage directLighting;  // SV_Target0 (direct HDR + ciel)
    TrackedImage depth;           // Depth buffer (D32_SFLOAT)
    TrackedImage albedoMetallic;  // SV_Target1 (rgb = albedo, a = metallic)
    TrackedImage normal;          // SV_Target2 (rgb = normal, a = gi.x temporaire)
    TrackedImage roughness;       // SV_Target3 (r = roughness, g/b = gi.yz temporaire)
    TrackedImage motionVectors;   // SV_Target4 (rg = motion vectors écran)
    TrackedImage rayLength;       // SV_Target5 (r = longueur de rayon spéculaire)

    // --- Signaux Ray-Tracing bruts ---
    TrackedImage rawSpecular;     // Sortie de reflections.slang

    TrackedImage rawDiffuseGI;
    TrackedImage viewZ;
    TrackedImage normalRoughness;

    TrackedImage denoisedDiffuseGI;

    // --- Ombres directionnelles (NRD SIGMA_SHADOW_TRANSLUCENCY) ---
    TrackedImage rawShadowPenumbra;      // IN_PENUMBRA (R16_SFLOAT)
    TrackedImage rawShadowTranslucency;  // IN_TRANSLUCENCY (RGBA8_UNORM)
    TrackedImage denoisedShadow;         // OUT_SHADOW_TRANSLUCENCY (RGBA8_UNORM, historique SIGMA)

    // --- Scène HDR composée (Opaques -> copie mipmappée pour réfraction -> Transmissifs -> Tonemap) ---
    TrackedImage opaqueSceneHDR;         // HDR linéaire (RGBA16_SFLOAT)
    TrackedImage backgroundHDR;          // Pyramide gaussienne HDR pour la passe transmissive (RGBA16_SFLOAT)
    TrackedImage backgroundHDRScratch;   // Tampon intermédiaire séparable H/V pour le flou des mipmaps
    std::vector<vk::raii::ImageView> backgroundHDRMipViews;
    std::vector<vk::raii::ImageView> backgroundHDRScratchMipViews;

    void create(
        const vk::raii::Device& device,
        const vk::raii::PhysicalDevice& physicalDevice,
        vk::Extent2D renderExt,
        vk::Extent2D displayExt,
        vk::Format colorFormat,
        vk::Format gbufferFormat,
        vk::Format depthFormat,
        vk::SampleCountFlagBits msaaSamples = vk::SampleCountFlagBits::e1)
    {
        reset();
        renderExtent = renderExt;
        displayExtent = displayExt;

        const vk::ImageUsageFlags directUsage =
            vk::ImageUsageFlagBits::eColorAttachment |
            vk::ImageUsageFlagBits::eSampled;

        const vk::ImageUsageFlags gbufferUsage =
            vk::ImageUsageFlagBits::eColorAttachment |
            vk::ImageUsageFlagBits::eSampled |
            vk::ImageUsageFlagBits::eStorage |
            vk::ImageUsageFlagBits::eTransferSrc;

        const vk::ImageUsageFlags depthUsage =
            vk::ImageUsageFlagBits::eDepthStencilAttachment |
            vk::ImageUsageFlagBits::eSampled |
            vk::ImageUsageFlagBits::eTransferSrc;

        const vk::ImageUsageFlags rtRawUsage =
            vk::ImageUsageFlagBits::eStorage |
            vk::ImageUsageFlagBits::eSampled;

        directLighting.create(device, physicalDevice, renderExt, colorFormat, directUsage, vk::ImageAspectFlagBits::eColor, msaaSamples);
        depth.create(device, physicalDevice, renderExt, depthFormat, depthUsage, vk::ImageAspectFlagBits::eDepth, msaaSamples);

        albedoMetallic.create(device, physicalDevice, renderExt, gbufferFormat, gbufferUsage, vk::ImageAspectFlagBits::eColor, msaaSamples);
        normal.create(device, physicalDevice, renderExt, gbufferFormat, gbufferUsage, vk::ImageAspectFlagBits::eColor, msaaSamples);
        roughness.create(device, physicalDevice, renderExt, gbufferFormat, gbufferUsage, vk::ImageAspectFlagBits::eColor, msaaSamples);
        motionVectors.create(device, physicalDevice, renderExt, gbufferFormat, gbufferUsage, vk::ImageAspectFlagBits::eColor, msaaSamples);
        rayLength.create(device, physicalDevice, renderExt, gbufferFormat, gbufferUsage, vk::ImageAspectFlagBits::eColor, msaaSamples);

        rawSpecular.create(device, physicalDevice, renderExt, gbufferFormat, rtRawUsage, vk::ImageAspectFlagBits::eColor, vk::SampleCountFlagBits::e1);

        rawDiffuseGI.create(device, physicalDevice, renderExt, vk::Format::eR16G16B16A16Sfloat, vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled, vk::ImageAspectFlagBits::eColor, vk::SampleCountFlagBits::e1);
        viewZ.create(device, physicalDevice, renderExt, vk::Format::eR32Sfloat, vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled, vk::ImageAspectFlagBits::eColor, vk::SampleCountFlagBits::e1);
        normalRoughness.create(device, physicalDevice, renderExt, vk::Format::eA2B10G10R10UnormPack32, vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled, vk::ImageAspectFlagBits::eColor, vk::SampleCountFlagBits::e1);
        
        denoisedDiffuseGI.create(device, physicalDevice, renderExt, vk::Format::eR16G16B16A16Sfloat, vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled, vk::ImageAspectFlagBits::eColor, vk::SampleCountFlagBits::e1);
        
        rawShadowPenumbra.create(device, physicalDevice, renderExt, vk::Format::eR16Sfloat, vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled, vk::ImageAspectFlagBits::eColor, vk::SampleCountFlagBits::e1);
        rawShadowTranslucency.create(device, physicalDevice, renderExt, vk::Format::eR8G8B8A8Unorm, vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled, vk::ImageAspectFlagBits::eColor, vk::SampleCountFlagBits::e1);
        denoisedShadow.create(device, physicalDevice, renderExt, vk::Format::eR8G8B8A8Unorm, vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled, vk::ImageAspectFlagBits::eColor, vk::SampleCountFlagBits::e1);

        opaqueSceneHDR.create(
            device,
            physicalDevice,
            renderExt,
            vk::Format::eR16G16B16A16Sfloat,
            vk::ImageUsageFlagBits::eStorage |
                vk::ImageUsageFlagBits::eSampled |
                vk::ImageUsageFlagBits::eColorAttachment |
                vk::ImageUsageFlagBits::eTransferSrc,
            vk::ImageAspectFlagBits::eColor,
            vk::SampleCountFlagBits::e1,
            1);

        uint32_t bgMips = 1;
        const uint32_t maxDim = std::max(renderExt.width, renderExt.height);
        if (maxDim > 0) {
            const uint32_t fullMips = static_cast<uint32_t>(std::floor(std::log2(maxDim))) + 1u;
            bgMips = std::min(5u, std::max(1u, fullMips));
        }

        backgroundHDR.create(
            device,
            physicalDevice,
            renderExt,
            vk::Format::eR16G16B16A16Sfloat,
            vk::ImageUsageFlagBits::eStorage |
                vk::ImageUsageFlagBits::eSampled |
                vk::ImageUsageFlagBits::eTransferDst |
                vk::ImageUsageFlagBits::eTransferSrc,
            vk::ImageAspectFlagBits::eColor,
            vk::SampleCountFlagBits::e1,
            bgMips);

        backgroundHDRScratch.create(
            device,
            physicalDevice,
            renderExt,
            vk::Format::eR16G16B16A16Sfloat,
            vk::ImageUsageFlagBits::eStorage |
                vk::ImageUsageFlagBits::eSampled,
            vk::ImageAspectFlagBits::eColor,
            vk::SampleCountFlagBits::e1,
            bgMips);

        backgroundHDRMipViews.reserve(bgMips);
        backgroundHDRScratchMipViews.reserve(bgMips);
        for (uint32_t mip = 0; mip < bgMips; ++mip) {
            backgroundHDRMipViews.push_back(VulkanUtils::createImageView(
                device, *backgroundHDR.image, vk::Format::eR16G16B16A16Sfloat,
                vk::ImageAspectFlagBits::eColor, 1, mip));
            backgroundHDRScratchMipViews.push_back(VulkanUtils::createImageView(
                device, *backgroundHDRScratch.image, vk::Format::eR16G16B16A16Sfloat,
                vk::ImageAspectFlagBits::eColor, 1, mip));
        }
    }

    void reset() {
        backgroundHDRScratchMipViews.clear();
        backgroundHDRMipViews.clear();
        backgroundHDRScratch.reset();
        backgroundHDR.reset();
        opaqueSceneHDR.reset();
        denoisedShadow.reset();
        rawShadowTranslucency.reset();
        rawShadowPenumbra.reset();
        normalRoughness.reset();
        viewZ.reset();
        rawDiffuseGI.reset();
        rawSpecular.reset();
        rayLength.reset();
        motionVectors.reset();
        roughness.reset();
        normal.reset();
        albedoMetallic.reset();
        depth.reset();
        directLighting.reset();
        denoisedDiffuseGI.reset();
        renderExtent = vk::Extent2D{.width=0, .height=0};
        displayExtent = vk::Extent2D{.width=0, .height=0};
    }
};
