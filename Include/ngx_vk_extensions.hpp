#pragma once
#include <cstring>
#include <string>
#include <vector>
#include <vulkan/vulkan.h>

#ifdef ENABLE_DLSS
#include <nvsdk_ngx.h>
#include <nvsdk_ngx_vk.h>
#include <nvsdk_ngx_defs_dlssd.h>
#endif

namespace NgxVkHelpers {

// Identifiant projet arbitraire (UUID v4) pour NGX Init_with_ProjectID
inline constexpr const char* kProjectId = "a0f57b54-1daf-4934-90ae-c4035c19df04";
inline constexpr const wchar_t* kDataPath = L"./ngx_logs";

// Chemin vers libnvidia-ngx-dlssd.so.* ("dev" affiche l'overlay debug NVIDIA, "rel" pour release)
inline constexpr const wchar_t* kDlssSearchPaths[] = {
#ifndef NDEBUG
    L"./third_party/dlss/lib/Linux_x86_64/dev",
#endif
    L"./third_party/dlss/lib/Linux_x86_64/rel",
    L"."
};

#ifdef ENABLE_DLSS
inline NVSDK_NGX_FeatureDiscoveryInfo makeDlssdDiscoveryInfo(NVSDK_NGX_FeatureCommonInfo& commonInfo) {
    commonInfo = {};
    commonInfo.PathListInfo.Path = kDlssSearchPaths;
    commonInfo.PathListInfo.Length = static_cast<unsigned int>(std::size(kDlssSearchPaths));

    NVSDK_NGX_FeatureDiscoveryInfo info{};
    info.SDKVersion = NVSDK_NGX_Version_API;
    info.FeatureID = NVSDK_NGX_Feature_RayReconstruction;
    info.Identifier.IdentifierType = NVSDK_NGX_Application_Identifier_Type_Project_Id;
    info.Identifier.v.ProjectDesc.ProjectId = kProjectId;
    info.Identifier.v.ProjectDesc.EngineType = NVSDK_NGX_ENGINE_TYPE_CUSTOM;
    info.Identifier.v.ProjectDesc.EngineVersion = "1.0.0";
    info.ApplicationDataPath = kDataPath;
    info.FeatureInfo = &commonInfo;
    return info;
}
#endif

inline void appendRequiredInstanceExtensions(std::vector<std::string>& outStorage, std::vector<const char*>& extensions) {
#ifdef ENABLE_DLSS
    NVSDK_NGX_FeatureCommonInfo commonInfo{};
    auto discovery = makeDlssdDiscoveryInfo(commonInfo);

    uint32_t extCount = 0;
    VkExtensionProperties* extProps = nullptr;
    if (NVSDK_NGX_SUCCEED(NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements(&discovery, &extCount, &extProps))) {
        outStorage.reserve(outStorage.size() + extCount);
        for (uint32_t i = 0; i < extCount; ++i) {
            bool already = false;
            for (const char* existing : extensions) {
                if (std::strcmp(existing, extProps[i].extensionName) == 0) { already = true; break; }
            }
            if (!already) {
                outStorage.emplace_back(extProps[i].extensionName);
                extensions.push_back(outStorage.back().c_str());
            }
        }
    }
#else
    (void)outStorage; (void)extensions;
#endif
}

// Retourne true si toutes les extensions device demandées par DLSS-RR sont supportées par ce GPU
inline bool appendSupportedDeviceExtensions(
    VkInstance instance,
    VkPhysicalDevice physicalDevice,
    const std::vector<VkExtensionProperties>& availableExts,
    std::vector<std::string>& outStorage,
    std::vector<const char*>& deviceExtensions)
{
#ifdef ENABLE_DLSS
    NVSDK_NGX_FeatureCommonInfo commonInfo{};
    auto discovery = makeDlssdDiscoveryInfo(commonInfo);

    uint32_t extCount = 0;
    VkExtensionProperties* extProps = nullptr;
    if (NVSDK_NGX_FAILED(NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements(instance, physicalDevice, &discovery, &extCount, &extProps))) {
        return false;
    }

    // Vérifier d'abord que le GPU supporte TOUTES les extensions demandées (sinon fallback non-DLSS)
    for (uint32_t i = 0; i < extCount; ++i) {
        bool supported = false;
        for (const auto& avail : availableExts) {
            if (std::strcmp(avail.extensionName, extProps[i].extensionName) == 0) { supported = true; break; }
        }
        if (!supported) return false;
    }

    outStorage.reserve(outStorage.size() + extCount);
    for (uint32_t i = 0; i < extCount; ++i) {
        bool already = false;
        for (const char* existing : deviceExtensions) {
            if (std::strcmp(existing, extProps[i].extensionName) == 0) { already = true; break; }
        }
        if (!already) {
            outStorage.emplace_back(extProps[i].extensionName);
            deviceExtensions.push_back(outStorage.back().c_str());
        }
    }
    return true;
#else
    (void)instance; (void)physicalDevice; (void)availableExts; (void)outStorage; (void)deviceExtensions;
    return false;
#endif
}

} // namespace NgxVkHelpers