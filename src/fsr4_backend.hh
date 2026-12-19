#pragma once

#include <cstdint>
#include <string>

#include "fsr_backend.hh"

// Opaque FSR 4 provider state. The implementation lives in a separate
// translation unit so its SDK headers never coexist with the FSR 3 headers.
struct Fsr4State;

Fsr4State* createFsr4State(
    vk::raii::Device& device,
    vk::raii::PhysicalDevice& physicalDevice,
    vk::Extent2D renderExtent,
    vk::Extent2D displayExtent);
void destroyFsr4State(Fsr4State* state);

std::string fsr4ProviderVersion(const Fsr4State* state);
bool fsr4GetJitterOffset(
    Fsr4State* state,
    vk::Extent2D renderExtent,
    vk::Extent2D displayExtent,
    uint32_t frameCounter,
    glm::vec2& offset);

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
    bool reset);
