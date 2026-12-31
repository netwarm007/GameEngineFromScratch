#pragma once
/*
 * Backend-neutral vocabulary for multi-stage compute (K-39 P1).
 *
 * A compute pass is an ordered list of stages. Each stage names a pipeline,
 * the typed storage resources it touches and the extent it covers; a backend
 * maps that onto its own descriptor, barrier and dispatch model. The BRDF
 * integrator stays the single-stage case of this vocabulary.
 */
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "cbuffer.h"

namespace My {
// Storage slots are the u-register range shared by every stage of one pass.
constexpr uint32_t kMaxComputeStorageSlots = 8;
// HLSL caps a thread group at 1024 threads; a device may cap lower.
constexpr uint32_t kMaxComputeThreadGroupThreads = 1024;
// Dispatch group limits used by the shared pre-check. These are the
// conservative defaults: D3D12 allows X up to 2^31-1 and Y/Z up to 65535, but a
// Vulkan device may legally report only 65535 on every axis, and the engine
// cannot know the active device from here. Backends that can query the device
// must tighten or relax this themselves (the Vulkan path checks
// VkPhysicalDeviceLimits::maxComputeWorkGroupCount per dispatch); this constant
// only ever rejects a grid that no supported device could launch.
constexpr uint32_t kMaxComputeGroupsX = 65535u;
constexpr uint32_t kMaxComputeGroupsYZ = 65535u;
// Upper bound for one engine-owned storage buffer. This is an engine-side ceiling
// that makes a nonsensical size fail in the shared contract instead of inside a
// backend allocation; it is NOT a promise that every device accepts 64 MB.
// Vulkan's conformant minimum for maxStorageBufferRange is only 131072 bytes, so
// a backend that can query the device must clamp per allocation the same way the
// dispatch limits are checked per dispatch (recorded as an open item).
constexpr uint32_t kMaxComputeBufferBytes = 64u * 1024u * 1024u;

// Access a stage performs on a storage binding. WriteOnly mirrors the legacy
// BindTextureForWrite contract; ReadWrite is what a stage needs when it folds
// a previous stage's output back into the same resource.
enum class ComputeAccess : uint8_t { WriteOnly = 0, ReadWrite = 1 };

// Element type the shared HLSL declares for a storage resource
// (RWTexture2D<float>, <float2> or <float4>). Keeping the set explicit makes a
// backend that cannot map one report it instead of writing a type the shader
// did not declare.
enum class ComputeStorageType : uint8_t {
    Unsupported = 0,
    Float1 = 1,
    Float2 = 2,
    Float4 = 3
};

inline ComputeStorageType GetComputeStorageType(const PIXEL_FORMAT format) {
    switch (format) {
        case PIXEL_FORMAT::R32:
            return ComputeStorageType::Float1;
        case PIXEL_FORMAT::RG32:
            return ComputeStorageType::Float2;
        case PIXEL_FORMAT::RGBA32:
            return ComputeStorageType::Float4;
        default:
            return ComputeStorageType::Unsupported;
    }
}

// A typed storage buffer a stage can read and write (K-39 P1.3). `handle` is the
// backend resource (D3D12: ID3D12Resource*), `stride` is the element size of the
// structured view and `count` the number of elements. The engine keeps `size`
// so a readback can be checked against what was allocated.
struct ComputeBuffer {
    std::uint64_t handle = 0;
    std::uint32_t stride = 0;
    std::uint32_t count = 0;
    std::uint32_t size = 0;

    bool Valid() const {
        // The product must be computed in 64 bits. stride, count and size are all
        // uint32, so `size == stride * count` in 32-bit arithmetic wraps: with
        // stride=4, count=0x40000001, size=4 the product folds back to 4 and the
        // descriptor would pass the contract while claiming 1,073,741,829 elements,
        // which the D3D12 UAV then writes past the allocation (PM #166 review).
        const uint64_t bytes = static_cast<uint64_t>(stride) * count;
        return handle && stride >= 4 && (stride % 4) == 0 && count &&
               bytes == size && bytes <= kMaxComputeBufferBytes;
    }
};

struct ComputeBinding {
    // Exactly one of these is set: a stage binds a texture slot or a buffer slot.
    Texture2D* texture = nullptr;
    ComputeBuffer* buffer = nullptr;
    uint32_t slot = 0;
    ComputeAccess access = ComputeAccess::WriteOnly;
};

struct ComputeStage {
    std::string pipelineStateName;
    // Thread group size declared by the stage's entry point.
    std::array<uint32_t, 3> threadGroupSize{{1, 1, 1}};
    // Threads the stage covers, not dispatch groups: a 7x3 extent with a
    // 4x4x1 group dispatches 2x1x1 groups.
    std::array<uint32_t, 3> extent{{0, 0, 1}};
    std::vector<ComputeBinding> bindings;
};

// Dispatch group counts needed to cover the stage extent.
inline std::array<uint32_t, 3> ComputeGroupCount(const ComputeStage& stage) {
    std::array<uint32_t, 3> groups{{1, 1, 1}};
    for (size_t axis = 0; axis < 3; ++axis) {
        const auto size = stage.threadGroupSize[axis] ? stage.threadGroupSize[axis] : 1u;
        const auto extent = stage.extent[axis] ? stage.extent[axis] : 1u;
        groups[axis] = static_cast<uint32_t>((extent + size - 1) / size);
    }
    return groups;
}

// Returns an empty string when every stage can be dispatched, otherwise the
// first reason it cannot. Rules here are backend-independent so a mistake is
// reported the same way on every platform.
inline std::string ValidateComputeStages(const std::vector<ComputeStage>& stages) {
    if (stages.empty()) {
        return "the compute pass has no stage";
    }
    std::array<ComputeStorageType, kMaxComputeStorageSlots> slotTypes{};
    std::array<bool, kMaxComputeStorageSlots> slotTaken{};
    // A storage slot is claimed by a resource identity. For a texture that is the
    // Texture2D itself (one object, one handler); for a buffer the device-level
    // identity is its handle, because the same handle wrapped in a second
    // ComputeBuffer object is still the same resource and would still get two UAVs
    // (PM #166 review, requirement two).
    struct SlotIdentity {
        const void* object = nullptr;
        std::uint64_t handle = 0;
        bool byHandle = false;
    };
    std::array<SlotIdentity, kMaxComputeStorageSlots> slotResource{};
    for (size_t index = 0; index < stages.size(); ++index) {
        const auto& stage = stages[index];
        const std::string at = "stage " + std::to_string(index) + ": ";
        if (stage.pipelineStateName.empty()) {
            return at + "names no pipeline";
        }
        if (stage.bindings.empty()) {
            return at + "declares no storage binding";
        }
        uint64_t threads = 1;
        for (const auto size : stage.threadGroupSize) {
            if (!size || size > kMaxComputeThreadGroupThreads) {
                return at + "thread group axis is out of range";
            }
            threads *= size;
        }
        if (threads > kMaxComputeThreadGroupThreads) {
            return at + "thread group exceeds 1024 threads";
        }
        const auto groups = ComputeGroupCount(stage);
        for (size_t axis = 0; axis < 3; ++axis) {
            if (!stage.extent[axis]) {
                return at + "extent is zero on axis " + std::to_string(axis);
            }
            const auto limit = axis ? kMaxComputeGroupsYZ : kMaxComputeGroupsX;
            if (groups[axis] > limit) {
                return at + "dispatch exceeds the group limit on axis " +
                       std::to_string(axis);
            }
        }
        std::array<bool, kMaxComputeStorageSlots> seen{};
        std::array<bool, kMaxComputeStorageSlots> slotIsBuffer{};
        for (const auto& binding : stage.bindings) {
            if (binding.slot >= kMaxComputeStorageSlots) {
                return at + "storage slot is out of range";
            }
            if (binding.texture && binding.buffer) {
                return at + "binds slot " + std::to_string(binding.slot) +
                       " as both a texture and a buffer";
            }
            if (!binding.texture && !binding.buffer) {
                return at + "binds slot " + std::to_string(binding.slot) +
                       " with no resource";
            }
            if (seen[binding.slot]) {
                return at + "binds slot " + std::to_string(binding.slot) +
                       " twice in one stage";
            }
            seen[binding.slot] = true;
            // One resource may not sit on two slots of the same pass: both
            // backends would build two UAVs for it, so the last writer wins and
            // no layer states that. A ping-pong chain uses distinct resources.
            SlotIdentity here;
            here.object = binding.texture
                ? static_cast<const void*>(binding.texture)
                : static_cast<const void*>(binding.buffer);
            here.byHandle = !binding.texture;
            here.handle = binding.buffer ? binding.buffer->handle : 0;
            for (uint32_t prior = 0; prior < kMaxComputeStorageSlots; ++prior) {
                const auto& prev = slotResource[prior];
                if (prior == binding.slot || !prev.object) continue;
                const bool same = (here.byHandle && prev.byHandle &&
                                   here.handle && prev.handle)
                    ? (prev.handle == here.handle)
                    : (prev.object == here.object);
                if (same) {
                    return at + "binds the same resource to slots " +
                           std::to_string(prior) + " and " +
                           std::to_string(binding.slot);
                }
            }
            slotResource[binding.slot] = here;
            if (binding.buffer) {
                if (!binding.buffer->Valid()) {
                    return at + "buffer on slot " + std::to_string(binding.slot) +
                           " is not a valid typed storage buffer";
                }
                if (slotTaken[binding.slot] && !slotIsBuffer[binding.slot]) {
                    return at + "changes slot " + std::to_string(binding.slot) +
                           " from a texture to a buffer between stages";
                }
                slotIsBuffer[binding.slot] = true;
                slotTaken[binding.slot] = true;
                continue;
            }
            const auto type = GetComputeStorageType(binding.texture->pixel_format);
            if (type == ComputeStorageType::Unsupported) {
                return at + "storage texture on slot " +
                       std::to_string(binding.slot) +
                       " is not a supported float format";
            }
            if (!binding.texture->width || !binding.texture->height) {
                return at + "storage texture on slot " +
                       std::to_string(binding.slot) + " is not allocated";
            }
            if (stage.extent[0] > binding.texture->width ||
                stage.extent[1] > binding.texture->height) {
                return at + "extent is outside storage texture on slot " +
                       std::to_string(binding.slot);
            }
            if (slotTaken[binding.slot] && slotIsBuffer[binding.slot]) {
                return at + "changes slot " + std::to_string(binding.slot) +
                       " from a buffer to a texture between stages";
            }
            // A u-register keeps its declared element type for the whole pass:
            // the root signature is per pipeline while the table is shared.
            if (slotTaken[binding.slot] && slotTypes[binding.slot] != type) {
                return at + "changes the element type of slot " +
                       std::to_string(binding.slot) + " between stages";
            }
            slotTaken[binding.slot] = true;
            slotTypes[binding.slot] = type;
        }
    }
    return {};
}
}  // namespace My
