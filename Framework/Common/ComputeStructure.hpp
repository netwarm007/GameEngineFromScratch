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
// Per-axis dispatch group limits (the tightest across the supported backends).
constexpr uint32_t kMaxComputeGroupsX = 0x7fffffffu;
constexpr uint32_t kMaxComputeGroupsYZ = 65535u;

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

struct ComputeBinding {
    Texture2D* texture = nullptr;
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
        for (const auto& binding : stage.bindings) {
            if (binding.slot >= kMaxComputeStorageSlots) {
                return at + "storage slot is out of range";
            }
            if (!binding.texture) {
                return at + "binding on slot " + std::to_string(binding.slot) +
                       " has no texture";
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
            if (seen[binding.slot]) {
                return at + "binds slot " + std::to_string(binding.slot) +
                       " twice in one stage";
            }
            seen[binding.slot] = true;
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
