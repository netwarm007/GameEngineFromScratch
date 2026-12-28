#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "Scene.hpp"
#include "cbuffer.h"

namespace My {
struct SkinnedVertexStreams;
struct DrawFrameContext : PerFrameConstants, frame_textures {};

struct DrawBatchContext : PerBatchConstants {
    int32_t batchIndex{0};
    uint32_t meshLOD{0};
    // Material opts into double-sided rendering (thin-shell / mixed-winding
    // geometry); the backend DrawBatch switches to the double-sided PBR pipeline
    // for this batch only (k52-s6b).
    bool doubleSided{false};
    // Material opts into NPR cel shading + inverted-hull outline (k52-s6b); the
    // backend DrawBatch draws the NPR base pass plus an outline pass.
    bool npr{false};
    std::shared_ptr<SceneGeometryNode> node;
    material_textures material;
    std::shared_ptr<SkinnedVertexStreams> skinnedVertices;
    std::shared_ptr<const std::vector<std::array<float, 16>>>
        vegetationInstanceTransforms;

    virtual ~DrawBatchContext() = default;
};

struct InstanceTransformRange {
    uint32_t offset{0};
    uint32_t count{1};

    bool operator==(const InstanceTransformRange&) const = default;
};

struct Frame : global_textures {
    int32_t frameIndex{0};
    DrawFrameContext frameContext;
    std::vector<std::shared_ptr<DrawBatchContext>> batchContexts;
    LightInfo lightInfo;
    Vector3f clearColor {0.2f, 0.3f, 0.4f};
    // Borrowed from GraphicsManager; depth and MSAA targets are shared by frames.
    std::vector<Texture2D> colorTextures;
    Texture2D depthTexture;
    intptr_t frameBuffer{0};
    bool renderToTexture = false;
    bool enableMSAA = false;
    bool clearRT = true;
    std::shared_ptr<const Scene> scene;
    uint64_t sceneResourceRevision{0};
    std::vector<std::array<float, 16>> instanceTransformData;
    std::vector<InstanceTransformRange> instanceTransformRanges;
    std::vector<std::shared_ptr<const std::vector<std::array<float, 16>>>>
        batchInstanceTransforms;
};

inline bool PrepareFrameInstanceTransformData(Frame& frame,
                                              std::string& error) {
    using Transform = std::array<float, 16>;

    std::vector<Transform> transforms;
    transforms.push_back({1.0f, 0.0f, 0.0f, 0.0f,
                          0.0f, 1.0f, 0.0f, 0.0f,
                          0.0f, 0.0f, 1.0f, 0.0f,
                          0.0f, 0.0f, 0.0f, 1.0f});
    std::vector<InstanceTransformRange> ranges;
    ranges.reserve(frame.batchContexts.size());
    std::unordered_map<const std::vector<Transform>*, InstanceTransformRange>
        sharedRanges;
    if (!frame.batchInstanceTransforms.empty() &&
        frame.batchInstanceTransforms.size() != frame.batchContexts.size()) {
        error = "frame batch instance sources do not match draw batches";
        return false;
    }

    for (size_t batchIndex = 0; batchIndex < frame.batchContexts.size();
         ++batchIndex) {
        const auto& batch = frame.batchContexts[batchIndex];
        if (!batch) {
            error = "null draw batch at frame offset " +
                    std::to_string(batchIndex);
            return false;
        }

        auto batchTransforms = batch->vegetationInstanceTransforms;
        if (!frame.batchInstanceTransforms.empty() &&
            frame.batchInstanceTransforms[batchIndex]) {
            batchTransforms = frame.batchInstanceTransforms[batchIndex];
        }
        if (!batchTransforms || batchTransforms->empty()) {
            ranges.push_back(batchTransforms
                                 ? InstanceTransformRange{0, 0}
                                 : InstanceTransformRange{0, 1});
            continue;
        }

        const auto shared = sharedRanges.find(batchTransforms.get());
        if (shared != sharedRanges.end()) {
            ranges.push_back(shared->second);
            continue;
        }

        if (transforms.size() >
                (std::numeric_limits<uint32_t>::max)() ||
            batchTransforms->size() >
                (std::numeric_limits<uint32_t>::max)() - transforms.size()) {
            error = "frame instance transform stream exceeds 32-bit offsets";
            return false;
        }
        for (size_t instanceIndex = 0;
             instanceIndex < batchTransforms->size(); ++instanceIndex) {
            const auto& transform = (*batchTransforms)[instanceIndex];
            for (float value : transform) {
                if (!std::isfinite(value)) {
                    error = "non-finite instance transform in draw batch " +
                            std::to_string(batchIndex) + " at instance " +
                            std::to_string(instanceIndex);
                    return false;
                }
            }
        }

        const InstanceTransformRange range{
            static_cast<uint32_t>(transforms.size()),
            static_cast<uint32_t>(batchTransforms->size())};
        transforms.insert(transforms.end(), batchTransforms->begin(),
                          batchTransforms->end());
        sharedRanges.emplace(batchTransforms.get(), range);
        ranges.push_back(range);
    }

    frame.instanceTransformData.swap(transforms);
    frame.instanceTransformRanges.swap(ranges);
    error.clear();
    return true;
}

inline size_t SelectDrawBatchMeshLOD(const Frame& frame,
                                     const DrawBatchContext& batch) {
    if (!frame.scene || !batch.node) {
        return 0;
    }
    if (!batch.node->GetVegetationSpeciesId().empty()) {
        return batch.meshLOD;
    }
    const auto geometryEntry =
        frame.scene->Geometries.find(batch.node->GetSceneObjectRef());
    if (geometryEntry == frame.scene->Geometries.end() ||
        !geometryEntry->second) {
        return 0;
    }

    const float dx = batch.modelMatrix[3][0] - frame.frameContext.camPos[0];
    const float dy = batch.modelMatrix[3][1] - frame.frameContext.camPos[1];
    const float dz = batch.modelMatrix[3][2] - frame.frameContext.camPos[2];
    return geometryEntry->second->SelectMeshLOD(
        std::sqrt(dx * dx + dy * dy + dz * dz));
}
}  // namespace My
