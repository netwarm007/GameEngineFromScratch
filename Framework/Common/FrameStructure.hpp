#pragma once
#include <vector>

#include "Scene.hpp"
#include "cbuffer.h"

namespace My {
struct SkinnedVertexStreams;
struct DrawFrameContext : PerFrameConstants, frame_textures {};

struct DrawBatchContext : PerBatchConstants {
    int32_t batchIndex{0};
    std::shared_ptr<SceneGeometryNode> node;
    material_textures material;
    std::shared_ptr<SkinnedVertexStreams> skinnedVertices;

    virtual ~DrawBatchContext() = default;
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
};
}  // namespace My
