#pragma once
#include "IFrameModule.hpp"

#include <memory>
#include <optional>
#include <stdexcept>
#include "ComputeStructure.hpp"
#include "FrameStructure.hpp"
#include "IPipelineStateManager.hpp"

namespace My {
class IRhiSelectionProvider;

_Interface_ IGraphicsManager : _inherits_ IFrameModule {
   public:
    IGraphicsManager() = default;
    virtual ~IGraphicsManager() = default;
    virtual void Draw() = 0;
    virtual void Present() = 0;
    virtual bool RenderTargetHasTopLeftOrigin() const { return false; }

    // M5.1: optional backend-selection UI provider (Viewer runtime builds).
    virtual void SetRhiSelectionProvider(IRhiSelectionProvider*) {}
    virtual IRhiSelectionProvider* GetRhiSelectionProvider() { return nullptr; }

    virtual void ResizeCanvas(int32_t width, int32_t height) = 0;

    virtual void SetPipelineState(
        const std::shared_ptr<PipelineState>& pipelineState,
        const Frame& frame) = 0;

    virtual void DrawBatch(const Frame& frame) = 0;

    virtual void BeginPass(Frame& frame) = 0;
    virtual void EndPass(Frame& frame) = 0;

    virtual void BeginCompute() = 0;
    virtual void EndCompute() = 0;

    virtual void CreateTexture(SceneObjectTexture & texture) = 0;
    virtual Texture2D CreateTexture(Image& img) = 0;

    virtual void UpdateTexture(Texture2D& texture, Image& img) = 0;

    virtual void CreateTextureView(Texture2D& texture_view, const TextureArrayBase& texture_array, const uint32_t slice, const uint32_t mip) = 0;

    virtual void GenerateTexture(Texture2D& texture) = 0;

    virtual void GenerateCubemapArray(TextureCubeArray& texture_array) = 0;

    virtual void GenerateTextureArray(Texture2DArray& texture_array) = 0;

    virtual void ReleaseTexture(TextureBase& texture) = 0;

    virtual void BeginShadowMap(
        const int32_t light_index, const TextureBase* pShadowmap,
        const int32_t layer_index,
        const Frame& frame) = 0;

    virtual void EndShadowMap(const TextureBase* pShadowmap,
                              const int32_t layer_index, const Frame& frame) = 0;

    virtual void SetShadowMaps(const Frame& frame) = 0;

    // skybox
    virtual void DrawSkyBox(const Frame& frame) = 0;

    virtual void GenerateTextureForWrite(Texture2D& texture) = 0;

    virtual void BindTexture(Texture2D& texture,
                                     const uint32_t slot_index) = 0;

    virtual void BindDebugTexture(Texture2D& texture,
                                     const uint32_t slot_index) = 0;

    virtual void BindTextureForWrite(Texture2D& texture,
                                     const uint32_t slot_index) = 0;

    // K-39 P1 compute foundation. A stage-able backend accepts several typed
    // storage bindings per compute region and an explicit ordering point
    // between the stages that produce and consume them. Backends adopt this
    // one at a time and report false until they do, so a caller states the
    // gap instead of silently under-dispatching.
    virtual bool SupportsComputeStages() const { return false; }

    // Binds a storage texture at an explicit slot and access mode.
    // BindTextureForWrite remains the write-only slot contract the BRDF
    // integrator has always used.
    virtual void BindTextureForAccess([[maybe_unused]] Texture2D& texture,
                                      [[maybe_unused]] const uint32_t slot_index,
                                      [[maybe_unused]] const ComputeAccess access) {
        throw std::logic_error(
            "This graphics backend does not support compute storage bindings");
    }

    // Binds a typed storage buffer. Buffers are the second resource kind a
    // staged region needs (K-39 P1.3): an FFT stage carries per-iteration
    // parameters and spectrum data that do not fit a texture ping-pong.
    // Backends create, bind and release them as one unit; a backend that has
    // not implemented the kind leaves all three default-throwing.
    virtual void CreateStorageBuffer(ComputeBuffer& buffer) {
        throw std::logic_error(
            "This graphics backend does not support storage buffers");
    }

    virtual void ReleaseStorageBuffer(ComputeBuffer& buffer) {
        throw std::logic_error(
            "This graphics backend does not support storage buffers");
    }

    virtual void BindBufferForAccess(ComputeBuffer& buffer,
                                     const uint32_t slot_index,
                                     const ComputeAccess access) {
        throw std::logic_error(
            "This graphics backend does not support storage buffer bindings");
    }

    // Publishes the writes of the stage that just ran before the next one
    // reads them. The final submit still happens in EndCompute.
    virtual void BarrierCompute() {
        throw std::logic_error(
            "This graphics backend does not support compute stage barriers");
    }

    // width, height and depth are dispatch group counts, not thread extents;
    // use ComputeGroupCount to convert an extent.
    virtual void Dispatch(const uint32_t width, const uint32_t height,
                          const uint32_t depth) = 0;

    virtual void DrawFullScreenQuad() = 0;

    virtual void MSAAResolve(std::optional<std::reference_wrapper<Texture2D>> target, Texture2D& source) = 0;
};
}  // namespace My