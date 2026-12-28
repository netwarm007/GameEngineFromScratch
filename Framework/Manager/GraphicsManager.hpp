#pragma once
#include <array>
#include <chrono>
#include <exception>
#include <map>
#include <memory>
#include <unordered_map>
#include <vector>

#include "FrameStructure.hpp"
#include "GfxConfiguration.hpp"
#include "IApplication.hpp"
#include "IDispatchPass.hpp"
#include "IDrawPass.hpp"
#include "IGraphicsManager.hpp"
#include "Polyhedron.hpp"
#include "Scene.hpp"
#include "cbuffer.h"
#include "geommath.hpp"

namespace My {
class ISceneManager;

class GraphicsManager : _implements_ IGraphicsManager {
   public:
    // Graphics-only mode for clients that provide their own draw loop.
    GraphicsManager();
    GraphicsManager(ISceneManager& scenes, IPipelineStateManager& pipelines);
    ~GraphicsManager() override = default;
    int Initialize() override;
    void Finalize() override;

    void Tick() override;

    void Draw() override;
    void Present() override {}

    void ResizeCanvas(int32_t width, int32_t height) override;

    void SetRhiSelectionProvider(IRhiSelectionProvider* provider) override {
        m_pRhiSelectionProvider = provider;
    }
    IRhiSelectionProvider* GetRhiSelectionProvider() override {
        return m_pRhiSelectionProvider;
    }

    void SetPipelineState(const std::shared_ptr<PipelineState>& pipelineState,
                          const Frame& frame) override {}

    void DrawBatch(const Frame& frame) override {}

    void BeginPass(Frame& frame) override {}
    void EndPass(Frame& frame) override {}

    void BeginCompute() override {}
    void EndCompute() override {}

    void GenerateTexture(Texture2D& texture) override {}

    void ReleaseTexture(TextureBase& texture) override {}

    void GenerateCubemapArray(TextureCubeArray& texture_array) override {}

    void GenerateTextureArray(Texture2DArray& texture_array) override {}

    void CreateTextureView(Texture2D& texture_view,
                           const TextureArrayBase& texture_array,
                           const uint32_t slice, const uint32_t mip) override {}

    void BeginShadowMap(const int32_t light_index,
                        const TextureBase* pShadowmap,
                        const int32_t layer_index,
                        const Frame& frame) override {}
    void EndShadowMap(const TextureBase* pShadowmap, const int32_t layer_index,
                      const Frame& frame) override {}
    void SetShadowMaps(const Frame& frame) override {}

    // skybox
    void DrawSkyBox(const Frame& frame) override {}

    void CreateTexture(SceneObjectTexture& texture) override {}
    Texture2D CreateTexture(Image& img) override {
        Texture2D result;
        return result;
    }

    void UpdateTexture(Texture2D& texture, Image& img) override {}

    void GenerateTextureForWrite(Texture2D& texture) override {}

    void BindTextureForWrite(Texture2D& texture,
                             const uint32_t slot_index) override {}

    void BindTexture(Texture2D& texture, const uint32_t slot_index) override {}
    void BindDebugTexture(Texture2D& texture, const uint32_t slot_index) override {}

    void Dispatch(const uint32_t width, const uint32_t height,
                  const uint32_t depth) override {}

    void DrawFullScreenQuad() override {}

    void MSAAResolve(std::optional<std::reference_wrapper<Texture2D>> target,
                     Texture2D& source) override {}

   protected:
    bool IsInitialized() const { return m_bInitialize; }
    // Backends resolve per-batch pipeline variants (for example the double-sided
    // PBR pass) through the injected pipeline state manager (k52-s6b).
    IPipelineStateManager* GetPipelineStateManager() const {
        return m_pPipelineStateManager;
    }
    // Optional per-batch variants may be absent in minimal/test pipeline
    // registries; resolve them without throwing so DrawBatch falls back to the
    // base pass (k52-s6b).
    std::shared_ptr<PipelineState> TryGetPipelineState(const char* name) const {
        if (!m_pPipelineStateManager) return nullptr;
        try {
            return m_pPipelineStateManager->GetPipelineState(name);
        } catch (const std::exception&) {
            return nullptr;
        }
    }
    virtual void BeginScene(const Scene& scene);
    virtual void EndScene();

    virtual void BeginFrame(Frame& frame) {}
    virtual void EndFrame(Frame& frame) {}

    virtual void initializeGeometries(const Scene& scene) {}
    virtual void initializeSkyBox(const Scene& scene) {}

   private:
    void InitConstants() {}
    bool CalculateCameraMatrix();
    bool CalculateLights();

    bool UpdateConstants();

   protected:
    uint64_t m_nSceneRevision{0};
    IRhiSelectionProvider* m_pRhiSelectionProvider{nullptr};
    uint32_t m_nFrameIndex{0};

    std::vector<Frame> m_Frames;
    std::vector<std::shared_ptr<IDispatchPass>> m_InitPasses;
    std::vector<std::shared_ptr<IDispatchPass>> m_DispatchPasses;
    std::vector<std::shared_ptr<IDrawPass>> m_DrawPasses;

    std::map<std::string, material_textures> material_map;

    std::vector<TextureBase> m_Textures;
    uint32_t m_canvasWidth = 0;
    uint32_t m_canvasHeight = 0;

   private:
    void createFramebuffers();
    void releaseFramebuffers();

    // Sole owners of the offscreen targets borrowed by m_Frames.
    std::array<Texture2D, GfxConfiguration::kMaxInFlightFrameCount> m_ColorTextures;
    Texture2D m_MsaaColorTexture;
    Texture2D m_DepthTexture;

   private:
    ISceneManager* m_pSceneManager = nullptr;
    IPipelineStateManager* m_pPipelineStateManager = nullptr;
    bool m_bInitialize = false;
    std::chrono::steady_clock::time_point m_WindStartPoint{
        std::chrono::steady_clock::now()};
};
}  // namespace My
