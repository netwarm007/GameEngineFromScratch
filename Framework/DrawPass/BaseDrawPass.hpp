#pragma once
#include <vector>

#include "IDrawPass.hpp"
#include "IDrawSubPass.hpp"
#include "IGraphicsManager.hpp"
#include "IPipelineStateManager.hpp"

namespace My {
class BaseDrawPass : _implements_ IDrawPass {
   public:
    BaseDrawPass(IGraphicsManager* pGfxMgr, IPipelineStateManager* pPipeMgr)
        : m_pGraphicsManager(pGfxMgr), m_pPipelineStateManager(pPipeMgr) {}
    void BeginPass(Frame& frame) override;
    void Draw(Frame& frame) override;
    void EndPass(Frame& frame) override { m_pGraphicsManager->EndPass(frame); }
    void EnableRenderToTexture() { m_bRenderToTexture = true; }
    void DisableRenderToTexture() { m_bRenderToTexture = false; }

   protected:
    BaseDrawPass() = default;

   protected:
    std::vector<std::shared_ptr<IDrawSubPass>> m_DrawSubPasses;
    IGraphicsManager* m_pGraphicsManager;
    IPipelineStateManager* m_pPipelineStateManager;
    bool m_bRenderToTexture = false;
    bool m_bClearRT = false;
    // K-33: pass-level target selection, published to Frame in BeginPass.
    // m_bGBuffer renders into the G-buffer attachments and m_bClearDepth=false
    // keeps the depth another pass wrote (the lighting resolve needs both).
    bool m_bGBuffer = false;
    bool m_bGBufferResolve = false;
    bool m_bClearDepth = true;
};
}  // namespace My
