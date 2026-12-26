#pragma once
#include "BaseDrawPass.hpp"
#include "DeferredLightingSubPass.hpp"
#include "SkyBoxSubPass.hpp"

namespace My {
// K-33 deferred stage 4: lights the scene into the final color target from the
// G-buffer, then draws the sky into the pixels that stayed unlit.
// Two things make the pass separate from the geometry pass: m_bClearDepth=false
// keeps the depth the G-buffer pass wrote (the resolve tests against it, and the
// sky test needs it too), and m_bGBufferResolve switches the per-draw material
// slots 4/5 over to the G-buffer textures for the duration of this pass only.
class DeferredLightingPass : public BaseDrawPass {
   public:
    DeferredLightingPass(IGraphicsManager* pGfxMgr,
                         IPipelineStateManager* pPipeMgr)
        : BaseDrawPass(pGfxMgr, pPipeMgr) {
        m_DrawSubPasses.push_back(std::make_shared<DeferredLightingSubPass>(
            m_pGraphicsManager, m_pPipelineStateManager));
        m_DrawSubPasses.push_back(std::make_shared<SkyBoxSubPass>(
            m_pGraphicsManager, m_pPipelineStateManager));
        m_bRenderToTexture = true;
        m_bClearRT = true;
        m_bClearDepth = false;
        m_bGBufferResolve = true;
    }
};
}  // namespace My
