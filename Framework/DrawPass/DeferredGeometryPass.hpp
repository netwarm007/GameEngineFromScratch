#pragma once
#include "BaseDrawPass.hpp"
#include "DeferredGeometrySubPass.hpp"

namespace My {
// K-33 deferred stage 4: the G-buffer filling pass. It owns the two-color
// target binding (Frame::bGBuffer) and its neutral clears; the depth it writes
// is what the lighting resolve depth-tests against.
class DeferredGeometryPass : public BaseDrawPass {
   public:
    DeferredGeometryPass(IGraphicsManager* pGfxMgr,
                         IPipelineStateManager* pPipeMgr)
        : BaseDrawPass(pGfxMgr, pPipeMgr) {
        m_DrawSubPasses.push_back(std::make_shared<DeferredGeometrySubPass>(
            m_pGraphicsManager, m_pPipelineStateManager));
        m_bRenderToTexture = true;
        m_bClearRT = true;
        m_bGBuffer = true;
    }
};
}  // namespace My
