#include "DeferredGeometrySubPass.hpp"

#include "GraphicsManager.hpp"

using namespace My;
using namespace std;

void DeferredGeometrySubPass::Draw(Frame& frame) {
    auto& pPipelineState =
        m_pPipelineStateManager->GetPipelineState("DEFERRED_GBUFFER");

    m_pGraphicsManager->SetPipelineState(pPipelineState, frame);
    m_pGraphicsManager->SetShadowMaps(frame);
    m_pGraphicsManager->DrawBatch(frame);
}
