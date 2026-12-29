#include "DeferredLightingSubPass.hpp"

#include "GraphicsManager.hpp"

using namespace My;
using namespace std;

void DeferredLightingSubPass::Draw(Frame& frame) {
    auto& pPipelineState =
        m_pPipelineStateManager->GetPipelineState("DEFERRED_LIGHTING");

    m_pGraphicsManager->SetPipelineState(pPipelineState, frame);
    m_pGraphicsManager->SetShadowMaps(frame);
    m_pGraphicsManager->DrawBatch(frame);
}
