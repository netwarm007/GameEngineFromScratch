#include "GeometrySubPass.hpp"

#include "GraphicsManager.hpp"

using namespace My;
using namespace std;

void GeometrySubPass::Draw(Frame& frame) {
    // Bind the single-sided PBR pass; the planar shadow contract requires the
    // default pass to cull BACK. Thin-shell / mixed-winding materials opt into
    // double-sided rendering per batch (DrawBatchContext::doubleSided, set from
    // the material's "double_sided" param); each backend's DrawBatch switches to
    // the "PBR Double Sided" pipeline for those batches only (k52-s6b).
    auto& pPipelineState = m_pPipelineStateManager->GetPipelineState("PBR");

    // Set the color shader as the current shader program and set the matrices
    // that it will use for rendering.
    m_pGraphicsManager->SetPipelineState(pPipelineState, frame);
    m_pGraphicsManager->SetShadowMaps(frame);
    m_pGraphicsManager->DrawBatch(frame);
}
