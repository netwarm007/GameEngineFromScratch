#include "GeometrySubPass.hpp"

#include "GraphicsManager.hpp"

using namespace My;
using namespace std;

void GeometrySubPass::Draw(Frame& frame) {
    // Thin-shell / mixed-winding materials (character skirt/hair cards) opt into
    // the double-sided PBR variant via the "double_sided" material param; the
    // default pass stays single-sided so the planar shadow contract holds.
    // Per-batch pipeline selection within a mixed scene is a follow-up (k52-s6a).
    const char* pipelineName = "PBR";
    if (frame.scene) {
        for (const auto& [key, material] : frame.scene->Materials) {
            if (material && material->GetDoubleSided()) {
                pipelineName = "PBR Double Sided";
                break;
            }
        }
    }
    auto& pPipelineState = m_pPipelineStateManager->GetPipelineState(pipelineName);

    // Set the color shader as the current shader program and set the matrices
    // that it will use for rendering.
    m_pGraphicsManager->SetPipelineState(pPipelineState, frame);
    m_pGraphicsManager->SetShadowMaps(frame);
    m_pGraphicsManager->DrawBatch(frame);
}
