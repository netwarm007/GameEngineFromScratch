#include "BaseDispatchPass.hpp"
#include "GraphicsManager.hpp"

using namespace My;

void BaseDispatchPass::BeginPass([[maybe_unused]] Frame& frame) {
    m_pGraphicsManager->BeginCompute(); 
}

void BaseDispatchPass::EndPass([[maybe_unused]] Frame& frame) {
    m_pGraphicsManager->EndCompute(); 
}

void BaseDispatchPass::DispatchStages(Frame& frame,
                                      const std::vector<ComputeStage>& stages) {
    if (const auto error = ValidateComputeStages(stages); !error.empty()) {
        throw std::invalid_argument("Unusable compute stage list: " + error);
    }
    if (!m_pGraphicsManager->SupportsComputeStages()) {
        throw std::logic_error(
            "Multi-stage compute is not supported by this graphics backend");
    }
    for (const auto& stage : stages) {
        auto& pPipelineState = m_pPipelineStateManager->GetPipelineState(
            stage.pipelineStateName);
        m_pGraphicsManager->SetPipelineState(pPipelineState, frame);
        for (const auto& binding : stage.bindings) {
            if (binding.buffer) {
                m_pGraphicsManager->BindBufferForAccess(*binding.buffer, binding.slot,
                                                        binding.access);
            } else {
                m_pGraphicsManager->BindTextureForAccess(*binding.texture, binding.slot,
                                                         binding.access);
            }
        }
        const auto groups = ComputeGroupCount(stage);
        m_pGraphicsManager->Dispatch(groups[0], groups[1], groups[2]);
        m_pGraphicsManager->BarrierCompute();
    }
}
