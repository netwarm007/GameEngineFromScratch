#pragma once
#include <vector>

#include "ComputeStructure.hpp"
#include "IDispatchPass.hpp"
#include "IGraphicsManager.hpp"
#include "IPipelineStateManager.hpp"

namespace My {
class BaseDispatchPass : _implements_ IDispatchPass {
   public:
    BaseDispatchPass(IGraphicsManager* pGfxMgr, IPipelineStateManager* pPipeMgr)
        : m_pGraphicsManager(pGfxMgr), m_pPipelineStateManager(pPipeMgr) {}
    void BeginPass(Frame&) override;
    void EndPass(Frame&) override;

   protected:
    // Runs an ordered stage list inside the active compute region, i.e. after
    // BeginPass and before EndPass. Every stage gets its own pipeline, typed
    // storage bindings and dispatch extents, and a stage barrier follows each
    // dispatch so the next stage may read what the previous one wrote.
    // Throws std::invalid_argument for an unusable list and std::logic_error
    // when the backend cannot stage at all.
    void DispatchStages(Frame& frame, const std::vector<ComputeStage>& stages);

    IGraphicsManager* m_pGraphicsManager;
    IPipelineStateManager* m_pPipelineStateManager;
};
}  // namespace My
