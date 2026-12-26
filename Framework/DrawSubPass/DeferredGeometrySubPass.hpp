#pragma once
#include "BaseSubPass.hpp"

namespace My {
// K-33 deferred stage 1: renders opaque scene geometry into the G-buffer
// (pipeline "DEFERRED_GBUFFER", MRT targets + shared depth). Wired into the
// deferred pass set once the per-backend MRT frame targets land; kept
// independent of the forward GeometrySubPass so either mode can own its
// begin/end state.
class DeferredGeometrySubPass : public BaseSubPass {
   public:
    using BaseSubPass::BaseSubPass;
    void Draw(Frame& frame) final;
};
}  // namespace My
