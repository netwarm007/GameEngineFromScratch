#pragma once
#include "BaseSubPass.hpp"

namespace My {
// K-33 deferred stage 4: lights the scene from the G-buffer. It re-renders the
// scene batches (see deferredlight.frag.hlsl) into the final color target; the
// G-buffer arrives through the gbuffer0/gbuffer1 material slots while the pass
// is current, and its EQUAL depth test reads the depth the geometry pass wrote.
class DeferredLightingSubPass : public BaseSubPass {
   public:
    using BaseSubPass::BaseSubPass;
    void Draw(Frame& frame) final;
};
}  // namespace My
