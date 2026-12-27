#pragma once
#include "BaseSubPass.hpp"

namespace My {
class GeometrySubPass : public BaseSubPass {
   public:
    GeometrySubPass(IGraphicsManager* graphics, IPipelineStateManager* pipelines, bool transparent = false)
        : BaseSubPass(graphics, pipelines), m_Transparent(transparent) {}
    void Draw(Frame& frame) final;

   private:
    bool m_Transparent;
};
}  // namespace My
