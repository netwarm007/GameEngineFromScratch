#pragma once

#include "cbuffer.h"

namespace My {
class Scene;

struct LightingFrame {
    LightInfo lightInfo{};
    int32_t numLights{0};
    int32_t clipSpaceType{0};
};

// Quality knobs that only affect shadow map preparation (K-41 round 5).
// csmCascades 0 or 1 keeps the legacy single global shadow map so behavior is
// bit-identical to earlier quality rounds; >= 2 splits the sun into that many
// caster entries covering hybrid log/uniform view-depth ranges.
struct ShadowQuality {
    int csmCascades{0};
    float canvasAspect{1.777734f};
};

// Assign shadow layers before backend uploads; excess casters stay lit without
// shadows and emit a diagnostic.
bool PrepareSceneLights(const Scene& scene, bool openGLProjection,
                        LightingFrame& lighting,
                        const ShadowQuality& quality = {});
}  // namespace My
