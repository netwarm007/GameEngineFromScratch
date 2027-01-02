#pragma once

#include "ISceneParser.hpp"

namespace My {
// K-38: direct GLB loading (docs/architecture/glb-direct-load-design.md).
// Parses the GLB container and converts it through cgltf into the same engine
// scene structures an equivalent .ogex would produce. Module boundary rule
// from OGEX.cpp applies: no RHI, window, or platform dependencies.
class GlbParser : _implements_ ISceneParser {
   public:
    GlbParser() = default;
    ~GlbParser() override = default;

    // GLB is binary-only: text scene data reaching this parser is always an
    // error, and SceneManager dispatches on the extension before reading.
    std::unique_ptr<Scene> Parse(const std::string& buf) override;

    std::unique_ptr<Scene> ParseBinary(const Buffer& data) override;
};
}  // namespace My
