#pragma once

#include "GLB.hpp"
#include "ISceneParser.hpp"
#include "OGEX.hpp"

namespace My {
// K-38 (glb-direct-load-design.md §5.2): the Viewer/EngineMain wiring hands
// SceneManager one parser object; text scene files keep the byte-for-byte
// OGEX path and .glb binaries route to the GLB container parser.
class SceneParserRouter : _implements_ ISceneParser {
   public:
    SceneParserRouter() = default;
    ~SceneParserRouter() override = default;

    std::unique_ptr<Scene> Parse(const std::string& buf) override {
        return m_Ogex.Parse(buf);
    }

    std::unique_ptr<Scene> ParseBinary(const Buffer& data) override {
        return m_Glb.ParseBinary(data);
    }

   private:
    OgexParser m_Ogex;
    GlbParser m_Glb;
};
}  // namespace My
