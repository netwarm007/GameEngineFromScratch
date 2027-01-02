#pragma once
#include <iostream>

#include "Buffer.hpp"
#include "Interface.hpp"
#include "Scene.hpp"

namespace My {
_Interface_ ISceneParser {
   public:
    virtual ~ISceneParser() = default;
    virtual std::unique_ptr<Scene> Parse(const std::string& buf) = 0;

    // K-38: binary scene containers (GLB) route here. The default keeps every
    // existing single-parser wiring compiling and reports "not supported by
    // this parser" explicitly, per glb-direct-load-design.md §5.2.
    virtual std::unique_ptr<Scene> ParseBinary(const Buffer& data) {
        (void)data;
        std::cerr << "[ISceneParser] binary scene input is not supported by "
                     "this parser"
                  << std::endl;
        return nullptr;
    }
};
}  // namespace My
