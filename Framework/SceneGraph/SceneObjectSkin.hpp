#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "geommath.hpp"

namespace My {
struct SceneObjectSkin {
    Matrix4X4f meshBind;
    std::vector<std::string> boneNames;
    std::vector<Matrix4X4f> inverseBoneBinds;
    std::vector<uint16_t> boneCounts;
    std::vector<uint16_t> boneIndices;
    std::vector<float> boneWeights;
};
}  // namespace My
