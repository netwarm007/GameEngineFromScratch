#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace My {

enum class VegetationWindMode : uint8_t {
    kNone = 0,
    kTrunk,
    kBranch,
    kLeaf,
};

struct VegetationLod {
    uint32_t lod = 0;
    std::string file;
    std::uint64_t vertices = 0;
    std::uint64_t triangles = 0;
    float distance = 0.0f;
};

struct VegetationSpecies {
    std::string id;
    std::string manifestFile;
    std::string engineSceneFile;
    std::uint64_t seed = 0;
    float height = 0.0f;
    float radius = 0.0f;
    VegetationWindMode wind = VegetationWindMode::kLeaf;
    std::vector<VegetationLod> lods;
};

struct VegetationPlacement {
    std::uint64_t instanceId = 0;
    std::string speciesId;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float scale = 1.0f;
    float yawRadians = 0.0f;
    std::uint64_t seed = 0;
    std::string chunkId;

    bool operator==(const VegetationPlacement&) const = default;
};

struct VegetationInstanceBatch {
    std::string speciesId;
    std::string chunkId;
    uint32_t lod = 0;
    std::vector<const VegetationPlacement*> placements;
};

}  // namespace My
