#pragma once

#include <memory>

#include "VegetationCatalog.hpp"

namespace My {
class IAssetReader;
class ISceneParser;
class Scene;

std::unique_ptr<Scene> LoadVegetationScene(
    const VegetationSpecies& species,
    IAssetReader& assets,
    ISceneParser& parser);
}  // namespace My
