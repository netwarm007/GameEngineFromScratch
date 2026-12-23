#include "VegetationSceneLoader.hpp"

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4100)
#endif
#include "IAssetReader.hpp"
#ifdef _MSC_VER
#pragma warning(pop)
#endif
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4100 4244 4305 4996)
#endif
#include "ISceneParser.hpp"
#include "Scene.hpp"
#include "SceneObjectGeometry.hpp"
#ifdef _MSC_VER
#pragma warning(pop)
#endif

namespace My {

std::unique_ptr<Scene> LoadVegetationScene(
    const VegetationSpecies& species,
    IAssetReader& assets,
    ISceneParser& parser) {
    if (species.engineSceneFile.empty()) {
        return nullptr;
    }

    const std::string sceneText =
        assets.SyncOpenAndReadTextFileToString(
            species.engineSceneFile.c_str());
    if (sceneText.empty()) {
        return nullptr;
    }

    auto scene = parser.Parse(sceneText);
    if (!scene) {
        return nullptr;
    }

    if (species.lods.size() != 3) {
        return nullptr;
    }
    std::vector<float> lodDistances;
    lodDistances.reserve(species.lods.size());
    for (const auto& lod : species.lods) {
        lodDistances.push_back(lod.distance);
    }

    bool hasLodGeometry = false;
    for (const auto& geometryEntry : scene->Geometries) {
        const auto& geometry = geometryEntry.second;
        if (!geometry) {
            continue;
        }
        if (geometry->GetMeshLOD(0).lock() &&
            geometry->GetMeshLOD(1).lock() &&
            geometry->GetMeshLOD(2).lock() &&
            !geometry->GetMeshLOD(3).lock() &&
            geometry->SetMeshLODDistances(lodDistances)) {
            hasLodGeometry = true;
        }
    }
    return hasLodGeometry ? std::move(scene) : nullptr;
}

}  // namespace My
