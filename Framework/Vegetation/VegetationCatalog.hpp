#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "VegetationData.hpp"

namespace My {

class IAssetReader;
struct Frame;

class VegetationCatalog {
   public:
    bool LoadFromAssets(IAssetReader& assets,
                        const std::string& catalogManifestFile);
    bool LoadCatalogManifest(const std::string& text);
    bool LoadSpeciesManifest(const std::string& speciesId,
                             const std::string& text);

    const std::unordered_map<std::string, VegetationSpecies>& Species() const {
        return m_Species;
    }
    const VegetationSpecies* Find(const std::string& speciesId) const;

   private:
    std::unordered_map<std::string, VegetationSpecies> m_Species;
};

uint32_t SelectVegetationLod(const VegetationSpecies& species,
                             float cameraDistance);

bool BuildVegetationInstanceTransform(
    const VegetationPlacement& placement,
    std::array<float, 16>& transform) noexcept;

bool BuildVegetationInstanceTransforms(
    const VegetationInstanceBatch& batch,
    std::vector<std::array<float, 16>>& transforms,
    std::string& error);

std::vector<VegetationInstanceBatch> BatchVegetationInstances(
    const std::vector<VegetationPlacement>& placements,
    const VegetationCatalog& catalog,
    float cameraX,
    float cameraY,
    float cameraZ);

std::vector<VegetationInstanceBatch> BatchVegetationInstances(
    const std::vector<VegetationPlacement>& placements,
    const std::unordered_map<std::string, VegetationSpecies>& species,
    float cameraX,
    float cameraY,
    float cameraZ);

bool PrepareVegetationFrameInstanceTransforms(
    Frame& frame,
    const std::unordered_map<std::string, VegetationSpecies>& species,
    const std::vector<VegetationPlacement>& placements,
    float cameraX,
    float cameraY,
    float cameraZ,
    std::string& error);

}  // namespace My
