#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "SceneObjectMaterial.hpp"

namespace My {
class BuildingMaterials {
   public:
    struct InteriorMapInfo {
        Vector3f boxMin;
        Vector3f boxMax;
        std::filesystem::path atlas;
        int floor{0};
        float halfTexelInset{0.5f / 256.f};
    };
    explicit BuildingMaterials(std::filesystem::path directory);
    void Prepare(SceneObjectMaterial& material);
    // Prepares a chunk material for the scene. Interior-map materials are
    // deferred to PrepareInteriorMap so hidden mapping never reads atlases.
    void PrepareChunkMaterial(SceneObjectMaterial& material);
    // Loads a portal material only when its floor is enabled and visible.
    // Returns false without reading an atlas for hidden floors, unknown
    // metadata or missing/invalid atlases.
    bool PrepareInteriorMap(SceneObjectMaterial& material, uint32_t visibleFloors);
    [[nodiscard]] const InteriorMapInfo* FindInteriorMap(const std::string& materialName) const;
    [[nodiscard]] bool HasInteriorMap(const std::string& materialName) const;
    [[nodiscard]] size_t LoadedInteriorMapCount() const { return m_InteriorMapLoaded.size(); }
    [[nodiscard]] size_t InteriorMapReadCount() const { return m_InteriorMapReads; }
    using Lightmaps = std::array<std::shared_ptr<SceneObjectTexture>, 4>;
    Lightmaps LoadLightmaps();
    struct DoorWindowPatch {
        std::shared_ptr<SceneObjectTexture> texture;
        float range = 0.f;
    };
    DoorWindowPatch LoadDoorWindowPatch(uint32_t atlasSize);

   private:
    void LoadInteriorMaps();
    std::shared_ptr<SceneObjectTexture> Texture(const std::string& surface, const char* channel,
                                                std::array<uint8_t, 4> fallback);
    std::filesystem::path m_Directory;
    std::unordered_map<std::string, std::shared_ptr<SceneObjectTexture>> m_Textures;
    std::unordered_map<std::string, InteriorMapInfo> m_InteriorMaps;
    std::unordered_set<std::string> m_InteriorMapLoaded;
    size_t m_InteriorMapReads = 0;
};
}  // namespace My
