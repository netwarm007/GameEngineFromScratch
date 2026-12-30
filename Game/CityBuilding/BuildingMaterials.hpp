#pragma once

#include <filesystem>
#include <unordered_map>
#include <utility>

#include "SceneObjectMaterial.hpp"

namespace My {
class BuildingMaterials {
   public:
    explicit BuildingMaterials(std::filesystem::path directory) : m_Directory(std::move(directory)) {}
    void Prepare(SceneObjectMaterial& material);
    using Lightmaps = std::array<std::shared_ptr<SceneObjectTexture>, 4>;
    Lightmaps LoadLightmaps();
    struct DoorWindowPatch {
        std::shared_ptr<SceneObjectTexture> texture;
        float range = 0.f;
    };
    DoorWindowPatch LoadDoorWindowPatch(uint32_t atlasSize);

   private:
    std::shared_ptr<SceneObjectTexture> Texture(const std::string& surface, const char* channel,
                                                std::array<uint8_t, 4> fallback);
    std::filesystem::path m_Directory;
    std::unordered_map<std::string, std::shared_ptr<SceneObjectTexture>> m_Textures;
};
}  // namespace My
