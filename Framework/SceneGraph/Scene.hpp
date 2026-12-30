#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "SceneNode.hpp"
#include "SceneObject.hpp"
#include "VegetationData.hpp"

namespace My {
struct SceneTransitionMetrics {
    double structuralAttachMs = 0;
    double renderSceneBuildMs = 0;
    double viewerFrameGapMs = 0;
};

class Scene {
   private:
    std::shared_ptr<SceneObjectMaterial> m_pDefaultMaterial;
    std::vector<VegetationPlacement> m_VegetationPlacements;

   public:
    std::shared_ptr<BaseSceneNode> SceneGraph;

    std::unordered_map<std::string, std::shared_ptr<SceneObjectCamera>> Cameras;
    std::unordered_map<std::string, std::shared_ptr<SceneObjectLight>> Lights;
    std::unordered_map<std::string, std::shared_ptr<SceneObjectMaterial>>
        Materials;
    std::unordered_map<std::string, std::shared_ptr<SceneObjectGeometry>>
        Geometries;

    std::unordered_multimap<std::string, std::weak_ptr<SceneCameraNode>>
        CameraNodes;
    std::unordered_multimap<std::string, std::weak_ptr<SceneLightNode>>
        LightNodes;
    std::unordered_multimap<std::string, std::weak_ptr<SceneGeometryNode>>
        GeometryNodes;
    std::unordered_map<std::string, std::weak_ptr<SceneBoneNode>> BoneNodes;

    std::vector<std::weak_ptr<BaseSceneNode>> AnimatableNodes;

    std::unordered_map<std::string, std::weak_ptr<SceneGeometryNode>>
        LUT_Name_GeometryNode;

    std::shared_ptr<SceneObjectSkyBox> SkyBox;

    std::shared_ptr<SceneObjectTerrain> Terrain;

    // Opt in for snapshots with static meshes, stable unique node names and a
    // fixed environment. Unchanged meshes and named textures are immutable.
    std::shared_ptr<const void> RenderStream;
    // Geometry reference -> independently resident group within RenderStream.
    std::unordered_map<std::string, std::string> RenderGeometryChunks;
    std::vector<std::shared_ptr<SceneObjectTexture>> RenderPreloadTextures;
    std::optional<SceneTransitionMetrics> TransitionMetrics;

   public:
    std::unordered_map<std::string, VegetationSpecies> vegetationSpecies;

    [[nodiscard]] const std::vector<VegetationPlacement>&
    GetVegetationPlacements() const {
        return m_VegetationPlacements;
    }

    bool ReplaceVegetationPlacements(
        std::vector<VegetationPlacement> placements,
        std::string& error) {
        std::unordered_map<std::string,
                           std::unordered_set<std::uint64_t>>
            instanceIds;
        for (std::size_t index = 0; index < placements.size(); ++index) {
            const auto& placement = placements[index];
            if (vegetationSpecies.find(placement.speciesId) ==
                vegetationSpecies.end()) {
                error = "unknown vegetation species at placement " +
                        std::to_string(index);
                return false;
            }
            if (!std::isfinite(placement.x) || !std::isfinite(placement.y) ||
                !std::isfinite(placement.z) ||
                !std::isfinite(placement.scale) || placement.scale <= 0.0f ||
                !std::isfinite(placement.yawRadians)) {
                error = "invalid vegetation transform at placement " +
                        std::to_string(index);
                return false;
            }
            if (!instanceIds[placement.speciesId]
                     .insert(placement.instanceId)
                     .second) {
                error = "duplicate vegetation instance ID at placement " +
                        std::to_string(index);
                return false;
            }
        }
        m_VegetationPlacements.swap(placements);
        error.clear();
        return true;
    }

    Scene() {
        m_pDefaultMaterial = std::make_shared<SceneObjectMaterial>("default");
        SkyBox = std::make_shared<SceneObjectSkyBox>();
        SkyBox->SetName("Textures/hdr/spruit_sunrise", "dds");
        Terrain = std::make_shared<SceneObjectTerrain>();
        Terrain->SetName("Textures/terrain/area_1", "png");
    }

    explicit Scene(const std::string& scene_name) : Scene() {
        SceneGraph = std::make_shared<BaseSceneNode>(scene_name);
    }

    ~Scene() { std::cerr << "Scene destroyed" << std::endl; }

    std::vector<SceneObjectTexture*> GetTextures() const;

    [[nodiscard]] std::shared_ptr<SceneObjectCamera> GetCamera(
        const std::string& key) const;
    [[nodiscard]] std::shared_ptr<SceneCameraNode> GetFirstCameraNode() const;

    [[nodiscard]] std::shared_ptr<SceneObjectLight> GetLight(
        const std::string& key) const;
    [[nodiscard]] std::shared_ptr<SceneLightNode> GetFirstLightNode() const;

    [[nodiscard]] std::shared_ptr<SceneObjectGeometry> GetGeometry(
        const std::string& key) const;
    [[nodiscard]] std::shared_ptr<SceneGeometryNode> GetFirstGeometryNode()
        const;

    [[nodiscard]] std::shared_ptr<SceneObjectMaterial> GetMaterial(
        const std::string& key) const;
    [[nodiscard]] std::shared_ptr<SceneObjectMaterial> GetFirstMaterial() const;
};
}  // namespace My
