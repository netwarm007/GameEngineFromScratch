#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "SceneNode.hpp"
#include "SceneObject.hpp"
#include "VegetationData.hpp"

namespace My {
class Scene {
   private:
    std::shared_ptr<SceneObjectMaterial> m_pDefaultMaterial;
    std::string m_EnvironmentPrefix = "Textures/hdr/spruit_sunrise";
    std::string m_EnvironmentExtension = "dds";
    bool m_EnvironmentExplicit = false;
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
        SkyBox->SetName(m_EnvironmentPrefix.c_str(), m_EnvironmentExtension.c_str());
        Terrain = std::make_shared<SceneObjectTerrain>();
        Terrain->SetName("Textures/terrain/area_1", "png");
    }

    // Scene-scoped environment selection: a scene may reference a complete
    // environment set (visible, irradiance and radiance faces) by asset prefix.
    // The default constructor keeps the historical spruit_sunrise set, and a
    // scene without an explicit selection is unaffected.
    void SetEnvironment(const std::string& prefix, const std::string& extension) {
        m_EnvironmentPrefix = prefix;
        m_EnvironmentExtension = extension;
        m_EnvironmentExplicit = true;
        SkyBox->SetName(prefix.c_str(), extension.c_str());
    }

    [[nodiscard]] bool HasExplicitEnvironment() const {
        return m_EnvironmentExplicit;
    }
    [[nodiscard]] const std::string& GetEnvironmentPrefix() const {
        return m_EnvironmentPrefix;
    }
    [[nodiscard]] const std::string& GetEnvironmentExtension() const {
        return m_EnvironmentExtension;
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
