#pragma once
#include <array>
#include <optional>
#include <string>
#include <utility>

#include "BaseSceneNode.hpp"

namespace My {
class SceneObjectTexture;
class SceneGeometryNode : public SceneNode<SceneObjectGeometry> {
    using SceneNodeType = SceneNode<SceneObjectGeometry>;
   protected:
    bool m_bVisible;
    bool m_bShadow;
    bool m_bMotionBlur;
    std::vector<std::string> m_Materials;
    std::string m_VegetationSpeciesId;
    std::optional<Matrix4X4f> m_SimulationTransform;
    bool m_PhysicsEnabled{true};
    float m_AmbientLightScale{1.f};
    float m_DirectionalLightScale{1.f};
    std::array<std::shared_ptr<SceneObjectTexture>, 4> m_BakedLightMaps;
    std::array<float, 4> m_BakedLightScales{};
    std::shared_ptr<SceneObjectTexture> m_DoorWindowMap;
    float m_DoorWindowScale{};
    bool m_InteriorMapEnabled{false};
    Vector3f m_InteriorOrigin{0.f, 0.f, 0.f};
    float m_InteriorYawCos{1.f};
    float m_InteriorYawSin{0.f};
    float m_InteriorHalfTexelInset{0.5f / 256.f};
    Vector3f m_InteriorBoxMin{0.f, 0.f, 0.f};
    Vector3f m_InteriorBoxMax{0.f, 0.f, 0.f};

   protected:
    void dump(std::ostream& out) const override {
        SceneNodeType::dump(out);
        out << "Visible: " << m_bVisible << std::endl;
        out << "Shadow: " << m_bShadow << std::endl;
        out << "Motion Blur: " << m_bMotionBlur << std::endl;
        out << "Material(s): " << std::endl;
        for (const auto& material : m_Materials) {
            out << material << std::endl;
        }
    };

   public:
    using SceneNodeType::SceneNode;

    [[nodiscard]] SceneNodeKind GetKind() const override {
        return SceneNodeKind::Geometry;
    }

    void SetVisibility(bool visible) { m_bVisible = visible; };
    bool Visible() const { return m_bVisible; };
    void SetIfCastShadow(bool shadow) { m_bShadow = shadow; };
    bool CastShadow() const { return m_bShadow; };
    void SetIfMotionBlur(bool motion_blur) { m_bMotionBlur = motion_blur; };
    bool MotionBlur() const { return m_bMotionBlur; };
    void SetPhysicsEnabled(bool enabled) { m_PhysicsEnabled = enabled; }
    bool PhysicsEnabled() const { return m_PhysicsEnabled; }
    void SetEnvironmentLightScale(float ambient, float directional) {
        m_AmbientLightScale = ambient;
        m_DirectionalLightScale = directional;
    }
    [[nodiscard]] float AmbientLightScale() const { return m_AmbientLightScale; }
    [[nodiscard]] float DirectionalLightScale() const { return m_DirectionalLightScale; }
    void SetBakedLighting(const std::array<std::shared_ptr<SceneObjectTexture>, 4>& maps,
                          const std::array<float, 4>& scales) {
        m_BakedLightMaps = maps;
        m_BakedLightScales = scales;
    }
    [[nodiscard]] const auto& BakedLightMaps() const { return m_BakedLightMaps; }
    [[nodiscard]] const auto& BakedLightScales() const { return m_BakedLightScales; }
    void SetDoorWindowMap(const std::shared_ptr<SceneObjectTexture>& map) { m_DoorWindowMap = map; }
    void SetDoorWindowScale(float scale) { m_DoorWindowScale = scale; }
    [[nodiscard]] const auto& DoorWindowMap() const { return m_DoorWindowMap; }
    [[nodiscard]] float DoorWindowScale() const { return m_DoorWindowScale; }
    void SetInteriorMap(const Vector3f& origin, float yawCos, float yawSin,
                        const Vector3f& boxMin, const Vector3f& boxMax,
                        float halfTexelInset = 0.5f / 256.f) {
        m_InteriorMapEnabled = true;
        m_InteriorOrigin = origin;
        m_InteriorYawCos = yawCos;
        m_InteriorYawSin = yawSin;
        m_InteriorHalfTexelInset = halfTexelInset;
        m_InteriorBoxMin = boxMin;
        m_InteriorBoxMax = boxMax;
    }
    [[nodiscard]] bool InteriorMapEnabled() const { return m_InteriorMapEnabled; }
    [[nodiscard]] const Vector3f& InteriorOrigin() const { return m_InteriorOrigin; }
    [[nodiscard]] float InteriorYawCos() const { return m_InteriorYawCos; }
    [[nodiscard]] float InteriorYawSin() const { return m_InteriorYawSin; }
    [[nodiscard]] float InteriorHalfTexelInset() const { return m_InteriorHalfTexelInset; }
    [[nodiscard]] const Vector3f& InteriorBoxMin() const { return m_InteriorBoxMin; }
    [[nodiscard]] const Vector3f& InteriorBoxMax() const { return m_InteriorBoxMax; }
    using SceneNodeType::AddSceneObjectRef;
    void AddMaterialRef(const std::string& key) { m_Materials.push_back(key); };
    void AddMaterialRef(const std::string&& key) {
        m_Materials.push_back(key);
    };
    std::string GetMaterialRef(const size_t index) const {
        if (index < m_Materials.size()) {
            return m_Materials[index];
        }

        return std::string("default");
    };

    void SetSimulationTransform(const Matrix4X4f& transform) {
        m_SimulationTransform = transform;
    }

    void ClearSimulationTransform() { m_SimulationTransform.reset(); }

    void SetVegetationSpeciesId(std::string speciesId) {
        m_VegetationSpeciesId = std::move(speciesId);
    }

    [[nodiscard]] const std::string& GetVegetationSpeciesId() const {
        return m_VegetationSpeciesId;
    }

    [[nodiscard]] Matrix4X4f GetRenderTransform() const {
        if (m_SimulationTransform) {
            return *m_SimulationTransform;
        }
        return *GetCalculatedTransform();
    }
    [[nodiscard]] bool HasSimulationTransform() const {
        return m_SimulationTransform.has_value();
    }
};
}  // namespace My