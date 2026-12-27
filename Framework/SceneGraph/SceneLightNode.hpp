#pragma once
#include <optional>

#include "BaseSceneNode.hpp"

namespace My {
class SceneLightNode : public SceneNode<SceneObjectLight> {
   public:
    struct DirectionalShadowRegion {
        Vector3f center;
        float halfExtent;
        float glazingTransmission;
    };

   protected:
    bool m_bShadow;
    bool m_Enabled = true;
    std::optional<bool> m_ShadowOverride;
    std::optional<DirectionalShadowRegion> m_ShadowRegion;

   public:
    using SceneNode::SceneNode;

    [[nodiscard]] SceneNodeKind GetKind() const override {
        return SceneNodeKind::Light;
    }

    void SetIfCastShadow(bool shadow) { m_bShadow = shadow; };
    bool CastShadow() const { return m_bShadow; };
    void SetEnabled(bool enabled) { m_Enabled = enabled; }
    [[nodiscard]] bool Enabled() const { return m_Enabled; }
    void SetShadowOverride(bool shadow) { m_ShadowOverride = shadow; }
    [[nodiscard]] bool CastShadowWithDefault(bool sourceShadow) const {
        return m_ShadowOverride.value_or(sourceShadow);
    }
    void SetDirectionalShadowRegion(DirectionalShadowRegion region) { m_ShadowRegion = region; }
    [[nodiscard]] const auto& GetDirectionalShadowRegion() const { return m_ShadowRegion; }
};
}  // namespace My