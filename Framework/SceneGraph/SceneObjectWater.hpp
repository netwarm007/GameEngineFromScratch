#pragma once

#include <cmath>
#include <string>

#include "BaseSceneObject.hpp"
#include "SceneObjectTypeDef.hpp"

namespace My {
// Versioned water asset contract (K-39 P0). The continuous-world exporter
// writes an independent rest surface plus this descriptor; the simulation
// consumes both. The descriptor is scene-linked: it travels with the scene
// that references the rest mesh, never as a frozen evaluated surface.
struct WaterDescriptor {
    static constexpr uint32_t kVersion = 1;
    std::string restMesh;  // key of the rest surface in Scene::Geometries
    float worldScale = 1.0f;  // metres per world unit
    float waterLevel = 0.0f;  // world-space height of the still water plane
    // Per-surface exposure in 0..1 (1 is open sea). Empty means uniformly
    // exposed, which is the sheltered-river case only when the exporter says
    // so through a map.
    std::string seaExposureMap;
};

class SceneObjectWater : public BaseSceneObject {
   public:
    SceneObjectWater()
        : BaseSceneObject(SceneObjectType::kSceneObjectTypeWater) {}

    // Returns false and keeps the previous descriptor when the contract is
    // violated, so a malformed sidecar can never arm a simulation.
    bool SetDescriptor(const WaterDescriptor& descriptor) {
        if (descriptor.restMesh.empty()) return false;
        if (!(descriptor.worldScale > 0.0f) ||
            !std::isfinite(descriptor.worldScale) ||
            !std::isfinite(descriptor.waterLevel)) {
            return false;
        }
        m_Descriptor = descriptor;
        return true;
    }

    [[nodiscard]] const WaterDescriptor& GetDescriptor() const {
        return m_Descriptor;
    }

    [[nodiscard]] bool HasDescriptor() const { return !m_Descriptor.restMesh.empty(); }

   private:
    WaterDescriptor m_Descriptor;
};
}  // namespace My
