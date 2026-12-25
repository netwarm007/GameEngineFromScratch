#include <iostream>
#include <limits>

#include "Scene.hpp"
#include "SceneObjectWater.hpp"

using namespace My;

namespace {
int failures = 0;

void Expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAILED: " << message << '\n';
        ++failures;
    }
}
}  // namespace

int main() {
    Scene scene("water");
    Expect(!scene.Water, "a scene without water has no water object");

    auto water = std::make_shared<SceneObjectWater>();
    WaterDescriptor descriptor;
    descriptor.restMesh = "river_rest";
    descriptor.worldScale = 1.0f;
    descriptor.waterLevel = 0.25f;
    descriptor.seaExposureMap = "Textures/water/river_exposure";
    Expect(water->SetDescriptor(descriptor), "valid descriptor accepted");
    Expect(water->HasDescriptor(), "descriptor presence reported");
    const auto& stored = water->GetDescriptor();
    Expect(stored.restMesh == "river_rest" && stored.worldScale == 1.0f &&
               stored.waterLevel == 0.25f &&
               stored.seaExposureMap == "Textures/water/river_exposure",
           "descriptor round-trips unchanged");

    WaterDescriptor invalid = descriptor;
    invalid.restMesh.clear();
    Expect(!water->SetDescriptor(invalid), "missing rest mesh rejected");
    Expect(water->GetDescriptor().restMesh == "river_rest",
           "a rejected update keeps the previous descriptor");

    invalid = descriptor;
    invalid.worldScale = 0.0f;
    Expect(!water->SetDescriptor(invalid), "non-positive world scale rejected");
    invalid = descriptor;
    invalid.worldScale = std::numeric_limits<float>::infinity();
    Expect(!water->SetDescriptor(invalid), "non-finite world scale rejected");
    invalid = descriptor;
    invalid.waterLevel = std::numeric_limits<float>::quiet_NaN();
    Expect(!water->SetDescriptor(invalid), "non-finite water level rejected");
    Expect(water->GetDescriptor().waterLevel == 0.25f,
           "invalid updates never partially apply");

    scene.Water = water;
    Expect(scene.Water == water, "the scene carries the water object");

    if (failures) return 1;
    std::cout << "water descriptor tests passed" << std::endl;
    return 0;
}
