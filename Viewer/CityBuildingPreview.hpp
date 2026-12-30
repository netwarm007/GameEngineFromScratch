#pragma once

#include <filesystem>
#include <memory>

namespace My {
class SceneManager;

class CityBuildingPreview {
   public:
    CityBuildingPreview(SceneManager& scenes, const std::filesystem::path& first,
                        const std::filesystem::path& second);
    ~CityBuildingPreview();

    void Tick(double aspect, bool supportsAreaLightShadows);
    void Move(int forward, int right);
    void Look(float dx, float dy);
    void Interact();

   private:
    struct State;
    std::unique_ptr<State> m_State;
};
}  // namespace My
