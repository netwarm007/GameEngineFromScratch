#pragma once
#include <memory>
#include <string>

#include "IApplication.hpp"
#include "GameLogic.hpp"

namespace My {
class ISceneManager;
#ifdef MYGE_CITY_BUILDING_PREVIEW
class CityBuildingPreview;
#endif

class ViewerLogic : public GameLogic {
   public:
    explicit ViewerLogic(ISceneManager& scenes);
    ~ViewerLogic() override;

   private:
    // Issue #96: a scene-cycle run self-terminates this many frames after
    // the ready marker (settled frames stay capturable); --keep-open opts out.
    static constexpr int kSceneCycleQuitAfterFrames = 8;

    ISceneManager& m_Scenes;
    int m_SceneCycle = 0;
    int m_SceneCycleTick = 0;
    bool m_SceneCycleReady = false;
    bool m_SceneCycleKeepOpen = false;
    // True when a screenshot/gate consumer already owns termination (the
    // GEFS_SCREENSHOT_WAIT_FOR marker or a -screenshot argument); ViewerLogic
    // then leaves the exit to that path instead of auto-quitting.
    bool m_SceneCycleGate = false;
    int m_SceneCyclePostReadyTicks = 0;
    std::string m_SceneCycleReadyPath;
    // overrides
    int Initialize() final;
    void Finalize() final;
    void Tick() final;

    void OnLeftKeyDown() final;
    void OnRightKeyDown() final;
    void OnUpKeyDown() final;
    void OnDownKeyDown() final;

    void OnAnalogStick(int id, float deltaX, float deltaY) final;
#ifdef MYGE_CITY_BUILDING_PREVIEW
    std::unique_ptr<CityBuildingPreview> m_City;
    bool m_InteractionHeld = false;
    void OnButton1Down() final;
    void OnButton1Up() final;
#endif
};
}  // namespace My
