#pragma once

#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include "IRuntimeModule.hpp"

namespace My {

class AnimationManager;
class IGameLogic;
class IPhysicsManager;
class ISceneManager;

// Engine-owned module roles. The values follow the registration order the
// desktop applications used historically; the runner expands them into the
// registration sequence and derives the canonical frame plan from it.
enum class EngineModule {
    Animation,
    AssetLoader,
    Graphics,
    Input,
    Memory,
    Physics,
    PipelineState,
    Scene,
    GameLogic,
    Debug,
    // Sentinel for an application-provided module. Never a valid anchor.
    App,
};

// Engine services handed to an application while it creates its own modules.
// The referenced modules outlive the call and the runner retains ownership of
// everything added here.
class EngineServices {
   public:
    EngineServices(ISceneManager& scenes, IPhysicsManager& physics,
                   AnimationManager& animations)
        : m_Scenes(scenes), m_Physics(physics), m_Animations(animations) {}

    // Registers the module immediately after the anchor role, in both the
    // registration sequence and the frame plan.
    void AddModule(std::unique_ptr<IRuntimeModule> module, EngineModule after) {
        m_Modules.emplace_back(std::move(module), after);
    }

    ISceneManager& GetSceneManager() const { return m_Scenes; }
    IPhysicsManager& GetPhysicsManager() const { return m_Physics; }
    AnimationManager& GetAnimationManager() const { return m_Animations; }

    std::vector<std::pair<std::unique_ptr<IRuntimeModule>, EngineModule>>&
    Modules() {
        return m_Modules;
    }

   private:
    ISceneManager& m_Scenes;
    IPhysicsManager& m_Physics;
    AnimationManager& m_Animations;
    std::vector<std::pair<std::unique_ptr<IRuntimeModule>, EngineModule>>
        m_Modules;
};

// Application description consumed by EngineMain. Everything else about the
// application shell (window title composition, platform host selection,
// bootstrap, main loop, runtime-RHI switching, self-capture, finalize order)
// belongs to the engine.
struct AppDescriptor {
    // Window-title prefix and capture diagnostics ("Viewer", "Billiard").
    const char* appName = "";
    // Builds the application's logic once the scene manager exists.
    std::function<std::unique_ptr<IGameLogic>(ISceneManager&)> makeLogic;
    // Optional: creates application-provided frame modules.
    std::function<void(EngineServices&)> makeModules;
    // Installs the runtime-RHI backend selection menu and switch-failure
    // dialog. Applications that keep ImGui hidden leave this off.
    bool rhiSelectionUi = false;
};

}  // namespace My