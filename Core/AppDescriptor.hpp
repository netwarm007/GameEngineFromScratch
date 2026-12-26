#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "IRuntimeModule.hpp"
#include "RhiStartup.hpp"

namespace My {

class BaseApplication;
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

// Per-frame services handed to the application's optional frame hook. The
// hook runs once before the first frame (frameIndex -1) and then once per
// frame after the tick on desktop builds; WebAssembly keeps its tick-only
// loop and only gets the pre-loop call.
struct AppFrameContext {
    BaseApplication& app;
    ISceneManager& scenes;
    // Active backend of the live composition on runtime-RHI builds; nullopt
    // on legacy builds, where the backend is fixed at build time.
    std::optional<RhiBackend> activeBackend;
    // Session (runtime) or concrete (legacy) graphics manager, exposed for
    // backend-specific screenshot state. Type-erased because the concrete
    // type depends on the build; consumers static_cast under their own
    // platform guards.
    void* graphicsManager;
    int frameIndex;
};

// Application description consumed by EngineMain. Everything else about the
// application shell (window title composition, platform host selection,
// bootstrap, main loop, runtime-RHI switching, self-capture, finalize order)
// belongs to the engine.
struct AppDescriptor {
    // Window-title prefix and capture diagnostics ("Viewer", "Billiard").
    const char* appName = "";
    // Builds the application's logic once the scene and physics managers
    // exist (the physics manager precedes the logic, as the applications
    // constructed them historically).
    std::function<std::unique_ptr<IGameLogic>(ISceneManager&, IPhysicsManager&)>
        makeLogic;
    // Optional: creates application-provided frame modules.
    std::function<void(EngineServices&)> makeModules;
    // Installs the runtime-RHI backend selection menu and switch-failure
    // dialog. Applications that keep ImGui hidden leave this off.
    bool rhiSelectionUi = false;
    // Backend used when no --rhi argument selects one, on runtime-RHI
    // builds. nullopt keeps the engine's platform default. Legacy builds
    // stay define-driven and ignore this field.
    std::optional<RhiBackend> defaultBackend = std::nullopt;
    // Optional application-specific command-line preparation (for example
    // regression output directories and their marker cleanup). Runs after
    // startup-argument resolution on runtime builds and before the
    // configuration on legacy builds; a nonzero result is the process exit
    // code.
    std::function<int(int, char**)> prepareCommandLine;
    // Default sun shadow cascade budget for the graphics configuration
    // (K-41 round 5). 0 or 1 keeps the legacy single global shadow map;
    // "-csm <n>" overrides it per run.
    uint32_t defaultCsmCascades = 0;
    // Optional frame hook, invoked before the first frame (frameIndex -1)
    // and then once per frame after the tick on desktop builds. A nonzero
    // result is the process exit code and quits the application.
    std::function<int(AppFrameContext&)> onFrame;
};

}  // namespace My