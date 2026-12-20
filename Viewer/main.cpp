// The Viewer is an application description only. The engine owns the entry
// point, bootstrap, main loop, platform host selection and the runtime-RHI
// switch orchestration (Core/EngineMain.hpp).

// Application headers first, then the engine runner: the runner pulls in the
// platform/RHI configuration aliases, matching the original include order.
#include "ViewerLogic.hpp"
#include "SplashSequence.hpp"

#include "EngineMain.hpp"

using namespace My;

int main(int argc, char** argv) {
    const AppDescriptor descriptor{
        .appName = "Viewer",
        .makeLogic =
            [](ISceneManager& scenes, IPhysicsManager&) {
                return std::make_unique<ViewerLogic>(scenes);
            },
        .makeModules =
            [](EngineServices& services) {
                auto& scenes = services.GetSceneManager();
                auto& physics = services.GetPhysicsManager();
                auto& animations = services.GetAnimationManager();
                services.AddModule(std::make_unique<SplashSequence>(
                                       scenes, physics, animations),
                                   EngineModule::Animation);
            },
        .rhiSelectionUi = true,
    };
    return EngineMain(argc, argv, descriptor);
}