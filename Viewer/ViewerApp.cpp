// The Viewer is an application description only. The engine owns the entry
// point, bootstrap, main loop, platform host selection and the runtime-RHI
// switch orchestration (Core/EngineMain.hpp + Core/EngineMainEntry.cpp);
// the application exports its descriptor through GetAppDescriptor().

#include "ViewerLogic.hpp"
#include "SplashSequence.hpp"

#include "EngineMain.hpp"

using namespace My;

namespace My {

const AppDescriptor& GetAppDescriptor() {
    static const AppDescriptor descriptor{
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
        // K-41 round 5 step 6: Viewer scenes render the sun with four
        // cascaded shadow maps; "-csm 0" restores the legacy single map.
        .defaultCsmCascades = GfxConfiguration::kMaxCsmCascades,
    };
    return descriptor;
}

}  // namespace My
