// The Billiard is an application description only. The engine owns the
// entry point, bootstrap, main loop, platform host selection and the
// runtime-RHI switch orchestration (Core/EngineMain.hpp +
// Core/EngineMainEntry.cpp); the physics regression driver runs through the
// descriptor hooks. The application exports its descriptor through
// GetAppDescriptor().

#include "BilliardGameLogic.hpp"
#include "BilliardPhysicsRegression.hpp"

#include "EngineMain.hpp"

using namespace My;

namespace My {

const AppDescriptor& GetAppDescriptor() {
    static BilliardPhysicsRegression regression;
    static const AppDescriptor descriptor{
        .appName = "Billiard",
        .makeLogic =
            [](ISceneManager& scenes, IPhysicsManager& physics) {
                return std::make_unique<BilliardGameLogic>(scenes, physics);
            },
        // Billiard's ordinary default is OpenGL (CI selects D3D12
        // explicitly through --rhi); macOS defaults to Metal.
        .defaultBackend =
#if defined(OS_MACOS)
            RhiBackend::Metal,
#else
            RhiBackend::OpenGL,
#endif
        .prepareCommandLine =
            [](int argCount, char** argValues) {
                return regression.PrepareCommandLine(argCount, argValues);
            },
        .onFrame =
            [](AppFrameContext& context) {
                return regression.OnFrame(context);
            },
    };
    return descriptor;
}

}  // namespace My
