// Engine-provided application entry point (K-26 engine-entry phasing,
// phase 2): applications export My::GetAppDescriptor() and no longer define
// main() themselves. This source is attached to the EngineEntry interface,
// so every application compiles it with its own platform defines — the
// header-only runner still sees the consuming application's RHI
// configuration aliases.
//
// Platform entry quirks are absorbed here: SDL headers may rewrite main to
// SDL_main unless SDL_MAIN_HANDLED is set first (the legacy SDL OpenGL host
// pulls them in through EngineMain.hpp); WinMain/wmain and the emscripten
// main loop stay unnecessary for the current console-subsystem applications
// and are claimed by this file should they ever be needed.

#define SDL_MAIN_HANDLED

#include "EngineMain.hpp"

namespace My {
// Defined by the application (Viewer/Billiard): the single engine-agnostic
// description of the executable.
const AppDescriptor& GetAppDescriptor();
}  // namespace My

int main(int argc, char** argv) {
    return My::EngineMain(argc, argv, My::GetAppDescriptor());
}
