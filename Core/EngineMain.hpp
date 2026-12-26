#pragma once

// Engine-owned application entry point.
//
// The runner owns the bootstrap, the main loop, the runtime-RHI switch
// orchestration, the self-capture contract and System ownership. Applications
// describe themselves with an AppDescriptor and forward here.
//
// This runner is header-only on purpose. The per-application RHI configuration
// aliases (TGraphicsManager/TPipelineStateManager and IS_OPENGL) are mutually
// exclusive in a single translation unit, so the runner has to be compiled
// with the consuming application's platform defines. The compiled-Core split
// with an explicit platform-host seam is a follow-up step; see
// docs/architecture/runtime-rhi-switching-roadmap.md.

#include "AppDescriptor.hpp"

#include "GfxConfiguration.hpp"
#include "config.h"

#include "IFrameModule.hpp"
#include "IGameLogic.hpp"
#include "IGraphicsManager.hpp"
#include "IPipelineStateManager.hpp"

#include "AnimationManager.hpp"
#include "AssetLoader.hpp"
#include "DebugManager.hpp"
#include "InputManager.hpp"
#include "MemoryManager.hpp"
#include "GuiContext.hpp"
#include "OGEX.hpp"
#include "Bullet/BulletPhysicsManager.hpp"
#include "SceneManager.hpp"
#include "SceneResourceLoader.hpp"

#if defined(MYGE_RUNTIME_RHI)
#include "RhiComposition.hpp"
#include "Framework/Manager/RuntimeRoot.hpp"
#include "RhiSwitch.hpp"
#include "RhiFrameDriver.hpp"
#include "IRhiSelectionProvider.hpp"

#include <iostream>
#if defined(OS_WINDOWS)
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <vector>

#include <zlib.h>

#include "glad/glad.h"
#endif
#else
#if defined(MYGE_USE_VULKAN)
#include "VulkanApplication.hpp"
#include "RHI/Vulkan/VulkanGraphicsManager.hpp"
#elif defined(OS_WEBASSEMBLY)
#include "Platform/Sdl/OpenGLApplication.hpp"
#elif defined(OS_MACOS)
#include "CocoaMetalApplication.h"
#elif defined(OS_WINDOWS)
#if defined(MYGE_APP_WIN32_OPENGL_HOST)
#include "Platform/Windows/OpenGLApplication.hpp"
#else
#include "D3d12Application.hpp"
#endif
#else
#if defined(HAS_SDL2)
#include "Platform/Sdl/OpenGLApplication.hpp"
#else
#include "Platform/Linux/OpenGLApplication.hpp"
#endif
#endif

#if defined(MYGE_USE_VULKAN)
#elif defined(OS_ANDROID) || defined(OS_WEBASSEMBLY)
#include "RHI/OpenGL/OpenGLESConfig.hpp"
#elif defined(OS_MACOS)
#include "RHI/Metal/MetalConfig.hpp"
#elif defined(OS_WINDOWS) && !defined(MYGE_APP_WIN32_OPENGL_HOST)
#include "RHI/D3d/D3d12Config.hpp"
#else
#include "RHI/OpenGL/OpenGLConfig.hpp"
#endif
#endif

#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#if defined(OS_WEBASSEMBLY)
#include <emscripten.h>

#include <functional>
#endif  // defined(OS_WEBASSEMBLY)

#include "imgui.h"

namespace My {

#if defined(OS_WEBASSEMBLY)
inline std::function<void()> loop;
inline void main_loop() { loop(); }
#endif  // defined(OS_WEBASSEMBLY)

#if defined(OS_WINDOWS) && defined(MYGE_RUNTIME_RHI)
namespace detail {
// Minimal 8-bit RGB PNG writer (filter 0), mirroring the D3D12/Vulkan
// self-capture contract without pulling in an image library.
inline bool WriteViewerCapturePng(const std::filesystem::path& path,
                                  uint32_t width, uint32_t height,
                                  const std::vector<unsigned char>& rgb) {
    auto put32 = [](std::vector<unsigned char>& out, uint32_t value) {
        for (int i = 3; i >= 0; --i) out.push_back((value >> (8 * i)) & 0xFF);
    };
    auto chunk = [&](std::vector<unsigned char>& out, const char* type,
                     const std::vector<unsigned char>& data) {
        put32(out, static_cast<uint32_t>(data.size()));
        const size_t start = out.size();
        out.insert(out.end(), type, type + 4);
        out.insert(out.end(), data.begin(), data.end());
        uint32_t crc = 0xFFFFFFFFu;
        for (size_t i = start; i < out.size(); ++i) {
            crc ^= out[i];
            for (int k = 0; k < 8; ++k)
                crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
        put32(out, crc ^ 0xFFFFFFFFu);
    };
    std::vector<unsigned char> ihdr;
    put32(ihdr, width);
    put32(ihdr, height);
    ihdr.push_back(8);  // bit depth
    ihdr.push_back(2);  // color type: truecolor RGB
    ihdr.push_back(0);
    ihdr.push_back(0);
    ihdr.push_back(0);
    const size_t stride = size_t(width) * 3;
    std::vector<unsigned char> raw;
    raw.reserve((stride + 1) * height);
    for (uint32_t y = 0; y < height; ++y) {
        raw.push_back(0);  // filter: none
        // glReadPixels returns bottom-up rows; PNG stores top-down.
        const unsigned char* row = rgb.data() + size_t(height - 1 - y) * stride;
        raw.insert(raw.end(), row, row + stride);
    }
    uLongf bound = compressBound(static_cast<uLong>(raw.size()));
    std::vector<unsigned char> idat(bound);
    if (compress2(idat.data(), &bound, raw.data(),
                  static_cast<uLong>(raw.size()), Z_BEST_SPEED) != Z_OK) {
        return false;
    }
    idat.resize(bound);
    std::vector<unsigned char> png = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    chunk(png, "IHDR", ihdr);
    chunk(png, "IDAT", idat);
    chunk(png, "IEND", {});
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(png.data()),
                 static_cast<std::streamsize>(png.size()));
    output.close();
    return static_cast<bool>(output);
}

inline bool CaptureFramebufferToPng(IApplication& app,
                                    const std::filesystem::path& path,
                                    const char* appName) {
    uint32_t width = 0, height = 0;
    app.GetFramebufferSize(width, height);
    if (!width || !height) {
        std::cerr << "Invalid " << appName << " capture dimensions\n";
        return false;
    }
    std::vector<unsigned char> pixels(size_t(width) * height * 3);
    GLint framebuffer, readBuffer, alignment;
    glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &framebuffer);
    glGetIntegerv(GL_READ_BUFFER, &readBuffer);
    glGetIntegerv(GL_PACK_ALIGNMENT, &alignment);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glReadBuffer(GL_FRONT);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());
    const auto error = glGetError();
    glBindFramebuffer(GL_READ_FRAMEBUFFER, framebuffer);
    glReadBuffer(readBuffer);
    glPixelStorei(GL_PACK_ALIGNMENT, alignment);
    if (error != GL_NO_ERROR) {
        std::cerr << appName << " framebuffer capture failed: " << error << '\n';
        return false;
    }
    return WriteViewerCapturePng(path, width, height, pixels);
}
}  // namespace detail
#endif

inline int EngineMain(int argc, char** argv, const AppDescriptor& descriptor) {
    int ret;
    GuiContext gui;

#if defined(MYGE_RUNTIME_RHI)
    auto parsed = ParseRhiStartupArguments(
        std::span<char* const>(argv, static_cast<size_t>(argc)));
    if (!parsed.options) {
        std::cerr << parsed.error << '\n';
        return 1;
    }
    RhiStartupOptions& rhiOptions = *parsed.options;
    const auto availability = ProbeRhiStartupAvailability();
    if (rhiOptions.listBackends) {
        for (const auto& entry : availability) {
            std::cout << RhiBackendName(entry.backend) << ": ";
            switch (entry.state) {
                case RhiAvailability::NotCompiled:
                    std::cout << "not compiled";
                    break;
                case RhiAvailability::RuntimeUnavailable:
                    std::cout << "runtime unavailable";
                    break;
                case RhiAvailability::ReadyForInitialization:
                    std::cout << "ready to attempt initialization";
                    break;
            }
            if (!entry.reason.empty()) std::cout << " (" << entry.reason << ')';
            std::cout << '\n';
        }
        return 0;
    }
#if defined(OS_WINDOWS)
    constexpr RhiBackend platformDefaultBackend = RhiBackend::D3d12;
#elif defined(OS_MACOS)
    constexpr RhiBackend platformDefaultBackend = RhiBackend::Metal;
#else
    constexpr RhiBackend platformDefaultBackend = RhiBackend::OpenGL;
#endif
    const RhiBackend defaultBackend =
        descriptor.defaultBackend.value_or(platformDefaultBackend);
    const auto selection = ResolveRhiStartupBackend(
        rhiOptions.requestedBackend, defaultBackend, availability);
    if (!selection.backend) {
        std::cerr << selection.error << '\n';
        return 1;
    }
#if defined(OS_WINDOWS)
    // The Win32 OpenGL host has no RHI-level self-capture. Honor the shared
    // GEFS_SCREENSHOT_PATH contract in the main loop (45s render gate or an
    // explicit GEFS_SCREENSHOT_WAIT_FOR marker, then retire), so headless CI
    // can grab the presented frame without a visible interactive desktop.
    std::filesystem::path openglScreenshotPath;
    std::filesystem::path openglScreenshotGate;
    const bool openglScreenshotRequested =
        *selection.backend == RhiBackend::OpenGL &&
        std::getenv("GEFS_SCREENSHOT_PATH") != nullptr;
    if (openglScreenshotRequested) {
        openglScreenshotPath = std::getenv("GEFS_SCREENSHOT_PATH");
        if (const auto* gate = std::getenv("GEFS_SCREENSHOT_WAIT_FOR"))
            openglScreenshotGate = gate;
    }
    const auto openglCaptureStart = std::chrono::steady_clock::now();
    // Software rasterizers plus switch pauses can delay scene loading past
    // the default gate; switch runs extend it via the environment.
    int openglGateSeconds = 45;
    if (const auto* gateEnv = std::getenv("GEFS_SCREENSHOT_GATE_SECONDS")) {
        const int parsed = std::atoi(gateEnv);
        if (parsed > 0 && parsed <= 600) openglGateSeconds = parsed;
    }
#endif
    if (descriptor.prepareCommandLine) {
        const int prepared = descriptor.prepareCommandLine(argc, argv);
        if (prepared != 0) return prepared;
    }
    const std::string windowTitle = std::string(descriptor.appName) +
        std::string(" - ") + std::string(RhiStartupPlatformName()) + "/" +
        std::string(RhiBackendName(*selection.backend)) + " (" +
        std::string(RhiStartupHostName(*selection.backend)) + ")";
    GfxConfiguration config(8, 8, 8, 8, 24, 8, 4, 1024, 768, windowTitle.c_str());
#else
    if (descriptor.prepareCommandLine) {
        const int prepared = descriptor.prepareCommandLine(argc, argv);
        if (prepared != 0) return prepared;
    }
#if defined(MYGE_APP_WIN32_OPENGL_HOST)
    const std::string windowTitle =
        std::string(descriptor.appName) + " (Win32/OpenGL)";
    GfxConfiguration config(8, 8, 8, 8, 24, 8, 4, 1024, 768,
                            windowTitle.c_str());
#else
    GfxConfiguration config(8, 8, 8, 8, 24, 8, 4, 1024, 768,
                            descriptor.appName);
#endif
#if defined(IS_OPENGL)
    config.fixOpenGLPerspectiveMatrix = true;
#endif
#endif
    // K-41 round 5: sun shadow cascades. The descriptor opts the application
    // in; "-csm <n>" overrides the budget per run for verification captures.
    config.csmCascadeCount = descriptor.defaultCsmCascades;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "-csm") {
            const int cascades = std::atoi(argv[i + 1]);
            if (cascades < 0 ||
                cascades > static_cast<int>(
                    GfxConfiguration::kMaxCsmCascades)) {
                std::cerr << "Invalid -csm value; expected 0.."
                          << GfxConfiguration::kMaxCsmCascades << '\n';
                return 1;
            }
            config.csmCascadeCount = static_cast<uint32_t>(cascades);
        }
    }
#if !defined(MYGE_RUNTIME_RHI)
#if defined(MYGE_USE_VULKAN)
    VulkanApplication app(config);
#elif defined(OS_MACOS)
    CocoaMetalApplication app(config);
#elif defined(OS_WINDOWS) && !defined(MYGE_APP_WIN32_OPENGL_HOST)
    D3d12Application app(config);
#else
    OpenGLApplication app(config);
#endif
#endif
    AssetLoader assetLoader;
    MemoryManager memoryManager;
    OgexParser sceneParser;
    SceneResourceLoader sceneResources(assetLoader);
    SceneManager sceneManager(assetLoader, sceneParser, sceneResources);
    BulletPhysicsManager physicsManager(sceneManager);
    std::unique_ptr<IGameLogic> gameLogic =
        descriptor.makeLogic
            ? descriptor.makeLogic(sceneManager, physicsManager)
            : nullptr;
    if (!gameLogic) {
        std::cerr << descriptor.appName
                  << ": the app descriptor provided no game logic\n";
        return 1;
    }
    InputManager inputManager(*gameLogic);
    AnimationManager animationManager(sceneManager);
    // Application-provided modules are created here: after every engine module
    // they may depend on, and before the debug manager, preserving the
    // historical construction (and therefore destruction) order.
    EngineServices services(sceneManager, physicsManager, animationManager);
    if (descriptor.makeModules) descriptor.makeModules(services);
#ifdef DEBUG
    DebugManager debugManager;
#endif
#if defined(MYGE_RUNTIME_RHI)
    // Same-backend reconstruction cycles requested for verification runs
    // (M3.6); executed once after the first presented frame.
    int rhiReconstructCycles = 0;
    for (size_t i = 0; i + 1 < rhiOptions.applicationArguments.size(); ++i) {
        if (std::string(rhiOptions.applicationArguments[i]) ==
            "--rhi-reconstruct") {
            rhiReconstructCycles =
                std::atoi(rhiOptions.applicationArguments[i + 1]);
        }
    }

    // Scheduled cross-backend switches for verification runs (M4):
    // --rhi-switch backend@frame,backend@frame,...
    std::vector<RhiSwitchStep> rhiSwitchSchedule;
    for (size_t i = 0; i + 1 < rhiOptions.applicationArguments.size(); ++i) {
        if (std::string(rhiOptions.applicationArguments[i]) != "--rhi-switch") {
            continue;
        }
        std::string spec = rhiOptions.applicationArguments[i + 1];
        size_t start = 0;
        while (start < spec.size()) {
            size_t comma = spec.find(',', start);
            if (comma == std::string::npos) comma = spec.size();
            std::string step = spec.substr(start, comma - start);
            size_t at = step.find('@');
            auto backend = at == std::string::npos
                               ? std::nullopt
                               : ParseRhiBackendName(step.substr(0, at));
            if (!backend || at == std::string::npos) {
                std::cerr << "Invalid --rhi-switch step: " << step << '\n';
                return 1;
            }
            rhiSwitchSchedule.push_back(
                {*backend, std::atoi(step.substr(at + 1).c_str())});
            start = comma + 1;
        }
    }

    RuntimeRoot root;
    auto composed = CreateRhiStartupComposition(
        *selection.backend, config, sceneManager, assetLoader,
        [&root] { return root.GetMemorySystem(); });
    if (!composed.composition) {
        std::cerr << composed.error << '\n';
        return 1;
    }
    BaseApplication& app = *composed.composition->application;
    IGraphicsManager* graphicsManager = composed.composition->graphicsManager.get();
    // M5.1: backend-selection UI provider. Bound to the switch controller after
    // it is constructed (below); until then the menu shows the startup backend.
    struct AppRhiSelection : public IRhiSelectionProvider {
        RhiSwitchController* controller = nullptr;
        RhiBackend initial;
        std::vector<RhiBackendAvailability> Backends() override {
            return ProbeRhiStartupAvailability();
        }
        RhiBackend ActiveBackend() override {
            return controller ? controller->ActiveBackend() : initial;
        }
        int RequestSwitch(RhiBackend target) override {
            return controller ? static_cast<int>(controller->Request(target)) : -1;
        }
        bool IsSwitching() override {
            return controller && controller->IsSimulationPaused();
        }
        std::string SwitchStatus() override {
            return controller ? controller->LastError() : std::string();
        }
        bool ConsumeSwitchFailure(std::string& msg) override {
            return controller && controller->ConsumeSwitchFailure(msg);
        }
    };
    AppRhiSelection rhiSelection;
    rhiSelection.initial = *selection.backend;
    if (descriptor.rhiSelectionUi) {
        graphicsManager->SetRhiSelectionProvider(&rhiSelection);
    }
    IPipelineStateManager* pipelineStateManager =
        composed.composition->pipelineStateManager.get();
    auto* platformHost = dynamic_cast<IPlatformHost*>(&app);
    IRenderBackend* renderBackend =
        composed.composition->sessionBackend
            ? composed.composition->sessionBackend.get()
            : dynamic_cast<IRenderBackend*>(&app);
    if (!platformHost || !renderBackend) {
        std::cerr << "Selected backend does not provide a platform host\n";
        return 1;
    }
    root.SetHost(app, *platformHost, *renderBackend);
#elif defined(MYGE_USE_VULKAN)
    VulkanPipelineStateManager pipelineStateManager(app.GetRHI(), assetLoader);
    VulkanGraphicsManager graphicsManager(app.GetRHI(), sceneManager, pipelineStateManager);
#elif defined(OS_MACOS)
    TPipelineStateManager pipelineStateManager;
    TGraphicsManager graphicsManager(sceneManager, pipelineStateManager,
                                     [&app] { return (void*)app.GetMetalView(); });
#elif defined(OS_WINDOWS) && !defined(MYGE_APP_WIN32_OPENGL_HOST)
    TPipelineStateManager pipelineStateManager;
    TGraphicsManager graphicsManager(
        app.GetRHI(), sceneManager, pipelineStateManager,
        [&app] { return app.GetMemorySystem(); });
#else
    TPipelineStateManager pipelineStateManager;
    TGraphicsManager graphicsManager(sceneManager, pipelineStateManager);
#endif

    // The switch driver holds references to these borrowed session-manager
    // pointers and refreshes them on every reconstruction, so plans must
    // re-read them at use time rather than capturing them once.
#if defined(MYGE_RUNTIME_RHI)
    const auto currentGraphics = [&]() -> IGraphicsManager* {
        return graphicsManager;
    };
    const auto currentPipeline = [&]() -> IPipelineStateManager* {
        return pipelineStateManager;
    };
#else
    const auto currentGraphics = [&]() -> IGraphicsManager* {
        return &graphicsManager;
    };
    const auto currentPipeline = [&]() -> IPipelineStateManager* {
        return &pipelineStateManager;
    };
#endif

    // The registration sequence is the engine's canonical role order with the
    // application modules inserted after their anchor. The frame plan is the
    // same sequence restricted to the frame participants (services such as the
    // asset loader, input and memory managers are not frame modules).
    struct ModuleSlot {
        EngineModule role;
        IRuntimeModule* module;
    };
    const auto buildSequence = [&](IGraphicsManager* graphics,
                                   IPipelineStateManager* pipeline) {
        std::vector<ModuleSlot> sequence;
        const auto appendRole = [&sequence](EngineModule role,
                                            IRuntimeModule* module) {
            sequence.push_back({role, module});
        };
        const auto appendAppModules = [&](EngineModule anchor) {
            for (auto& entry : services.Modules()) {
                if (entry.second == anchor) {
                    sequence.push_back({EngineModule::App, entry.first.get()});
                }
            }
        };
        appendRole(EngineModule::Animation, &animationManager);
        appendAppModules(EngineModule::Animation);
        appendRole(EngineModule::AssetLoader, &assetLoader);
        appendAppModules(EngineModule::AssetLoader);
        appendRole(EngineModule::Graphics, graphics);
        appendAppModules(EngineModule::Graphics);
        appendRole(EngineModule::Input, &inputManager);
        appendAppModules(EngineModule::Input);
        appendRole(EngineModule::Memory, &memoryManager);
        appendAppModules(EngineModule::Memory);
        appendRole(EngineModule::Physics, &physicsManager);
        appendAppModules(EngineModule::Physics);
        appendRole(EngineModule::PipelineState, pipeline);
        appendAppModules(EngineModule::PipelineState);
        appendRole(EngineModule::Scene, &sceneManager);
        appendAppModules(EngineModule::Scene);
        appendRole(EngineModule::GameLogic, gameLogic.get());
        appendAppModules(EngineModule::GameLogic);
#ifdef DEBUG
        appendRole(EngineModule::Debug, &debugManager);
        appendAppModules(EngineModule::Debug);
#endif
        return sequence;
    };
    const auto sequence = buildSequence(currentGraphics(), currentPipeline());

    // Registration uses the typed overloads so the application keeps its
    // borrowed manager pointers (input routing, resize notification, ...).
    const auto registerWithApp = [&](const ModuleSlot& slot) {
        switch (slot.role) {
            case EngineModule::Animation:
                app.RegisterManagerModule(&animationManager);
                break;
            case EngineModule::AssetLoader:
                app.RegisterManagerModule(&assetLoader);
                break;
            case EngineModule::Graphics:
                app.RegisterManagerModule(
                    static_cast<IGraphicsManager*>(slot.module));
                break;
            case EngineModule::Input:
                app.RegisterManagerModule(&inputManager);
                break;
            case EngineModule::Memory:
                app.RegisterManagerModule(&memoryManager);
                break;
            case EngineModule::Physics:
                app.RegisterManagerModule(&physicsManager);
                break;
            case EngineModule::PipelineState:
                app.RegisterManagerModule(
                    static_cast<IPipelineStateManager*>(slot.module));
                break;
            case EngineModule::Scene:
                app.RegisterManagerModule(&sceneManager);
                break;
            case EngineModule::GameLogic:
                app.RegisterManagerModule(gameLogic.get());
                break;
            case EngineModule::Debug:
#ifdef DEBUG
                app.RegisterManagerModule(&debugManager);
#else
                // Never present: the runner only appends this role under DEBUG.
                app.RegisterManagerModule(slot.module);
#endif
                break;
            case EngineModule::App:
                app.RegisterManagerModule(slot.module);
                break;
        }
    };

    const auto buildFramePlan = [&] {
        std::vector<IFrameModule*> plan;
        for (const auto& slot :
             buildSequence(currentGraphics(), currentPipeline())) {
            if (auto* frameModule = dynamic_cast<IFrameModule*>(slot.module)) {
                plan.push_back(frameModule);
            }
        }
        return plan;
    };
    // Simulation pauses during a switch; rendering, input, and asset loading
    // continue (no catch-up interval accumulates).
    const auto buildPausedFramePlan = [&] {
        std::vector<IFrameModule*> plan = {currentGraphics()};
#ifdef DEBUG
        plan.push_back(&debugManager);
#endif
        return plan;
    };

#if defined(MYGE_RUNTIME_RHI)
    // The borrowed argument strings and filtered pointer array live in
    // rhiOptions until main exits, outliving the application.
    app.SetCommandLineParameters(
        static_cast<int>(rhiOptions.applicationArguments.size()) - 1,
        rhiOptions.applicationArguments.data());
#else
    app.SetCommandLineParameters(argc, argv);
#endif

#if defined(MYGE_RUNTIME_RHI)
    // Persistent CPU services outlive every render session; the session slot
    // owns the replaceable graphics/pipeline managers. Frame order stays the
    // historical interleaved registration order via buildFramePlan.
    // RegisterManagerModule additionally binds the host's borrowed manager
    // pointers (input routing, resize notification); the application's own
    // module group is never initialized on the root path.
    for (const auto& slot : sequence) {
        if (slot.role == EngineModule::Graphics ||
            slot.role == EngineModule::PipelineState) {
            continue;
        }
        registerWithApp(slot);
        root.RegisterPersistentModule(*slot.module);
    }
    root.RegisterSessionModule(*graphicsManager);
    root.RegisterSessionModule(*pipelineStateManager);
    app.BindSessionManagers(graphicsManager, pipelineStateManager);
#else
    for (const auto& slot : sequence) {
        registerWithApp(slot);
    }
#endif

    // Initialize ImGui
    ret = gui.Initialize();
    if (ret != 0) return ret;
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
    io.ConfigFlags |= ImGuiConfigFlags_ViewportsEnable;

    // The executable path must be known before resolving asset paths.
    ret = assetLoader.Initialize();
    if (ret != 0) return ret;
    auto font_path = assetLoader.GetFileRealPath("Fonts/NotoSansMonoCJKsc-VF.ttf");

    ImVector<ImWchar> ranges;
    ImFontGlyphRangesBuilder builder;
    builder.AddText((const char*)u8"辐屏擎渲帧钮");                        // Add a string (here "Hello world" contains 7 unique characters)
    builder.AddRanges(io.Fonts->GetGlyphRangesChineseSimplifiedCommon()); // Add one of the default ranges
    builder.BuildRanges(&ranges);                          // Build the final result (ordered ranges with all the unique characters submitted)

    io.Fonts->AddFontFromFileTTF(font_path.c_str(), 16.0f, NULL, ranges.Data);

    ImGui::StyleColorsDark();

    ImGuiStyle& im_style = ImGui::GetStyle();
    if (io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable) {
        im_style.WindowRounding = 0.0f;
        im_style.Colors[ImGuiCol_WindowBg].w = 1.0f;
    }

    // Create Main Window
#if defined(MYGE_RUNTIME_RHI)
    renderBackend->CreateMainWindow();
#else
    app.CreateMainWindow();
#endif

#if defined(MYGE_RUNTIME_RHI)
    ret = root.Initialize();
    if (ret != 0) {
        root.Finalize();
        return ret;
    }
    root.SetFramePlan(buildFramePlan());
    RhiSwitchController switchController(
        root, *composed.composition, config, sceneManager, assetLoader,
        [&root] { return root.GetMemorySystem(); });
    if (descriptor.rhiSelectionUi) {
        rhiSelection.controller = &switchController;
    }
    RhiFrameDriver frameDriver(
        switchController, root, *composed.composition, app, inputManager,
        sceneManager, assetLoader, graphicsManager, pipelineStateManager,
        [&root] { return root.GetMemorySystem(); }, rhiSwitchSchedule,
        rhiReconstructCycles,
        RhiFrameDriver::Hooks{
            [&](bool paused) {
                root.SetFramePlan(paused ? buildPausedFramePlan()
                                         : buildFramePlan());
            },
            [&]() {
                // The switch built a fresh GraphicsManager/GuiSubPass; re-bind
                // the selection provider so the backend menu and switch-failure
                // dialog remain reachable (Finding 5), and reflect the active
                // backend in the window title (M5.1).
                if (descriptor.rhiSelectionUi) {
                    graphicsManager->SetRhiSelectionProvider(&rhiSelection);
                }
                const RhiBackend active = switchController.ActiveBackend();
                const std::string title =
                    std::string(descriptor.appName) + " - " +
                    std::string(RhiStartupPlatformName()) + "/" +
                    std::string(RhiBackendName(active)) + " (" +
                    std::string(RhiStartupHostName(active)) + ")";
                if (platformHost) platformHost->SetWindowTitle(title.c_str());
            }});
#else
    ret = app.Initialize();
    if (ret != 0) {
        app.Finalize();
        return ret;
    }
#endif

    // Application frame hook: frameIndex -1 before the first frame, then the
    // tick number after each tick. The runtime path reports the live
    // composition backend; legacy builds have no runtime backend.
    auto invokeFrameHook = [&](int frameIndex) -> int {
        if (!descriptor.onFrame) return 0;
        AppFrameContext context{
            app,
            sceneManager,
#if defined(MYGE_RUNTIME_RHI)
            std::optional<RhiBackend>(composed.composition->backend),
            static_cast<void*>(graphicsManager),
#else
            std::optional<RhiBackend>(),
            static_cast<void*>(&graphicsManager),
#endif
            frameIndex};
        return descriptor.onFrame(context);
    };
    const int preFrameHook = invokeFrameHook(-1);
    if (preFrameHook != 0) {
#if defined(MYGE_RUNTIME_RHI)
        root.Finalize();
#else
        app.Finalize();
#endif
        ImGui::DestroyContext();
        return preFrameHook;
    }

    // Drive the modules ahead
#if defined(OS_WEBASSEMBLY)
    auto main_loop = [] { app.Tick(); };

    emscripten_set_main_loop(main_loop, 0, true);
#else
    int frameIndex = 0;
    while (!app.IsQuit()) {
#if defined(MYGE_RUNTIME_RHI)
        if (frameDriver.Tick() != 0) ret = 1;
#else
        app.Tick();
#endif
#if defined(OS_WINDOWS) && defined(MYGE_RUNTIME_RHI)
        if (openglScreenshotRequested) {
            const bool ready =
                openglScreenshotGate.empty()
                    ? std::chrono::steady_clock::now() - openglCaptureStart >=
                          std::chrono::seconds(openglGateSeconds)
                    : std::filesystem::exists(openglScreenshotGate);
            if (ready) {
                if (detail::CaptureFramebufferToPng(app, openglScreenshotPath,
                                                    descriptor.appName)) {
                    std::cout << descriptor.appName
                              << " OpenGL framebuffer capture saved: "
                              << openglScreenshotPath.string() << '\n';
                } else {
                    std::cerr << descriptor.appName
                              << " OpenGL framebuffer capture failed\n";
                }
                app.RequestQuit();
            }
        }
#endif
        ++frameIndex;
        const int frameHook = invokeFrameHook(frameIndex);
        if (frameHook != 0) {
            ret = frameHook;
            app.RequestQuit();
        }
    }
#endif

#if !defined(OS_WEBASSEMBLY)
    // Finalize App
#if defined(MYGE_RUNTIME_RHI)
    root.Finalize();
#else
    app.Finalize();
#endif
#endif

    return ret;
}

}  // namespace My