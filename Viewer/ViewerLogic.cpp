#include "ViewerLogic.hpp"

#include "GuiVisibility.hpp"
#include "ISceneManager.hpp"
#include "geommath.hpp"
#ifdef MYGE_CITY_BUILDING_PREVIEW
#include "BaseApplication.hpp"
#include "CityBuildingPreview.hpp"
#include "IGraphicsManager.hpp"
#include "SceneManager.hpp"
#endif

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

using namespace My;
using namespace std;

namespace {
GuiVisibilityRequest ParseGuiVisibilityRequest(const IApplication& app) {
    GuiVisibilityRequest request;
    for (int i = 1; i < app.GetCommandLineArgumentsCount(); ++i) {
        const std::string_view arg = app.GetCommandLineArgument(i);
        if (arg == "--hide-imgui") {
            request.hide = true;
        } else if (arg == "--show-imgui") {
            request.show = true;
        } else if (arg == "--city-building") {
            request.preview = true;
        }
    }
    return request;
}
}  // namespace

ViewerLogic::ViewerLogic(ISceneManager& scenes) : m_Scenes(scenes) {}
ViewerLogic::~ViewerLogic() = default;

int ViewerLogic::Initialize() {
    int result;
    m_SceneCycle = 0;
    m_SceneCycleTick = 0;
    m_SceneCycleReady = false;
    m_SceneCycleKeepOpen = false;
    m_SceneCycleGate = false;
    m_SceneCyclePostReadyTicks = 0;
    m_SceneCycleReadyPath.clear();

    if (!m_pApp) {
        cerr << "[ViewerLogic] Application must be set before initialization\n";
        return -1;
    }

    cout << "[ViewerLogic] Viewer Logic Initialize" << endl;

    // Preview/test launches (--city-building) hide the ImGui overlay by
    // default; --show-imgui or GEFS_SHOW_IMGUI=1 restores it, while
    // --hide-imgui or GEFS_HIDE_IMGUI=1 hides it for any Viewer launch.
    SetGuiOverlayVisible(ResolveGuiOverlayVisible(ParseGuiVisibilityRequest(*m_pApp)));

#ifdef MYGE_CITY_BUILDING_PREVIEW
    std::vector<std::filesystem::path> buildings;
    for (int i = 1; i < m_pApp->GetCommandLineArgumentsCount(); ++i) {
        if (std::string_view(m_pApp->GetCommandLineArgument(i)) == "-screenshot") {
            ++i;
            continue;
        }
        if (std::string_view(m_pApp->GetCommandLineArgument(i)) != "--city-building") continue;
        if (buildings.size() == 2 || ++i >= m_pApp->GetCommandLineArgumentsCount()) {
            cerr << "[ViewerLogic] Pass one or two --city-building <manifest or directory> options\n";
            return -1;
        }
        buildings.emplace_back(m_pApp->GetCommandLineArgument(i));
    }
    if (!buildings.empty()) {
        try {
            for (auto& path : buildings) {
                if (std::filesystem::is_directory(path)) path /= "building.stream";
            }
            m_City = std::make_unique<CityBuildingPreview>(dynamic_cast<SceneManager&>(m_Scenes),
                                                           buildings.front(), buildings.back());
        } catch (const std::exception& error) {
            cerr << "[ViewerLogic] Cannot load city building: " << error.what() << '\n';
            return -1;
        }
        return 0;
    }
#endif

    // options such as "-screenshot <path>" are consumed elsewhere; skip them
    std::string scene_filename;
    std::string vegetation_catalog;
    std::string vegetation_species;
    for (int i = 1; i < m_pApp->GetCommandLineArgumentsCount(); i++) {
        std::string arg = m_pApp->GetCommandLineArgument(i);
        if (arg == "-vegetation") {
            if (i + 2 >= m_pApp->GetCommandLineArgumentsCount()) {
                cerr << "[ViewerLogic] -vegetation requires a catalog and "
                        "species ID\n";
                return -1;
            }
            vegetation_catalog = m_pApp->GetCommandLineArgument(++i);
            vegetation_species = m_pApp->GetCommandLineArgument(++i);
            continue;
        }
        if (arg == "-sceneCycle") {
            if (++i >= m_pApp->GetCommandLineArgumentsCount()) {
                cerr << "[ViewerLogic] -sceneCycle requires 0, 1 or 2\n";
                return -1;
            }
            const std::string phase = m_pApp->GetCommandLineArgument(i);
            if (phase != "0" && phase != "1" && phase != "2") {
                cerr << "[ViewerLogic] Invalid -sceneCycle phase\n";
                return -1;
            }
            m_SceneCycle = phase[0] - '0';
            continue;
        }
        if (arg == "--keep-open") {
            // Escape hatch: hold the window after the scene-cycle ready
            // marker (interactive verification); never affects non-cycle use.
            m_SceneCycleKeepOpen = true;
            continue;
        }
        if (arg == "-screenshot") {
            // An in-app screenshot owns the exit for this run (issue #96:
            // gate-driven runs keep their existing termination path).
            m_SceneCycleGate = true;
            if (++i >= m_pApp->GetCommandLineArgumentsCount()) break;
            continue;
        }
        if (arg == "--hide-imgui" || arg == "--show-imgui") continue;
        if (!arg.empty() && arg[0] == '-') {
            i++;
            continue;
        }
        scene_filename = arg;
        break;
    }

    if (m_SceneCycle != 0) {
        if (const char* path = std::getenv("GEFS_SCREENSHOT_WAIT_FOR")) {
            m_SceneCycleReadyPath = path;
        }
        // A readiness marker or in-app screenshot means another path owns
        // the termination (CI gates); do not auto-quit those runs (issue #96).
        if (!m_SceneCycleReadyPath.empty()) m_SceneCycleGate = true;
        if (!m_SceneCycleReadyPath.empty()) {
            std::error_code error;
            std::filesystem::remove(m_SceneCycleReadyPath, error);
            if (error) {
                cerr << "[ViewerLogic] Cannot clear scene-cycle marker: "
                     << error.message() << '\n';
                return -1;
            }
        }
    }

    if (!scene_filename.empty()) {
        cout << "[ViewerLogic] Loading Scene: " << scene_filename << endl;
        result = m_Scenes.LoadScene(scene_filename.c_str());
    } else {
        cout << "[ViewerLogic] Loading Splash Scene" << endl;
        result = m_Scenes.LoadScene("Scene/splash.ogex");
    }

    if (result != 0) return result;
    if (!vegetation_catalog.empty()) {
        return m_Scenes.LoadVegetationSpecies(vegetation_catalog.c_str(),
                                              vegetation_species.c_str());
    }
    return 0;
}

void ViewerLogic::Finalize() {
#ifdef MYGE_CITY_BUILDING_PREVIEW
    m_City.reset();
    m_InteractionHeld = false;
#endif
    cout << "[ViewerLogic] Finalize" << endl;
}

void ViewerLogic::Tick() {
#ifdef MYGE_CITY_BUILDING_PREVIEW
    if (m_City) {
        try {
            auto* host = dynamic_cast<BaseApplication*>(m_pApp);
            const auto* graphics = host ? host->GetGraphicsManager() : nullptr;
            m_City->Tick(graphics ? graphics->GetCanvasAspectRatio() : 0,
                         graphics && graphics->SupportsAreaLightShadows());
        } catch (const std::exception& error) {
            cerr << "[ViewerLogic] City streaming failed: " << error.what() << '\n';
            m_pApp->RequestQuit();
        }
        return;
    }
#endif
    if (m_SceneCycle == 0) return;
    if (m_SceneCycleReady) {
        // Issue #96: without an owning gate the ready marker must also be
        // the start of self-termination: a few settled frames stay available
        // for capture, then the run quits on its own (exit code 0). Runs
        // with a screenshot/gate consumer or --keep-open keep exiting
        // through their existing owner (unchanged behavior).
        if (m_SceneCycleGate || m_SceneCycleKeepOpen) return;
        if (++m_SceneCyclePostReadyTicks == kSceneCycleQuitAfterFrames) {
            cout << "SCENE_CYCLE_QUIT after " << m_SceneCyclePostReadyTicks
                 << " post-ready frames" << endl;
            m_pApp->RequestQuit();
        }
        return;
    }
    ++m_SceneCycleTick;
    const char* scene = nullptr;
    if (m_SceneCycleTick == 8) scene = "Scene/billiard.ogex";
    if (m_SceneCycleTick == 16 && m_SceneCycle == 2)
        scene = "Scene/splash.ogex";
    if (scene) {
        if (m_Scenes.LoadScene(scene) != 0) {
            cerr << "[ViewerLogic] Scene-cycle load failed: " << scene << '\n';
            m_pApp->RequestQuit();
            return;
        }
        cout << "SCENE_CYCLE_LOADED " << scene << endl;
    }
    if (m_SceneCycleTick == (m_SceneCycle == 1 ? 16 : 24)) {
        if (!m_SceneCycleReadyPath.empty()) {
            std::ofstream marker(m_SceneCycleReadyPath);
            marker << m_SceneCycle << '\n';
            marker.close();
            if (!marker) {
                cerr << "[ViewerLogic] Cannot write scene-cycle marker\n";
                m_pApp->RequestQuit();
                return;
            }
        }
        cout << "SCENE_CYCLE_READY phase=" << m_SceneCycle << endl;
        m_SceneCycleReady = true;
    }
}

void ViewerLogic::OnLeftKeyDown() {
#ifdef MYGE_CITY_BUILDING_PREVIEW
    if (m_City) return m_City->Move(0, -1);
#endif
    auto& scene = m_Scenes.GetSceneForRendering();
    if (scene) {
        auto pCameraNode = scene->GetFirstCameraNode();
        if (pCameraNode) {
            auto local_axis = pCameraNode->GetLocalAxis();
            Vector3f camera_x_axis = local_axis[0];

            // pan camera along its local axis -x direction
            pCameraNode->MoveBy(camera_x_axis * -1.0f);
            auto target = pCameraNode->GetTarget();
            target -= camera_x_axis;
            pCameraNode->SetTarget(target);
        }
    }
}

void ViewerLogic::OnRightKeyDown() {
#ifdef MYGE_CITY_BUILDING_PREVIEW
    if (m_City) return m_City->Move(0, 1);
#endif
    auto& scene = m_Scenes.GetSceneForRendering();
    if (scene) {
        auto pCameraNode = scene->GetFirstCameraNode();
        if (pCameraNode) {
            auto local_axis = pCameraNode->GetLocalAxis();
            Vector3f camera_x_axis = local_axis[0];

            // pan along camera local axis x direction
            pCameraNode->MoveBy(camera_x_axis);
            auto target = pCameraNode->GetTarget();
            target += camera_x_axis;
            pCameraNode->SetTarget(target);
        }
    }
}

void ViewerLogic::OnUpKeyDown() {
#ifdef MYGE_CITY_BUILDING_PREVIEW
    if (m_City) return m_City->Move(1, 0);
#endif
    auto& scene = m_Scenes.GetSceneForRendering();
    if (scene) {
        auto pCameraNode = scene->GetFirstCameraNode();
        if (pCameraNode) {
            auto local_axis = pCameraNode->GetLocalAxis();
            Vector3f camera_y_axis = local_axis[1];

            // lifting camera along its local axis y direction
            pCameraNode->MoveBy(camera_y_axis);
            auto target = pCameraNode->GetTarget();
            target += camera_y_axis;
            pCameraNode->SetTarget(target);
        }
    }
}

void ViewerLogic::OnDownKeyDown() {
#ifdef MYGE_CITY_BUILDING_PREVIEW
    if (m_City) return m_City->Move(-1, 0);
#endif
    auto& scene = m_Scenes.GetSceneForRendering();
    if (scene) {
        auto pCameraNode = scene->GetFirstCameraNode();
        if (pCameraNode) {
            auto local_axis = pCameraNode->GetLocalAxis();
            Vector3f camera_y_axis = local_axis[1];

            // lifting camera along its local axis -y direction
            pCameraNode->MoveBy(camera_y_axis * -1.0f);
            auto target = pCameraNode->GetTarget();
            target -= camera_y_axis;
            pCameraNode->SetTarget(target);
        }
    }
}

void ViewerLogic::OnAnalogStick(int id, float deltaX, float deltaY) {
    if (id == 1) {
#ifdef MYGE_CITY_BUILDING_PREVIEW
        if (m_City) return m_City->Look(deltaX, deltaY);
#endif
        auto& scene = m_Scenes.GetSceneForRendering();
        if (scene) {
            auto pCameraNode = scene->GetFirstCameraNode();
            if (pCameraNode) {
                pCameraNode->RotateBy(deltaY / (-1800 * 2.0 * PI), 0.0f, 0.0f);
                pCameraNode->RotateBy(0.0f, 0.0f, deltaX / (-1800 * 2.0 * PI));
            }
        }
    }
}

#ifdef MYGE_CITY_BUILDING_PREVIEW
void ViewerLogic::OnButton1Down() {
    if (m_City && !m_InteractionHeld) {
        m_InteractionHeld = true;
        m_City->Interact();
    }
}

void ViewerLogic::OnButton1Up() { m_InteractionHeld = false; }
#endif
