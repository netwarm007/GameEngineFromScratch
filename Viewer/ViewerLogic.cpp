#include "ViewerLogic.hpp"

#include "ISceneManager.hpp"
#include "geommath.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

using namespace My;
using namespace std;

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

void ViewerLogic::Finalize() { cout << "[ViewerLogic] Finalize" << endl; }

void ViewerLogic::Tick() {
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
