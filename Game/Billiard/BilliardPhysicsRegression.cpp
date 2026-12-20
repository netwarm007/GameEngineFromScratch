#include "BilliardPhysicsRegression.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

#include "IApplication.hpp"
#include "ISceneManager.hpp"
#include "Framework/Manager/BaseApplication.hpp"

#if defined(OS_WINDOWS) &&                                                 \
    (defined(MYGE_RUNTIME_RHI) ||                                         \
     (!defined(BILLIARD_USE_D3D12) && !defined(MYGE_USE_VULKAN)))
#include "glad/glad.h"
#endif
#if defined(MYGE_USE_VULKAN) || \
    (defined(MYGE_RUNTIME_RHI) && defined(HAS_VULKAN))
#include "RHI/Vulkan/VulkanGraphicsManager.hpp"
#endif

using namespace My;

namespace {

#if defined(OS_WINDOWS) &&                                                 \
    (defined(MYGE_RUNTIME_RHI) ||                                         \
     (!defined(BILLIARD_USE_D3D12) && !defined(MYGE_USE_VULKAN)))
bool CaptureBilliardFrame(IApplication& app,
                          const std::filesystem::path& path) {
    uint32_t width = 0, height = 0;
    app.GetFramebufferSize(width, height);
    const uint64_t pitch = (uint64_t(width) * 3 + 3) & ~uint64_t(3);
    const uint64_t size = pitch * height;
    if (!width || !height || size > UINT32_MAX - 54) {
        std::cerr << "Invalid Billiard capture dimensions\n";
        return false;
    }
    std::vector<unsigned char> pixels(size);
    GLint framebuffer, readBuffer, alignment;
    glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &framebuffer);
    glGetIntegerv(GL_READ_BUFFER, &readBuffer);
    glGetIntegerv(GL_PACK_ALIGNMENT, &alignment);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glReadBuffer(GL_FRONT);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    glReadPixels(0, 0, width, height, GL_BGR, GL_UNSIGNED_BYTE, pixels.data());
    const auto error = glGetError();
    glBindFramebuffer(GL_READ_FRAMEBUFFER, framebuffer);
    glReadBuffer(readBuffer);
    glPixelStorei(GL_PACK_ALIGNMENT, alignment);
    if (error != GL_NO_ERROR) {
        std::cerr << "Billiard framebuffer capture failed: " << error << '\n';
        return false;
    }
    unsigned char header[54]{};
    auto put32 = [&](int offset, uint32_t value) {
        for (int i = 0; i < 4; ++i) header[offset + i] = value >> (8 * i);
    };
    header[0] = 'B';
    header[1] = 'M';
    put32(2, uint32_t(size) + 54);
    put32(10, 54);
    put32(14, 40);
    put32(18, width);
    put32(22, height);
    header[26] = 1;
    header[28] = 24;
    put32(34, uint32_t(size));
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(header), sizeof(header));
    output.write(reinterpret_cast<const char*>(pixels.data()), pixels.size());
    output.close();
    if (!output) {
        std::cerr << "Cannot write Billiard capture: " << path << '\n';
        return false;
    }
    return true;
}
#endif

}  // namespace

int BilliardPhysicsRegression::PrepareCommandLine(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-physicsRegression") == 0) {
            if (++i == argc || !*argv[i]) {
                std::cerr
                    << "-physicsRegression requires an output directory\n";
                return 2;
            }
            m_Directory = argv[i];
        }
    }
    if (m_Directory.empty()) return 0;
    std::error_code error;
    std::filesystem::create_directories(m_Directory, error);
    if (error) {
        std::cerr << "Cannot create Billiard regression directory: "
                  << error.message() << '\n';
        return 2;
    }
    std::filesystem::remove(m_Directory / "physics-passed", error);
    if (error) {
        std::cerr << "Cannot clear Billiard regression marker: "
                  << error.message() << '\n';
        return 2;
    }
    std::filesystem::remove(m_Directory / "capture-complete", error);
    if (error) {
        std::cerr << "Cannot clear Billiard capture marker: "
                  << error.message() << '\n';
        return 2;
    }
    return 0;
}

int BilliardPhysicsRegression::OnFrame(AppFrameContext& context) {
    if (m_Directory.empty()) return 0;

    BaseApplication& app = context.app;
    ISceneManager& scenes = context.scenes;

    if (context.frameIndex < 0) {
        if (!scenes.GetSceneForRendering()->GetFirstCameraNode()) {
            std::cerr << "BILLIARD_PHYSICS_REGRESSION FAILED: camera missing\n";
            return 1;
        }
        return 0;
    }

    const int frame = context.frameIndex;
    if (frame > 180) {
#if defined(OS_LINUX)
        std::error_code error;
        const bool captured =
            std::filesystem::exists(m_Directory / "capture-complete", error);
        if (error) {
            std::cerr << "BILLIARD_PHYSICS_REGRESSION FAILED: "
                      << error.message() << '\n';
            app.RequestQuit();
            return 1;
        }
        if (captured) app.RequestQuit();
#endif
        return m_Result;
    }

    if (frame < 60) return 0;

    auto scene = scenes.GetSceneForRendering();
    auto cue = scenes.GetSceneGeometryNode("pbb_cue").lock();
    if (!cue) {
        std::cerr << "BILLIARD_PHYSICS_REGRESSION FAILED: cue ball missing\n";
        app.RequestQuit();
        return 1;
    }
    for (const auto& [name, weakNode] : scene->LUT_Name_GeometryNode) {
        if (name.rfind("pbb_", 0) != 0) continue;
        auto node = weakNode.lock();
        if (!node) continue;
        const auto transform = node->GetRenderTransform();
        Vector3f position{transform[3][0], transform[3][1], transform[3][2]};
        if (frame == 60) {
            m_InitialPositions.emplace(name, position);
        } else {
            const auto delta = position - m_InitialPositions.at(name);
            const float displacement =
                std::sqrt(delta[0] * delta[0] + delta[1] * delta[1]);
            if (!std::isfinite(displacement) || !std::isfinite(position[2])) {
                std::cerr << "BILLIARD_PHYSICS_REGRESSION FAILED: "
                             "non-finite ball transform\n";
                app.RequestQuit();
                return 1;
            }
            float& maximum = name == "pbb_cue" ? m_CueDisplacement
                                               : m_OtherDisplacement;
            if (displacement > maximum) maximum = displacement;
        }
    }
    if (app.IsQuit()) return m_Result;

    if (frame == 60) {
#if defined(OS_WINDOWS) && defined(MYGE_RUNTIME_RHI)
        if (context.activeBackend == RhiBackend::OpenGL &&
            !CaptureBilliardFrame(app, m_Directory / "billiard-before.bmp")) {
            app.RequestQuit();
            return 1;
        }
#elif defined(OS_WINDOWS) && !defined(BILLIARD_USE_D3D12) && \
    !defined(MYGE_USE_VULKAN)
        if (!CaptureBilliardFrame(app, m_Directory / "billiard-before.bmp")) {
            app.RequestQuit();
            return 1;
        }
#endif
        app.GetGameLogic()->OnLeftKey();
        return 0;
    }
    if (frame < 180) return 0;

    // frame == 180: threshold check, captures, marker, quit dispatch.
    if (m_CueDisplacement < 0.1f || m_OtherDisplacement < 0.01f) {
        std::cerr << "BILLIARD_PHYSICS_REGRESSION FAILED: cue="
                  << m_CueDisplacement << " other=" << m_OtherDisplacement
                  << '\n';
        app.RequestQuit();
        return 1;
    }
#if defined(OS_WINDOWS) && defined(MYGE_RUNTIME_RHI)
    if (context.activeBackend == RhiBackend::OpenGL &&
        !CaptureBilliardFrame(app, m_Directory / "billiard-after.bmp")) {
        app.RequestQuit();
        return 1;
    }
#elif defined(OS_WINDOWS) && !defined(BILLIARD_USE_D3D12) && \
    !defined(MYGE_USE_VULKAN)
    if (!CaptureBilliardFrame(app, m_Directory / "billiard-after.bmp")) {
        app.RequestQuit();
        return 1;
    }
#endif
    std::ofstream marker(m_Directory / "physics-passed");
    marker << "cue=" << m_CueDisplacement
           << " other=" << m_OtherDisplacement << '\n';
    marker.close();
    if (!marker) {
        std::cerr << "BILLIARD_PHYSICS_REGRESSION FAILED: cannot write result\n";
        app.RequestQuit();
        return 1;
    }
    std::cout << "BILLIARD_PHYSICS_REGRESSION PASSED: cue=" << m_CueDisplacement
              << " other=" << m_OtherDisplacement << std::endl;
    m_Result = 0;

    // Capture/quit dispatch follows the active backend, not the build. Linux
    // completion is driven by the external capture script's capture-complete
    // marker regardless of backend. D3D12/Metal capture paths retire the
    // application themselves once the frame is saved.
#if defined(MYGE_RUNTIME_RHI)
#if !defined(OS_LINUX)
    if (context.activeBackend == RhiBackend::Vulkan) {
#if defined(HAS_VULKAN)
        if (!static_cast<VulkanGraphicsManager*>(context.graphicsManager)
                 ->HasPendingScreenshot()) {
            app.RequestQuit();
        }
#endif
    }
#if defined(OS_WINDOWS)
    else if (context.activeBackend == RhiBackend::OpenGL) {
        app.RequestQuit();
    }
#endif
#endif
#elif defined(MYGE_USE_VULKAN) && !defined(OS_LINUX)
    if (!static_cast<VulkanGraphicsManager*>(context.graphicsManager)
             ->HasPendingScreenshot()) {
        app.RequestQuit();
    }
#elif defined(OS_WINDOWS) && !defined(BILLIARD_USE_D3D12) && \
    !defined(MYGE_USE_VULKAN)
    app.RequestQuit();
#endif
    return m_Result;
}
