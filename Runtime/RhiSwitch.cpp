#include "RhiSwitch.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <utility>

#include "Framework/Common/GfxConfiguration.hpp"
#include "Framework/Interface/IAssetReader.hpp"
#include "Framework/Interface/ISceneManager.hpp"

using namespace My;

namespace {
// The watchdog waits this long past the settle deadline before failing a gate,
// so a frame boundary that is merely late still gets to make the settle
// decision (and keep its own diagnostic) instead of being pre-empted.
constexpr auto kWatchdogGrace = std::chrono::milliseconds(250);
constexpr auto kWatchdogPoll = std::chrono::milliseconds(50);
// The watchdog is the stuck-pump backstop, not a stricter settle check: a
// software-rendered first frame after a switch can legitimately take far
// longer than the settle budget while the pump stays alive, so the pump-death
// timeout is several multiples of the budget. Only a pump that produces no
// boundary at all across that window is treated as parked in a present.
constexpr int64_t kWatchdogPumpDeathFactor = 6;
constexpr int64_t kWatchdogPumpDeathFloorMs = 5000;

int64_t NowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
}  // namespace

std::string_view My::RhiSwitchRequestResultName(RhiSwitchRequestResult result) {
    switch (result) {
        case RhiSwitchRequestResult::Accepted:
            return "accepted";
        case RhiSwitchRequestResult::AlreadyActive:
            return "already-active";
        case RhiSwitchRequestResult::Overlapping:
            return "overlapping";
        case RhiSwitchRequestResult::NotCompiled:
            return "not-compiled";
        case RhiSwitchRequestResult::Unavailable:
            return "unavailable";
    }
    return "unknown";
}

RhiSwitchController::RhiSwitchController(
    RuntimeRoot& root, RhiStartupComposition& composition,
    GfxConfiguration& configuration, ISceneManager& sceneManager,
    IAssetReader& assetReader, std::function<MemorySystem*()> memoryProvider,
    BackendFactory backendFactory, SessionFactory sessionFactory,
    AvailabilityProbe availabilityProbe, FramebufferQuery framebufferQuery)
    : m_Root(root),
      m_Composition(composition),
      m_Configuration(configuration),
      m_SceneManager(sceneManager),
      m_AssetReader(assetReader),
      m_MemoryProvider(std::move(memoryProvider)),
      m_BackendFactory(backendFactory ? std::move(backendFactory)
                                      : BackendFactory(CreateRhiBackendObject)),
      m_SessionFactory(sessionFactory
                           ? std::move(sessionFactory)
                           : SessionFactory(CreateRhiSessionModules)),
      m_AvailabilityProbe(availabilityProbe
                              ? std::move(availabilityProbe)
                              : AvailabilityProbe(ProbeRhiStartupAvailability)),
      m_FramebufferQuery(std::move(framebufferQuery)) {}

RhiSwitchController::~RhiSwitchController() { CancelSettleWatchdog(); }

RhiSwitchRequestResult RhiSwitchController::Request(RhiBackend target) {
    if (m_State != RhiSwitchState::Running || m_Pending) {
        return RhiSwitchRequestResult::Overlapping;
    }
    if (target == m_Composition.backend) {
        return RhiSwitchRequestResult::AlreadyActive;
    }
    for (const auto& availability : m_AvailabilityProbe()) {
        if (availability.backend != target) continue;
        if (availability.state == RhiAvailability::NotCompiled) {
            m_LastError = availability.reason;
            return RhiSwitchRequestResult::NotCompiled;
        }
        if (availability.state == RhiAvailability::RuntimeUnavailable) {
            m_LastError = availability.reason;
            return RhiSwitchRequestResult::Unavailable;
        }
    }
    m_Pending = true;
    m_PendingTarget = target;
    return RhiSwitchRequestResult::Accepted;
}

void RhiSwitchController::ProcessFrameBoundary() {
    if (m_State == RhiSwitchState::ExitRequested) return;

    m_LastBoundaryMs.store(NowMs(), std::memory_order_relaxed);

    if (m_State == RhiSwitchState::FirstFrame) {
        // A frame pump parked inside a present produces no further boundary, so
        // the settle budget above can never be evaluated; the watchdog thread
        // reports that case here with its own diagnostic.
        if (m_WatchdogTimedOut.load(std::memory_order_acquire)) {
            CancelSettleWatchdog();
            m_State = RhiSwitchState::ExitRequested;
            {
                std::lock_guard<std::mutex> lock(m_WatchdogMutex);
                m_LastError = m_WatchdogMsg;
            }
            m_HasSwitchFailure = true;
            m_SwitchFailureMsg = m_LastError;
            std::cerr << "RHI switch: " << m_LastError << "; exiting orderly\n";
            return;
        }

        // Publish success only after a rendered/presented frame at a usable
        // framebuffer size; a minimized/zero-size window waits without
        // busy-looping (one check per frame boundary) but only up to the
        // settle bound (issue #96): past it the switch is an explicit
        // failure with a diagnostic and an orderly exit, never a hang.
        uint32_t width = 0, height = 0;
        if (m_FramebufferQuery) {
            m_FramebufferQuery(width, height);
        } else {
            m_Root.Application()->GetFramebufferSize(width, height);
        }
        if (width > 0 && height > 0) {
            m_State = RhiSwitchState::Running;
            m_LastError.clear();
            CancelSettleWatchdog();
            m_WatchdogTimedOut.store(false, std::memory_order_relaxed);
            ApplySwapInterval(1);
            std::cout << "RHI switch complete: "
                      << RhiBackendName(m_Composition.backend) << '\n';
            return;
        }
        ++m_FirstFrameAttempts;
        const bool framesExhausted =
            m_SettleMaxFrames > 0 && m_FirstFrameAttempts >= m_SettleMaxFrames;
        const bool timeExhausted =
            m_SettleMaxTime.count() > 0 &&
            std::chrono::steady_clock::now() - m_FirstFrameStart >=
                m_SettleMaxTime;
        if (!framesExhausted && !timeExhausted) return;
        CancelSettleWatchdog();
        m_State = RhiSwitchState::ExitRequested;
        m_LastError = "switch not settled: framebuffer " +
                      std::to_string(width) + "x" + std::to_string(height) +
                      " after " + std::to_string(m_FirstFrameAttempts) +
                      " frames";
        m_HasSwitchFailure = true;
        m_SwitchFailureMsg = m_LastError;
        std::cerr << "RHI switch: " << m_LastError << "; exiting orderly\n";
        return;
    }

    if (!m_Pending) return;
    m_Pending = false;

    const RhiBackend previous = m_Composition.backend;
    const RhiBackend target = m_PendingTarget;
    if (ActivateBackend(target) != 0) {
        RecoverPrevious(previous, m_LastError);
        return;
    }
    EnterFirstFrameGate();
}

void RhiSwitchController::SetSettleBound(int maxFrames,
                                         std::chrono::milliseconds maxTime) {
    m_SettleMaxFrames = maxFrames;
    m_SettleMaxTime = maxTime;
}

void RhiSwitchController::EnterFirstFrameGate() {
    m_State = RhiSwitchState::FirstFrame;
    m_FirstFrameAttempts = 0;
    m_FirstFrameStart = std::chrono::steady_clock::now();
    // A recreated window's composition surface may not be realized yet, so a
    // vsync-bound present can park on a vblank that never arrives; present
    // without waiting until the gate publishes, then restore vsync.
    ApplySwapInterval(0);
    ArmSettleWatchdog();
}

void RhiSwitchController::ApplySwapInterval(int interval) {
    if (auto* backend = m_Root.Backend()) {
        backend->SetSwapInterval(interval);
    }
}

void RhiSwitchController::ArmSettleWatchdog() {
    CancelSettleWatchdog();
    m_WatchdogTimedOut.store(false, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(m_WatchdogMutex);
        m_WatchdogMsg.clear();
    }
    if (m_SettleMaxTime.count() <= 0) return;
    const uint64_t generation = ++m_WatchdogGeneration;
    const int64_t budgetMs = m_SettleMaxTime.count();
    // Pump-death detection runs on its own, much longer window than the
    // settle budget: slow-but-alive pumps (software rendering first frame)
    // must reach a frame boundary where the settle checks own the decision.
    const int64_t pumpDeathMs =
        std::max(budgetMs * kWatchdogPumpDeathFactor,
                 budgetMs + kWatchdogPumpDeathFloorMs);
    const int64_t armedMs = NowMs();
    m_WatchdogCancel.store(false, std::memory_order_relaxed);
    m_Watchdog = std::thread([this, generation, pumpDeathMs, armedMs] {
        while (!m_WatchdogCancel.load(std::memory_order_relaxed) &&
               m_WatchdogGeneration.load(std::memory_order_relaxed) ==
                   generation) {
            const int64_t now = NowMs();
            // A boundary after arming proves the frame pump is alive, so the
            // frame-boundary settle checks own the decision; the deadline then
            // follows the most recent boundary and keeps watching in case the
            // pump dies later.
            const int64_t last =
                std::max(armedMs, m_LastBoundaryMs.load(std::memory_order_relaxed));
            const int64_t deadline = last + pumpDeathMs + kWatchdogGrace.count();
            if (now < deadline) {
                const int64_t remaining = deadline - now;
                std::this_thread::sleep_for(
                    std::chrono::milliseconds(std::min<int64_t>(
                        remaining, kWatchdogPoll.count())));
                continue;
            }
            break;
        }
        if (m_WatchdogCancel.load(std::memory_order_acquire) ||
            m_WatchdogGeneration.load(std::memory_order_acquire) != generation) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(m_WatchdogMutex);
            m_WatchdogMsg =
                "switch not settled: frame pump produced no frame boundary "
                "within the settle budget";
        }
        // The gate may have been disarmed while the message was written; do not
        // request an exit for a switch that already settled.
        if (m_WatchdogCancel.load(std::memory_order_acquire) ||
            m_WatchdogGeneration.load(std::memory_order_acquire) != generation) {
            return;
        }
        // Ask the application to leave before publishing the flag, so a frame
        // boundary that observes the flag never sees a live application.
        if (auto* app = m_Root.Application()) {
            app->RequestQuit();
        }
        m_WatchdogTimedOut.store(true, std::memory_order_release);
    });
}

void RhiSwitchController::CancelSettleWatchdog() {
    m_WatchdogCancel.store(true, std::memory_order_relaxed);
    ++m_WatchdogGeneration;
    if (m_Watchdog.joinable()) {
        m_Watchdog.join();
    }
}

int RhiSwitchController::ActivateBackend(RhiBackend target) {
    // If a prior failed switch already tore the window down, recreate it even
    // for a backend that normally keeps its window (e.g. recovering to D3D12
    // after an OpenGL switch failed post-retirement): initializing on a missing
    // window would otherwise fail and defeat recovery.
    const bool windowAbsent = !m_Composition.application->GetMainWindowHandler();
    const bool recreateWindow =
        m_Composition.recreateWindowOnReconstruction ||
        RhiBackendRequiresWindowRecreation(target) ||
        windowAbsent;

    // Clear the host's borrowed session pointers before retirement: window
    // teardown routes resize messages through them.
    m_Composition.application->BindSessionManagers(nullptr, nullptr);
    m_Root.RetireSessionForReconstruction(recreateWindow);
    m_Composition.graphicsManager.reset();
    m_Composition.pipelineStateManager.reset();

    // Verification-only failure injection (GEFS_RHI_SWITCH_FAIL_ONCE=1): force
    // a single post-retirement failure to exercise recovery and the error UI.
    // Self-clearing so subsequent switches succeed; never affects normal runs.
    if (const char* failOnce = std::getenv("GEFS_RHI_SWITCH_FAIL_ONCE");
        failOnce && failOnce[0] == '1') {
#ifdef _WIN32
        _putenv_s("GEFS_RHI_SWITCH_FAIL_ONCE", "");
#else
        unsetenv("GEFS_RHI_SWITCH_FAIL_ONCE");
#endif
        m_LastError = "GEFS_RHI_SWITCH_FAIL_ONCE: injected ActivateBackend failure";
        std::cerr << "RHI switch: " << m_LastError << '\n';
        return -1;
    }

    auto backendResult = m_BackendFactory(target, *m_Composition.application);
    if (!backendResult.backend) {
        // The retired backend object stays alive (finalized) so recovery can
        // still drain through the root's backend pointer; it is replaced
        // only once the target backend exists.
        m_LastError = "backend creation failed: " + backendResult.error;
        std::cerr << "RHI switch: " << m_LastError << '\n';
        return -1;
    }

    m_Root.Platform()->OnBackendSwitch(target);
    if (recreateWindow) backendResult.backend->CreateMainWindow();

    m_Composition.sessionBackend = std::move(backendResult.backend);
    m_Composition.backend = target;
    m_Composition.recreateWindowOnReconstruction =
        backendResult.recreateWindowOnReconstruction;
    m_Composition.fixOpenGLPerspectiveMatrix =
        backendResult.fixOpenGLPerspectiveMatrix;
    m_Configuration.fixOpenGLPerspectiveMatrix =
        backendResult.fixOpenGLPerspectiveMatrix;
    m_Composition.application->SetRenderConvention(
        backendResult.fixOpenGLPerspectiveMatrix);

    m_Root.SetHost(*m_Composition.application, *m_Root.Platform(),
                   *m_Composition.sessionBackend);
    const int prepared = m_Root.PrepareReconstructedSession(recreateWindow);
    if (prepared != 0) {
        m_LastError = "native initialization failed (error " +
                      std::to_string(prepared) + ")";
        std::cerr << "RHI switch: " << m_LastError << '\n';
        return -1;
    }

    auto session = m_SessionFactory(target, *m_Composition.sessionBackend,
                                    m_SceneManager, m_AssetReader,
                                    m_MemoryProvider);
    if (!session.modules.graphicsManager ||
        !session.modules.pipelineStateManager) {
        m_LastError = "session creation failed: " + session.error;
        std::cerr << "RHI switch: " << m_LastError << '\n';
        return -1;
    }
    m_Composition.pipelineStateManager =
        std::move(session.modules.pipelineStateManager);
    m_Composition.graphicsManager = std::move(session.modules.graphicsManager);
    m_Composition.application->BindSessionManagers(
        m_Composition.graphicsManager.get(),
        m_Composition.pipelineStateManager.get());
    m_Root.RegisterSessionModule(*m_Composition.graphicsManager);
    m_Root.RegisterSessionModule(*m_Composition.pipelineStateManager);
    const int activated = m_Root.Session().Activate(
        [this] { m_Root.Backend()->WaitForGraphicsIdle(); });
    if (activated != 0) {
        m_Composition.graphicsManager.reset();
        m_Composition.pipelineStateManager.reset();
        m_LastError =
            "session activation failed (error " + std::to_string(activated) + ")";
        std::cerr << "RHI switch: " << m_LastError << '\n';
        return -1;
    }
    m_Root.Backend()->OnSessionActivated();
    m_FramePlanDirty = true;
    return 0;
}

void RhiSwitchController::RecoverPrevious(RhiBackend previous,
                                          const std::string& switchError) {
    std::cerr << "RHI switch to " << RhiBackendName(m_PendingTarget)
              << " failed: " << switchError << "; recovering "
              << RhiBackendName(previous) << '\n';
    if (ActivateBackend(previous) == 0) {
        // The failed switch is reported even when recovery succeeds.
        m_LastError = "switch failed: " + switchError + "; recovered " +
                      std::string(RhiBackendName(previous));
        m_HasSwitchFailure = true;
        m_SwitchFailureMsg = m_LastError;
        EnterFirstFrameGate();
        return;
    }
    m_LastError = "switch failed: " + switchError + "; recovery failed: " +
                  m_LastError;
    m_HasSwitchFailure = true;
    m_SwitchFailureMsg = m_LastError;
    std::cerr << "RHI switch: " << m_LastError << "; exiting orderly\n";
    m_State = RhiSwitchState::ExitRequested;
}

bool RhiSwitchController::ConsumeSwitchFailure(std::string& msg) {
    if (!m_HasSwitchFailure) return false;
    msg = m_SwitchFailureMsg;
    m_HasSwitchFailure = false;
    return true;
}

bool RhiSwitchController::ConsumeFramePlanDirty() {
    const bool dirty = m_FramePlanDirty;
    m_FramePlanDirty = false;
    return dirty;
}