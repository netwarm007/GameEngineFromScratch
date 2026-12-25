#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

#include "Framework/Manager/RuntimeRoot.hpp"
#include "RhiComposition.hpp"

namespace My {
class GfxConfiguration;
class ISceneManager;
class IAssetReader;

enum class RhiSwitchState { Running, FirstFrame, ExitRequested };

enum class RhiSwitchRequestResult {
    Accepted,
    AlreadyActive,
    Overlapping,
    NotCompiled,
    Unavailable
};

std::string_view RhiSwitchRequestResultName(RhiSwitchRequestResult result);

// Frame-boundary cross-backend switch controller (M4.2). One request at a
// time; selecting the active backend is a no-op; preflight keeps the old
// session on failure; failure after retirement attempts one previous-
// backend reconstruction and reports the failed switch even when recovery
// succeeds; recovery failure requests an orderly exit with both errors.
// The retired session is never reused. Simulation stays paused until the
// restored scene completes a rendered/presented frame (FirstFrame gate);
// the gate is bounded (issue #96): if no usable framebuffer arrives within
// the settle budget (default: 120 frame boundaries or 10 s wall clock,
// whichever comes first) the switch is reported as a failed, not-settled
// switch and an orderly exit is requested instead of waiting forever.
// The budget is also enforced by a watchdog thread that does not depend on
// frame boundaries, so a frame pump parked inside a present cannot hold the
// gate open forever; its pump-death window is several multiples of the settle
// budget so a slow-but-alive pump (software-rendered first frame) still
// reaches a boundary where the frame-boundary checks decide. During the gate
// the backend presents without waiting for a vertical blank and restores
// vsync when the first usable frame publishes.
class RhiSwitchController {
   public:
    using BackendFactory =
        std::function<RhiBackendResult(RhiBackend, BaseApplication&)>;
    using SessionFactory = std::function<RhiSessionResult(
        RhiBackend, IRenderBackend&, ISceneManager&, IAssetReader&,
        std::function<MemorySystem*()>)>;
    using AvailabilityProbe = std::function<std::vector<RhiBackendAvailability>()>;
    using FramebufferQuery = std::function<void(uint32_t&, uint32_t&)>;

    RhiSwitchController(RuntimeRoot& root, RhiStartupComposition& composition,
                        GfxConfiguration& configuration,
                        ISceneManager& sceneManager, IAssetReader& assetReader,
                        std::function<MemorySystem*()> memoryProvider,
                        BackendFactory backendFactory = {},
                        SessionFactory sessionFactory = {},
                        AvailabilityProbe availabilityProbe = {},
                        FramebufferQuery framebufferQuery = {});

    ~RhiSwitchController();

    // Preflight and queue a switch for the next complete frame boundary.
    RhiSwitchRequestResult Request(RhiBackend target);

    // Drive the state machine after root.Tick() (complete frame boundary,
    // after main and secondary viewport submission).
    void ProcessFrameBoundary();

    // Override the FirstFrame settle bound (defaults: 120 frame boundaries
    // or 10 s wall clock, whichever comes first). A non-positive limit
    // disables that check. Applies to the next gate arming; used by tests.
    void SetSettleBound(int maxFrames, std::chrono::milliseconds maxTime);

    static constexpr int kDefaultSettleMaxFrames = 120;
    static constexpr std::chrono::milliseconds kDefaultSettleMaxTime{10000};

    RhiSwitchState State() const { return m_State; }
    // Observation hook for diagnostics and tests: the settle watchdog has
    // failed the currently armed gate.
    bool SettleWatchdogFired() const {
        return m_WatchdogTimedOut.load(std::memory_order_acquire);
    }
    bool IsSimulationPaused() const { return m_State != RhiSwitchState::Running; }
    bool ExitRequested() const { return m_State == RhiSwitchState::ExitRequested; }
    RhiBackend ActiveBackend() const { return m_Composition.backend; }
    const std::string& LastError() const { return m_LastError; }

    // The session modules changed; the caller must rebuild its frame plan.
    bool ConsumeFramePlanDirty();

    // Consume a pending switch-failure event (failed switch, whether recovered
    // or exiting). The GUI shows a persistent error dialog from this event queue
    // rather than per-frame edge detection, which misses synchronous switches.
    // Returns true once per failure, filling msg; false when none pending.
    bool ConsumeSwitchFailure(std::string& msg);

   private:
    // Returns 0 on success; on failure the session is absent and the error
    // is recorded. Never recovers internally.
    int ActivateBackend(RhiBackend target);
    void RecoverPrevious(RhiBackend previous, const std::string& switchError);
    // Arm the FirstFrame settle gate: resets the attempt counter and the
    // wall-clock start so every gate entry gets the full budget.
    void EnterFirstFrameGate();
    // Present without waiting for a vertical blank while the gate is open and
    // restore vsync once it publishes.
    void ApplySwapInterval(int interval);
    // Watchdog that fails a gate whose frame pump never produces a boundary
    // within the settle budget, independently of the frame-boundary checks.
    void ArmSettleWatchdog();
    void CancelSettleWatchdog();

    RuntimeRoot& m_Root;
    RhiStartupComposition& m_Composition;
    GfxConfiguration& m_Configuration;
    ISceneManager& m_SceneManager;
    IAssetReader& m_AssetReader;
    std::function<MemorySystem*()> m_MemoryProvider;
    BackendFactory m_BackendFactory;
    SessionFactory m_SessionFactory;
    AvailabilityProbe m_AvailabilityProbe;
    FramebufferQuery m_FramebufferQuery;

    RhiSwitchState m_State = RhiSwitchState::Running;
    bool m_Pending = false;
    RhiBackend m_PendingTarget = RhiBackend::OpenGL;
    bool m_FramePlanDirty = false;
    std::string m_LastError;
    bool m_HasSwitchFailure = false;
    std::string m_SwitchFailureMsg;
    int m_FirstFrameAttempts = 0;
    std::chrono::steady_clock::time_point m_FirstFrameStart{};
    int m_SettleMaxFrames = kDefaultSettleMaxFrames;
    std::chrono::milliseconds m_SettleMaxTime = kDefaultSettleMaxTime;

    // Settle watchdog: a gate whose frame pump never produces a boundary is
    // failed by this thread instead of waiting for a boundary that never
    // comes. The generation counter invalidates a watchdog when its gate is
    // disarmed, so a late fire cannot request an exit for a settled switch.
    std::thread m_Watchdog;
    std::atomic<uint64_t> m_WatchdogGeneration{0};
    std::atomic<bool> m_WatchdogCancel{false};
    std::atomic<bool> m_WatchdogTimedOut{false};
    std::atomic<int64_t> m_LastBoundaryMs{0};
    std::mutex m_WatchdogMutex;
    std::string m_WatchdogMsg;
};

}  // namespace My