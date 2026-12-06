#include <array>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "FrameScheduler.hpp"
#include "RuntimeModuleGroup.hpp"

using namespace My;

namespace {
int failures = 0;

void Expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAILED: " << message << '\n';
        ++failures;
    }
}

class RecordingModule : _implements_ IFrameModule {
   public:
    RecordingModule(std::string name, std::vector<std::string>& events)
        : m_Name(std::move(name)), m_Events(events) {}

    int Initialize() override {
        m_Events.push_back("init " + m_Name);
        return result;
    }
    void Finalize() override { m_Events.push_back("stop " + m_Name); }
    void Tick() override { m_Events.push_back("tick " + m_Name); }

    int result = 0;

   private:
    std::string m_Name;
    std::vector<std::string>& m_Events;
};

class LifecycleOnlyModule : _implements_ IRuntimeModule {
   public:
    LifecycleOnlyModule(std::string name, std::vector<std::string>& events)
        : m_Name(std::move(name)), m_Events(events) {}

    int Initialize() override {
        m_Events.push_back("init " + m_Name);
        return result;
    }
    void Finalize() override { m_Events.push_back("stop " + m_Name); }

    int result = 0;

   private:
    std::string m_Name;
    std::vector<std::string>& m_Events;
};

void TestSuccessfulLifecycle() {
    std::vector<std::string> events;
    RecordingModule first("first", events), second("second", events);
    RuntimeModuleGroup modules;
    modules.Register(first);
    modules.Register(second);
    TickFrame(modules.GetFrameModules());
    Expect(events.empty(), "no updates before initialization");
    Expect(modules.Initialize() == 0, "initialization succeeds");
    TickFrame(modules.GetFrameModules());
    modules.Finalize();
    Expect(events == std::vector<std::string>{
                         "init first", "init second", "tick first",
                         "tick second", "stop second", "stop first"},
           "forward initialization/update and reverse finalization");
    events.clear();
    modules.Finalize();
    TickFrame(modules.GetFrameModules());
    Expect(events.empty(), "finalization is not repeated");
}

void TestFailureRollbackAndRetry() {
    for (int failingIndex = 0; failingIndex < 3; ++failingIndex) {
        std::vector<std::string> events;
        RecordingModule first("first", events), second("second", events),
            third("third", events);
        RecordingModule* ordered[] = {&first, &second, &third};
        RuntimeModuleGroup modules;
        for (auto* module : ordered) modules.Register(*module);
        ordered[failingIndex]->result = 17;
        Expect(modules.Initialize() == 17, "preserve initialization error");
        std::vector<std::string> expected;
        const std::string names[] = {"first", "second", "third"};
        for (int i = 0; i <= failingIndex; ++i)
            expected.push_back("init " + names[i]);
        for (int i = failingIndex - 1; i >= 0; --i)
            expected.push_back("stop " + names[i]);
        Expect(events == expected,
               "rollback only initialized modules, in reverse order");
        events.clear();
        TickFrame(modules.GetFrameModules());
        Expect(events.empty(), "failed group never updates");
        ordered[failingIndex]->result = 0;
        Expect(modules.Initialize() == 0, "retry after rollback succeeds");
        modules.Finalize();
        Expect(events == std::vector<std::string>{
                             "init first", "init second", "init third",
                             "stop third", "stop second", "stop first"},
               "retry retains registrations and finalizes exactly once");
        events.clear();
        modules.Finalize();
        Expect(events.empty(), "rollback/retry does not double finalize");
    }
}

void TestRegistrationGuards() {
    std::vector<std::string> events;
    RecordingModule first("first", events), second("second", events);
    RuntimeModuleGroup modules;
    modules.Register(first);
    bool rejected = false;
    try {
        modules.Register(first);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    Expect(rejected, "reject duplicate registrations");
    Expect(modules.Initialize() == 0, "initialize guarded group");
    rejected = false;
    try {
        modules.Register(second);
    } catch (const std::logic_error&) {
        rejected = true;
    }
    Expect(rejected, "reject registration after initialization");
    Expect(modules.Initialize() != 0, "reject repeated initialization");
    modules.Finalize();
    Expect(events == std::vector<std::string>{"init first", "stop first"},
           "rejected operations do not modify lifecycle");
}

void TestFrameOrderIndependentOfLifecycle() {
    std::vector<std::string> events;
    RecordingModule first("first", events), second("second", events),
        third("third", events);
    RuntimeModuleGroup modules;
    modules.Register(first);
    modules.Register(second);
    modules.Register(third);
    Expect(modules.Initialize() == 0,
           "initialize independently scheduled group");
    events.clear();

    const std::array<IFrameModule*, 2> frame = {&third, &first};
    TickFrame(frame);
    TickFrame(frame);
    Expect(events == std::vector<std::string>{"tick third", "tick first",
                                            "tick third", "tick first"},
           "frame traversal uses the supplied selection and order");
    events.clear();

    TickFrame(modules.GetFrameModules());
    Expect(events == std::vector<std::string>{"tick first", "tick second",
                                            "tick third"},
           "custom frame traversal does not reorder lifecycle registrations");
    events.clear();
    modules.Finalize();
    Expect(events == std::vector<std::string>{"stop third", "stop second",
                                            "stop first"},
           "frame traversal does not initialize or finalize modules");

    events.clear();
    TickFrame(modules.GetFrameModules());
    Expect(events.empty(),
           "finalized modules are absent from the default frame");
    modules.Register(second);
    Expect(modules.Initialize() == 0, "initialize a new lifecycle");
    events.clear();
    TickFrame(modules.GetFrameModules());
    Expect(events == std::vector<std::string>{"tick second"},
           "new lifecycle does not retain the old frame participants");
    modules.Finalize();
}
void TestLifecycleOnlyModulesExcludedFromFrame() {
    std::vector<std::string> events;
    RecordingModule first("first", events), second("second", events);
    LifecycleOnlyModule service("service", events);
    RuntimeModuleGroup modules;
    modules.Register(first);
    modules.Register(service);
    modules.Register(second);
    Expect(modules.Initialize() == 0, "mixed service/frame group initializes");
    Expect(modules.GetInitializedModules().size() == 3,
           "lifecycle view retains every module");
    const auto frame = modules.GetFrameModules();
    Expect(frame.size() == 2 && frame[0] == &first && frame[1] == &second,
           "frame view preserves only frame participants, in registration order");
    events.clear();
    TickFrame(frame);
    Expect(events == std::vector<std::string>{"tick first", "tick second"},
           "lifecycle-only services never tick");
    modules.Finalize();
    Expect(events == std::vector<std::string>{"tick first", "tick second",
                                            "stop second", "stop service",
                                            "stop first"},
           "service lifecycle finalization stays in reverse registration order");

    LifecycleOnlyModule failing("failing", events);
    failing.result = 19;
    RuntimeModuleGroup rollback;
    rollback.Register(first);
    rollback.Register(failing);
    rollback.Register(second);
    Expect(rollback.Initialize() == 19, "service initialization failure propagates");
    Expect(rollback.GetFrameModules().empty(),
           "rollback empties the initialized frame subset");
}
}  // namespace

int main() {
    TestSuccessfulLifecycle();
    TestFailureRollbackAndRetry();
    TestRegistrationGuards();
    TestFrameOrderIndependentOfLifecycle();
    TestLifecycleOnlyModulesExcludedFromFrame();
    return failures == 0 ? 0 : 1;
}
