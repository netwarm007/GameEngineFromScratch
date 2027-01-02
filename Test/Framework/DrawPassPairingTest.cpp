// K-39 (#165) closing condition: BeginPass/EndPass must stay paired even when a
// pass fails mid-frame.
//
// The review that produced this test found the pairing was only straight-line
// sequencing in GraphicsManager::Draw(), nothing on the render path catches, and
// a skipped EndPass is a real per-backend defect: the OpenGL implementation
// unbinds *and deletes* the frame buffer there, D3D12 performs the render-target
// to shader-resource transition there, Vulkan finishes the render target there.
// Vulkan only reports loudly when the frame still reaches EndFrame; on Windows
// and Linux it is silent. The repo had no pairing assertion at all - the
// begin-without-end shape in Test/RHI/Vulkan/VulkanGraphicsTest.cpp covers
// abandoned-recording recovery, not pairing.
//
// Cases 2, 4 and 6 are the ones that fail without the guard; they are the proof
// that it is load-bearing rather than stylistic. Case 5 pins the guard's own limit:
// a failing EndPass must not escape a destructor.
//
// Headless: no window, no GPU, and no engine library. The passes under test are
// records, so the only engine type needed is Frame. Both loop forms are exercised
// - the unguarded copy taken from GraphicsManager::Draw() and the guarded copy built
// from the production header - so the test compares the two instead of restating
// the guard.

#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "FrameStructure.hpp"
#include "IDispatchPass.hpp"
#include "IDrawPass.hpp"
#include "ScopedPass.hpp"

using namespace My;

namespace {

int g_checks = 0;
int g_failures = 0;

const char* kFailureText = "simulated pass failure";
const char* kEndFailureText = "simulated EndPass failure";

void Check(bool ok, const std::string& what, const std::string& detail = std::string())
{
    ++g_checks;
    if (!ok)
    {
        ++g_failures;
        printf("FAIL: %s", what.c_str());
        if (!detail.empty())
        {
            printf(" [%s]", detail.c_str());
        }
        printf("\n");
    }
}

// A pass that records what the loop did to it, in call order: b/d/e for
// BeginPass, Draw (or Dispatch) and EndPass.
class RecordingDrawPass final : public IDrawPass {
   public:
    RecordingDrawPass(std::string& trace, bool throwInDraw = false, bool throwInEnd = false)
        : m_trace(trace), m_throwInDraw(throwInDraw), m_throwInEnd(throwInEnd)
    {
    }

    void BeginPass(Frame& /*frame*/) override
    {
        m_trace += "b";
        ++begins;
    }

    void Draw(Frame& /*frame*/) override
    {
        m_trace += "d";
        ++draws;
        if (m_throwInDraw)
        {
            throw std::runtime_error(kFailureText);
        }
    }

    void EndPass(Frame& /*frame*/) override
    {
        m_trace += "e";
        ++ends;
        if (m_throwInEnd)
        {
            throw std::runtime_error(kEndFailureText);
        }
    }

    int begins = 0;
    int draws = 0;
    int ends = 0;

   private:
    std::string& m_trace;
    bool m_throwInDraw;
    bool m_throwInEnd;
};

class RecordingDispatchPass final : public IDispatchPass {
   public:
    RecordingDispatchPass(std::string& trace, bool throwInDispatch = false)
        : m_trace(trace), m_throwInDispatch(throwInDispatch)
    {
    }

    void BeginPass(Frame& /*frame*/) override
    {
        m_trace += "b";
        ++begins;
    }

    void Dispatch(Frame& /*frame*/) override
    {
        m_trace += "d";
        ++dispatches;
        if (m_throwInDispatch)
        {
            throw std::runtime_error(kFailureText);
        }
    }

    void EndPass(Frame& /*frame*/) override
    {
        m_trace += "e";
        ++ends;
    }

    int begins = 0;
    int dispatches = 0;
    int ends = 0;

   private:
    std::string& m_trace;
    bool m_throwInDispatch;
};

// The loop under test in both shapes. DrawUnguarded is GraphicsManager::Draw()'s
// pairing as it stands on this branch; DrawGuarded is the same pairing routed
// through the production ScopedPass header.
struct PassSet
{
    std::vector<std::shared_ptr<IDrawPass>> draws;
    std::vector<std::shared_ptr<IDispatchPass>> dispatches;
};

void DrawUnguarded(PassSet& passes, Frame& frame)
{
    for (auto& pDispatchPass : passes.dispatches) {
        pDispatchPass->BeginPass(frame);
        pDispatchPass->Dispatch(frame);
        pDispatchPass->EndPass(frame);
    }
    for (auto& pDrawPass : passes.draws) {
        pDrawPass->BeginPass(frame);
        pDrawPass->Draw(frame);
        pDrawPass->EndPass(frame);
    }
}

void DrawGuarded(PassSet& passes, Frame& frame)
{
    for (auto& pDispatchPass : passes.dispatches) {
        ScopedPass<IDispatchPass> passScope(*pDispatchPass, frame);
        pDispatchPass->Dispatch(frame);
    }
    for (auto& pDrawPass : passes.draws) {
        ScopedPass<IDrawPass> passScope(*pDrawPass, frame);
        pDrawPass->Draw(frame);
    }
}

struct Outcome
{
    bool threw = false;
    std::string error;
};

Outcome Run(void (*loop)(PassSet&, Frame&), PassSet& passes, Frame& frame)
{
    Outcome out;
    try
    {
        loop(passes, frame);
    }
    catch (const std::exception& error)
    {
        out.threw = true;
        out.error = error.what();
    }
    return out;
}

// Frame carries the whole per-frame constant block by value, far too large for a
// stack frame on the CI images (a local `Frame frame;` overflowed the stack before
// printing anything), so every case allocates it.
void CheckNormalPath()
{
    std::string trace;
    PassSet passes;
    auto pass = std::make_shared<RecordingDrawPass>(trace);
    passes.draws.push_back(pass);
    std::unique_ptr<Frame> frame = std::make_unique<Frame>();

    Run(DrawGuarded, passes, *frame);

    Check(trace == "bde", "normal path pairs BeginPass/Draw/EndPass in order", trace);
    Check(pass->begins == 1 && pass->draws == 1 && pass->ends == 1,
          "normal path calls each exactly once", trace);
}

void CheckThrowingDrawPassStaysPaired()
{
    std::string trace;
    auto record = std::make_shared<RecordingDrawPass>(trace, true);
    PassSet passes;
    passes.draws.push_back(record);
    std::unique_ptr<Frame> frame = std::make_unique<Frame>();

    // First record the hole the guard closes: without it, EndPass is never reached.
    Run(DrawUnguarded, passes, *frame);
    Check(record->ends == 0, "unguarded loop leaves the failing pass unended (the hole)",
          trace);

    trace.clear();
    record->begins = record->draws = record->ends = 0;
    Outcome out = Run(DrawGuarded, passes, *frame);
    Check(out.threw && out.error.find(kFailureText) != std::string::npos,
          "the pass' own failure still reaches the caller", out.error);
    Check(record->begins == 1 && record->draws == 1, "failing pass was begun and drawn", trace);
    Check(record->ends == 1, "guarded loop still ends a failing draw pass", trace);
    Check(trace == "bde", "pairing trace on the failure path", trace);
}

void CheckFailureDoesNotSilentlyContinueToNextPass()
{
    std::string trace;
    auto first = std::make_shared<RecordingDrawPass>(trace, true);
    auto second = std::make_shared<RecordingDrawPass>(trace);
    PassSet passes;
    passes.draws.push_back(first);
    passes.draws.push_back(second);
    std::unique_ptr<Frame> frame = std::make_unique<Frame>();

    Outcome out = Run(DrawGuarded, passes, *frame);
    Check(out.threw && out.error.find(kFailureText) != std::string::npos,
          "first pass' failure is not swallowed", out.error);
    Check(first->ends == 1, "first pass is ended", trace);
    Check(second->begins == 0, "the frame is not carried on past a failed pass",
          "second begins=" + std::to_string(second->begins));
}

void CheckThrowingDispatchPassStaysPaired()
{
    std::string trace;
    auto record = std::make_shared<RecordingDispatchPass>(trace, true);
    PassSet passes;
    passes.dispatches.push_back(record);
    std::unique_ptr<Frame> frame = std::make_unique<Frame>();

    Run(DrawUnguarded, passes, *frame);
    Check(record->ends == 0, "unguarded loop leaves the failing dispatch unended (the hole)",
          trace);

    trace.clear();
    record->begins = record->dispatches = record->ends = 0;
    Outcome out = Run(DrawGuarded, passes, *frame);
    Check(out.threw && out.error.find(kFailureText) != std::string::npos,
          "dispatch failure still reaches the caller", out.error);
    Check(record->ends == 1, "guarded loop still ends a failing dispatch pass", trace);
    Check(trace == "bde", "dispatch pairing trace", trace);
}

void CheckEndPassFailureDoesNotTerminate()
{
    std::string trace;
    auto record = std::make_shared<RecordingDrawPass>(trace, false, true);
    PassSet passes;
    passes.draws.push_back(record);
    std::unique_ptr<Frame> frame = std::make_unique<Frame>();

    // EndPass runs in the guard's destructor. Letting its exception escape a
    // destructor is undefined on the unwinding path and terminates the process -
    // observed while writing this test - so the pairing failure is reported instead
    // of rethrown.
    Outcome out = Run(DrawGuarded, passes, *frame);
    Check(!out.threw, "a failing EndPass does not escape the destructor", out.error);
    Check(record->ends == 1, "EndPass ran once", trace);
    Check(trace == "bde", "pairing still happened", trace);
}

void CheckOriginalErrorSurvivesAFailingEndPass()
{
    std::string trace;
    auto record = std::make_shared<RecordingDrawPass>(trace, true, true);
    PassSet passes;
    passes.draws.push_back(record);
    std::unique_ptr<Frame> frame = std::make_unique<Frame>();

    // Draw() throws, so EndPass runs while unwinding. It must still run - that is
    // what the pairing protects - and the error that reaches the caller must stay
    // the original one, not the secondary pairing failure.
    Outcome out = Run(DrawGuarded, passes, *frame);
    Check(out.threw && out.error.find(kFailureText) != std::string::npos,
          "the primary failure is what reaches the caller", out.error);
    Check(out.error.find(kEndFailureText) == std::string::npos,
          "the secondary EndPass error does not replace it", out.error);
    Check(record->ends == 1, "EndPass still runs during unwinding", trace);
    Check(trace == "bde", "pairing trace when both calls fail", trace);
}

}  // namespace

int main()
{
    CheckNormalPath();
    CheckThrowingDrawPassStaysPaired();
    CheckFailureDoesNotSilentlyContinueToNextPass();
    CheckThrowingDispatchPassStaysPaired();
    CheckEndPassFailureDoesNotTerminate();
    CheckOriginalErrorSurvivesAFailingEndPass();

    printf("DrawPassPairingTest: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
