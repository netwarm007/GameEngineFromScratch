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
// Cases 2, 4 and 6 are the ones that fail before ScopedPass; they are the proof
// that the guard is load-bearing rather than stylistic.
//
// Headless: no window, no GPU. GraphicsManager's base implementation is the
// graphics-only one, so the loop under test runs against recording passes.

#include <cstdio>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>

#include "GraphicsManager.hpp"
#include "IDispatchPass.hpp"
#include "IDrawPass.hpp"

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

// A pass that records what the manager did to it, in call order: b/d/e for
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

// m_DrawPasses / m_DispatchPasses are protected, so the probe can install passes
// without going through a backend.
class ProbeManager final : public GraphicsManager {
   public:
    void AddDrawPass(std::shared_ptr<IDrawPass> pass)
    {
        m_DrawPasses.push_back(std::move(pass));
    }

    void AddDispatchPass(std::shared_ptr<IDispatchPass> pass)
    {
        m_DispatchPasses.push_back(std::move(pass));
    }
};

bool ThrowsWith(const std::function<void()>& run, const char* expected)
{
    try
    {
        run();
    }
    catch (const std::exception& error)
    {
        return std::string(error.what()).find(expected) != std::string::npos;
    }
    return false;
}

void CheckNormalPath()
{
    std::string trace;
    ProbeManager manager;
    auto pass = std::make_shared<RecordingDrawPass>(trace);
    manager.AddDrawPass(pass);

    manager.Draw();

    Check(trace == "bde", "normal path pairs BeginPass/Draw/EndPass in order", trace);
    Check(pass->begins == 1 && pass->draws == 1 && pass->ends == 1,
          "normal path calls each exactly once", trace);
}

void CheckThrowingDrawPassStaysPaired()
{
    std::string trace;
    ProbeManager manager;
    auto pass = std::make_shared<RecordingDrawPass>(trace, true);
    manager.AddDrawPass(pass);

    Check(ThrowsWith([&]() { manager.Draw(); }, kFailureText),
          "the pass' own failure still reaches the caller", trace);
    Check(pass->begins == 1 && pass->draws == 1, "failing pass was begun and drawn", trace);
    // The assertion the repo was missing. Before ScopedPass this trace reads "bd"
    // with ends == 0: a leaked, still-bound framebuffer on OpenGL, a resource
    // stuck in render-target state on D3D12, an open render target on Vulkan.
    Check(pass->ends == 1, "failing draw pass is still ended", trace);
    Check(trace == "bde", "pairing trace on the failure path", trace);
}

void CheckFailureDoesNotSilentlyContinueToNextPass()
{
    std::string trace;
    ProbeManager manager;
    auto first = std::make_shared<RecordingDrawPass>(trace, true);
    auto second = std::make_shared<RecordingDrawPass>(trace);
    manager.AddDrawPass(first);
    manager.AddDrawPass(second);

    Check(ThrowsWith([&]() { manager.Draw(); }, kFailureText),
          "first pass' failure is not swallowed", trace);
    Check(first->ends == 1, "first pass is ended", trace);
    Check(second->begins == 0, "the frame is not carried on past a failed pass",
          "second begins=" + std::to_string(second->begins));
}

void CheckThrowingDispatchPassStaysPaired()
{
    std::string trace;
    ProbeManager manager;
    auto pass = std::make_shared<RecordingDispatchPass>(trace, true);
    manager.AddDispatchPass(pass);

    Check(ThrowsWith([&]() { manager.Draw(); }, kFailureText),
          "dispatch failure still reaches the caller", trace);
    Check(pass->ends == 1, "failing dispatch pass is still ended", trace);
    Check(trace == "bde", "dispatch pairing trace", trace);
}

void CheckEndPassFailureIsNotSwallowed()
{
    std::string trace;
    ProbeManager manager;
    auto pass = std::make_shared<RecordingDrawPass>(trace, false, true);
    manager.AddDrawPass(pass);

    Check(ThrowsWith([&]() { manager.Draw(); }, kEndFailureText),
          "an EndPass failure on the normal path is reported, not hidden", trace);
    Check(pass->ends == 1, "EndPass ran once", trace);
}

void CheckOriginalErrorSurvivesAFailingEndPass()
{
    std::string trace;
    ProbeManager manager;
    auto pass = std::make_shared<RecordingDrawPass>(trace, true, true);
    manager.AddDrawPass(pass);

    // Draw() throws, so EndPass runs while unwinding. It must still run - that is
    // what the pairing protects - and its secondary error must not replace the
    // original diagnosis, since throwing from a destructor mid-unwind would
    // terminate the process instead.
    Check(ThrowsWith([&]() { manager.Draw(); }, kFailureText),
          "the primary failure is what reaches the caller", trace);
    Check(pass->ends == 1, "EndPass still runs during unwinding", trace);
    Check(trace == "bde", "pairing trace when both calls fail", trace);
}

}  // namespace

int main()
{
    CheckNormalPath();
    CheckThrowingDrawPassStaysPaired();
    CheckFailureDoesNotSilentlyContinueToNextPass();
    CheckThrowingDispatchPassStaysPaired();
    CheckEndPassFailureIsNotSwallowed();
    CheckOriginalErrorSurvivesAFailingEndPass();

    printf("DrawPassPairingTest: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
