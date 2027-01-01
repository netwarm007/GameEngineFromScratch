#pragma once
#include <exception>
#include <iostream>

#include "FrameStructure.hpp"

namespace My {

// Pairs a pass' BeginPass/EndPass so the pairing survives an exception thrown
// between them.
//
// This exists because the framework has no `catch` anywhere on the render path,
// and a skipped `EndPass` is not cosmetic on any backend: the OpenGL
// implementation unbinds *and deletes* the frame buffer there, D3D12 performs
// the render-target to shader-resource transition there, and Vulkan finishes the
// render target there. Vulkan only complains loudly when the frame still reaches
// EndFrame; Windows and Linux stay silent.
//
// A failing EndPass is reported rather than rethrown, because this body runs in a
// destructor: on the unwinding path a second exception calls std::terminate and
// destroys the primary diagnosis. That was not a theory - the first version of
// this guard, which let EndPass propagate on the normal path, terminated the
// process in Test/Framework/DrawPassPairingTest.cpp. Reporting keeps the pairing
// failure visible without taking the original error down with it.
template <typename Pass>
class ScopedPass {
   public:
    ScopedPass(Pass& pass, Frame& frame) : m_pass(pass), m_frame(frame) {
        m_pass.BeginPass(m_frame);
    }

    ScopedPass(const ScopedPass&) = delete;
    ScopedPass& operator=(const ScopedPass&) = delete;

    ~ScopedPass() {
        try {
            m_pass.EndPass(m_frame);
        } catch (const std::exception& error) {
            ReportSecondaryFailure(error.what());
        } catch (...) {
            ReportSecondaryFailure("unknown exception");
        }
    }

   private:
    void ReportSecondaryFailure(const char* what) {
        // While unwinding, the primary exception is the one worth keeping, so say
        // which one this message is instead of hiding the pairing failure.
        if (std::uncaught_exceptions() > 0) {
            std::cerr << "[ScopedPass] EndPass failed while unwinding: " << what << '\n';
        } else {
            std::cerr << "[ScopedPass] EndPass failed: " << what << '\n';
        }
    }

   private:
    Pass& m_pass;
    Frame& m_frame;
};
}  // namespace My
