#pragma once

#include "IRuntimeModule.hpp"

namespace My {
// Lifecycle modules participate in initialization/finalization only. Frame
// modules additionally opt into the caller-composed per-frame update plan.
_Interface_ IFrameModule : _inherits_ IRuntimeModule {
   public:
    IFrameModule() = default;
    ~IFrameModule() override = default;

    virtual void Tick() = 0;
};
}  // namespace My
