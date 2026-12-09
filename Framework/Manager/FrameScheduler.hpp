#pragma once

#include <span>

#include "IFrameModule.hpp"

namespace My {
// The caller supplies live, initialized modules in the desired frame order.
inline void TickFrame(std::span<IFrameModule* const> modules) {
    for (auto* module : modules) {
        module->Tick();
    }
}
}  // namespace My
