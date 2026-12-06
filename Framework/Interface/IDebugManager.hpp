#pragma once
#ifdef DEBUG
#include "IFrameModule.hpp"

namespace My {
_Interface_ IDebugManager : _inherits_ IFrameModule {
   public:
    IDebugManager() = default;
    virtual ~IDebugManager() = default;

    virtual void ToggleDebugInfo() = 0;
};
}  // namespace My

#endif