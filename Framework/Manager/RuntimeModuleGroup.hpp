#pragma once

#include <algorithm>
#include <functional>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

#include "IFrameModule.hpp"

namespace My {
// Modules are borrowed and must outlive the group. Register before Initialize.
class RuntimeModuleGroup {
   public:
    void Register(IRuntimeModule& module) {
        if (m_Initialized) {
            throw std::logic_error("Cannot register a running module group");
        }
        if (std::find(m_Modules.begin(), m_Modules.end(), &module) !=
            m_Modules.end()) {
            throw std::invalid_argument("Module is already registered");
        }
        m_Modules.push_back(&module);
        if (auto* frameModule = dynamic_cast<IFrameModule*>(&module)) {
            m_FrameModules.push_back(frameModule);
        }
    }

    // The caller may synchronize borrowed resources before failure rollback.
    int Initialize(const std::function<void()>& beforeRollback = {}) {
        if (m_Initialized) {
            std::cerr << "Module group is already initialized\n";
            return -1;
        }
        for (auto* module : m_Modules) {
            const int result = module->Initialize();
            if (result != 0) {
                std::cerr << "Module initialize failed at index "
                          << m_InitializedCount << " (error " << result << ")\n";
                if (beforeRollback) beforeRollback();
                Unwind();
                return result;
            }
            ++m_InitializedCount;
            if (dynamic_cast<IFrameModule*>(module)) ++m_FrameInitializedCount;
        }
        m_Initialized = true;
        return 0;
    }

    void Finalize() {
        Unwind();
        m_Modules.clear();
        m_FrameModules.clear();
        m_Initialized = false;
    }

    // Borrowed views; do not retain them across registration or lifecycle changes.
    std::span<IRuntimeModule* const> GetInitializedModules() const {
        return {m_Modules.data(), m_InitializedCount};
    }

    std::span<IFrameModule* const> GetFrameModules() const {
        return {m_FrameModules.data(), m_FrameInitializedCount};
    }

   private:
    void Unwind() {
        while (m_InitializedCount != 0) {
            auto* module = m_Modules[--m_InitializedCount];
            module->Finalize();
            if (dynamic_cast<IFrameModule*>(module)) --m_FrameInitializedCount;
        }
    }

    std::vector<IRuntimeModule*> m_Modules;
    std::vector<IFrameModule*> m_FrameModules;
    size_t m_InitializedCount = 0;
    size_t m_FrameInitializedCount = 0;
    bool m_Initialized = false;
};
}  // namespace My
