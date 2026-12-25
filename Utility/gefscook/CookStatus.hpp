#pragma once

#include <string>
#include <vector>

#include "CookManifest.hpp"

namespace My::Cook {

// Freshness of one manifest record against the current source tree and
// cooked artifacts (material-baking design sections 4 and 6). Paths resolve
// against repoRoot for sources and cookedRoot for outputs; both sides use the
// repository-relative forward-slash paths stored in the manifest.
struct RecordStatus {
    SourceRecord record;
    bool sourceStale = false;      // source missing or hash changed
    std::vector<std::string> missingOutputs;  // cooked file absent
    std::vector<std::string> corruptOutputs;  // cooked hash differs

    [[nodiscard]] bool IsCurrent() const {
        return !sourceStale && missingOutputs.empty() && corruptOutputs.empty();
    }
};

struct StatusResult {
    std::vector<RecordStatus> records;
    bool anyStale = false;
};

// Read the manifest and evaluate every record. Returns false with *error set
// only for unreadable or malformed manifests; per-record staleness is data,
// not an error.
bool EvaluateStatus(const std::string& manifestPath,
                    const std::string& repoRoot,
                    const std::string& cookedRoot, StatusResult& out,
                    std::string* error);

}  // namespace My::Cook
