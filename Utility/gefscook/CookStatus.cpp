#include "CookStatus.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>

#include "CookManifest.hpp"
#include "Sha256.hpp"

using namespace My::Cook;

namespace {
// Repository-relative forward-slash paths joined onto a local root, so a
// manifest written on one machine stays checkable on another.
std::filesystem::path Resolve(const std::string& root, const std::string& rel) {
    std::filesystem::path p(root);
    p /= std::filesystem::path(rel);
    return p;
}
}  // namespace

namespace My::Cook {
bool EvaluateStatus(const std::string& manifestPath,
                    const std::string& repoRoot,
                    const std::string& cookedRoot, StatusResult& out,
                    std::string* error) {
    std::ifstream file(manifestPath, std::ios::binary);
    if (!file) {
        if (error) *error = "cannot open manifest: " + manifestPath;
        return false;
    }
    std::stringstream contents;
    contents << file.rdbuf();
    std::vector<SourceRecord> records;
    if (!Parse(contents.str(), records, error)) return false;

    out = {};
    for (const auto& record : records) {
        RecordStatus status;
        status.record = record;
        std::string sourceHash;
        if (!Sha256File(Resolve(repoRoot, record.source).string(), sourceHash) ||
            sourceHash != record.sourceSha256) {
            status.sourceStale = true;
        }
        for (const auto& output : record.outputs) {
            std::string outputHash;
            const std::string path = Resolve(cookedRoot, output.path).string();
            if (!Sha256File(path, outputHash)) {
                status.missingOutputs.push_back(output.path);
            } else if (outputHash != output.sha256) {
                status.corruptOutputs.push_back(output.path);
            }
        }
        out.anyStale |= !status.IsCurrent();
        out.records.push_back(std::move(status));
    }
    return true;
}
}  // namespace My::Cook
