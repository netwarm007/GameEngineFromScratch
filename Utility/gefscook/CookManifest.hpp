#pragma once

#include <string>
#include <vector>

namespace My::Cook {

// One cooked output produced from a source file (material-baking design
// section 4). Paths are repository-relative with forward slashes.
struct OutputRecord {
    std::string path;
    std::string sha256;

    friend bool operator==(const OutputRecord&, const OutputRecord&) = default;
};

// One manifest record per source file: enough to answer "is this artifact
// current for this source + baker version?" without re-running the bake.
struct SourceRecord {
    std::string source;
    std::string sourceSha256;
    std::string baker;
    std::string platform;
    std::vector<OutputRecord> outputs;
    std::string builtAt;  // ISO-8601 UTC, "2026-12-18T22:30:00Z"

    friend bool operator==(const SourceRecord&, const SourceRecord&) = default;
};

// Serialize records as the manifest.json document (a JSON array of record
// objects, keys in source/source_sha256/baker/platform/outputs/built_at
// order). Strings are JSON-escaped.
std::string Emit(const std::vector<SourceRecord>& records);

// Parse the document produced by Emit. Returns false and sets *error on any
// malformed input; no partial results are kept in *out.
bool Parse(const std::string& json, std::vector<SourceRecord>& out,
           std::string* error);

// Write content to `path` atomically: a temporary file in the same
// directory is written, flushed and renamed over the destination, so a
// crash never leaves a half-written file at the final path. The manifest is
// written after every artifact (design section 4), which is the caller's
// ordering, not this function's.
bool WriteAtomic(const std::string& path, const std::string& content,
                 std::string* error);

}  // namespace My::Cook
