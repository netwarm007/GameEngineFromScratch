#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "CookManifest.hpp"

using namespace My;
using namespace My::Cook;
using namespace std;

namespace {
int g_failures = 0;

void Expect(bool condition, const char* what) {
    if (!condition) {
        cerr << "FAILED: " << what << endl;
        g_failures++;
    }
}

string ReadFile(const filesystem::path& path) {
    ifstream stream(path, ios::binary);
    ostringstream contents;
    contents << stream.rdbuf();
    return contents.str();
}
}  // namespace

int main() {
    // Round-trip: fields and JSON escaping survive emit + parse, including
    // backslashes and quotes in paths.
    vector<SourceRecord> records;
    SourceRecord first;
    first.source = "Asset/Materials/splash.mymaterial";
    first.sourceSha256 = "a1b2c3";
    first.baker = "gefscook/0.1.0";
    first.platform = "windows";
    first.outputs = {{"Asset/.cooked/windows/a1b2c3/out.pvr", "d4e5f6"},
                     {"weird\\path\"with\\quotes.txt", "00"}};
    first.builtAt = "2026-12-18T22:30:00Z";
    records.push_back(first);
    SourceRecord second;
    second.source = "Asset/Shaders/simple.hlsl";
    second.sourceSha256 = "99";
    second.baker = "gefscook/0.1.0";
    second.platform = "linux";
    second.builtAt = "2026-12-18T22:31:00Z";
    records.push_back(second);

    const string document = Emit(records);
    Expect(!document.empty(), "emit produces a document");
    Expect(document.find("\"source_sha256\":\"a1b2c3\"") != string::npos,
           "emit contains source_sha256");
    Expect(document.find("weird\\\\path\\\"with\\\\quotes.txt") != string::npos,
           "emit escapes backslash and quote");

    vector<SourceRecord> parsed;
    string error;
    Expect(Parse(document, parsed, &error), "parse accepts emitted document");
    Expect(parsed == records, "round-trip preserves all fields");

    // Malformed documents fail with an error and no partial results.
    parsed.clear();
    Expect(!Parse("[{\"source\":\"x\"}]", parsed, &error),
           "missing fields rejected");
    Expect(!error.empty(), "parse sets an error message");
    Expect(!Parse("not json", parsed, &error), "non-array rejected");
    Expect(!Parse("[{\"source\":\"x\"", parsed, &error),
           "truncated document rejected");
    Expect(parsed.empty(), "failed parse keeps no partial results");

    // Atomic write: create, overwrite, and leave no temporary file behind.
    const filesystem::path target =
        filesystem::temp_directory_path() / "gefscook-manifest-test.json";
    filesystem::remove(target);
    Expect(WriteAtomic(target.string(), "first", &error),
           "atomic write creates the file");
    Expect(ReadFile(target) == "first", "created content matches");
    Expect(WriteAtomic(target.string(), "second", &error),
           "atomic write overwrites the file");
    Expect(ReadFile(target) == "second", "overwritten content matches");
    Expect(!filesystem::exists(target.string() + ".tmp"),
           "no temporary file remains");
    error.clear();
    Expect(!WriteAtomic(
                (filesystem::temp_directory_path() / "no-such-dir" /
                 "x.json")
                    .string(),
                "x", &error),
           "write into a missing directory fails");
    Expect(!error.empty(), "failed write sets an error message");
    filesystem::remove(target);

    if (g_failures) {
        cerr << g_failures << " failure(s)" << endl;
        return 1;
    }
    cout << "CookManifest tests passed" << endl;
    return 0;
}
