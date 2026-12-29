#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "CookManifest.hpp"
#include "CookStatus.hpp"
#include "Sha256.hpp"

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

void Write(const filesystem::path& path, const string& text) {
    filesystem::create_directories(path.parent_path());
    ofstream file(path, ios::binary);
    file << text;
}

vector<SourceRecord> MakeRecords() {
    vector<SourceRecord> records;
    SourceRecord a;
    a.source = "src/a.mat";
    a.sourceSha256 = Sha256Hex("material-a");
    a.baker = "gefscook/0.1.0";
    a.platform = "windows";
    a.outputs.push_back({"windows/hash-a/a.pvr", Sha256Hex("cooked-a")});
    records.push_back(a);
    return records;
}

struct Tree {
    filesystem::path root;
    filesystem::path cooked;
    filesystem::path manifest;

    explicit Tree(const string& name) {
        root = filesystem::temp_directory_path() / ("gefscook-status-" + name);
        filesystem::remove_all(root);
        cooked = root / "cooked";
        manifest = cooked / "manifest.json";
    }
    ~Tree() {
        std::error_code ignored;
        filesystem::remove_all(root, ignored);
    }

    void Seed(const vector<SourceRecord>& records) {
        Write(root / "src/a.mat", "material-a");
        for (const auto& record : records) {
            for (const auto& output : record.outputs) {
                Write(cooked / filesystem::path(output.path), "cooked-a");
            }
        }
        string error;
        Write(manifest, Emit(records));
    }
};
}  // namespace

int main() {
    // Known-answer vectors pin the hash used by the manifest.
    Expect(Sha256Hex("") ==
               "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b785"
               "2b855",
           "empty string hash");
    Expect(Sha256Hex("abc") ==
               "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20"
               "015ad",
           "abc hash");

    {
        Tree tree("current");
        tree.Seed(MakeRecords());
        StatusResult result;
        string error;
        Expect(EvaluateStatus(tree.manifest.string(), tree.root.string(),
                              tree.cooked.string(), result, &error),
               "current tree evaluates");
        Expect(result.records.size() == 1 && result.records[0].IsCurrent() &&
                   !result.anyStale,
               "matching source and artifact is current");
    }

    {
        Tree tree("source");
        tree.Seed(MakeRecords());
        Write(tree.root / "src/a.mat", "material-a-edited");
        StatusResult result;
        string error;
        Expect(EvaluateStatus(tree.manifest.string(), tree.root.string(),
                              tree.cooked.string(), result, &error) &&
                   result.anyStale && result.records[0].sourceStale &&
                   result.records[0].missingOutputs.empty(),
               "edited source marks the record stale");
    }

    {
        Tree tree("missing");
        tree.Seed(MakeRecords());
        filesystem::remove(tree.cooked / "windows/hash-a/a.pvr");
        StatusResult result;
        string error;
        Expect(EvaluateStatus(tree.manifest.string(), tree.root.string(),
                              tree.cooked.string(), result, &error) &&
                   result.anyStale && !result.records[0].sourceStale &&
                   result.records[0].missingOutputs.size() == 1,
               "removed artifact reports a missing output");
    }

    {
        Tree tree("corrupt");
        tree.Seed(MakeRecords());
        Write(tree.cooked / "windows/hash-a/a.pvr", "cooked-a-tampered");
        StatusResult result;
        string error;
        Expect(EvaluateStatus(tree.manifest.string(), tree.root.string(),
                              tree.cooked.string(), result, &error) &&
                   result.anyStale &&
                   result.records[0].corruptOutputs.size() == 1 &&
                   result.records[0].missingOutputs.empty(),
               "tampered artifact reports a corrupt output");
    }

    {
        Tree tree("absent");
        StatusResult result;
        string error;
        Expect(!EvaluateStatus((tree.cooked / "manifest.json").string(),
                               tree.root.string(), tree.cooked.string(), result,
                               &error) &&
                   !error.empty(),
               "unreadable manifest is an explicit error");
    }

    if (g_failures) return 1;
    cout << "gefscook status tests passed" << endl;
    return 0;
}
