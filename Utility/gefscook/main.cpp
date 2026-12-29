// gefscook (K-32 stage B): cooked-artifact manifest tool.
//
//   gefscook status [--repo-root DIR] [--cooked DIR] [--json]
//
// Prints one line per manifest record with staleness against the current
// sources and cooked artifacts. Exit 0 when everything is current, 1 when any
// record is stale, 2 on usage or manifest errors. Baking and hot-reload
// triggers reuse this evaluation (material-baking design sections 4-6).

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "CookManifest.hpp"
#include "CookStatus.hpp"

using namespace std;

namespace {
void PrintUsage() {
    cerr << "usage: gefscook status [--repo-root DIR] [--cooked DIR] [--json]\n";
}

string ReadManifest(const string& path, bool& ok) {
    ifstream file(filesystem::u8path(path), ios::binary);
    ok = bool(file);
    stringstream contents;
    contents << file.rdbuf();
    return contents.str();
}

string EscapeJson(const string& text) {
    string out;
    for (char c : text) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            default: out.push_back(c);
        }
    }
    return out;
}
}  // namespace

int main(int argc, char** argv) {
    string repoRoot = ".";
    string cooked;  // default: <repo-root>/Asset/.cooked
    bool json = false;
    if (argc < 2 || string(argv[1]) != "status") {
        PrintUsage();
        return 2;
    }
    for (int i = 2; i < argc; ++i) {
        const string arg = argv[i];
        if (arg == "--json") {
            json = true;
        } else if ((arg == "--repo-root" || arg == "--cooked") && i + 1 < argc) {
            if (arg == "--repo-root") repoRoot = argv[++i];
            else cooked = argv[++i];
        } else {
            PrintUsage();
            return 2;
        }
    }
    if (cooked.empty()) cooked = repoRoot + "/Asset/.cooked";
    const string manifestPath = cooked + "/manifest.json";

    bool fileOk = false;
    const string text = ReadManifest(manifestPath, fileOk);
    if (!fileOk) {
        cerr << "[gefscook] cannot read manifest: " << manifestPath << '\n';
        return 2;
    }
    vector<My::Cook::SourceRecord> parsed;
    string error;
    if (!My::Cook::Parse(text, parsed, &error)) {
        cerr << "[gefscook] " << error << '\n';
        return 2;
    }

    My::Cook::StatusResult result;
    if (!My::Cook::EvaluateStatus(manifestPath, repoRoot, cooked, result, &error)) {
        cerr << "[gefscook] " << error << '\n';
        return 2;
    }

    if (json) {
        cout << "{\"records\":[";
        for (size_t i = 0; i < result.records.size(); ++i) {
            const auto& s = result.records[i];
            if (i) cout << ',';
            cout << "{\"source\":\"" << EscapeJson(s.record.source)
                 << "\",\"current\":" << (s.IsCurrent() ? "true" : "false")
                 << ",\"source_stale\":" << (s.sourceStale ? "true" : "false")
                 << ",\"missing\":[";
            for (size_t j = 0; j < s.missingOutputs.size(); ++j) {
                if (j) cout << ',';
                cout << '"' << EscapeJson(s.missingOutputs[j]) << '"';
            }
            cout << "],\"corrupt\":[";
            for (size_t j = 0; j < s.corruptOutputs.size(); ++j) {
                if (j) cout << ',';
                cout << '"' << EscapeJson(s.corruptOutputs[j]) << '"';
            }
            cout << "]}";
        }
        cout << "],\"any_stale\":" << (result.anyStale ? "true" : "false") << "}\n";
    } else {
        for (const auto& s : result.records) {
            if (s.IsCurrent()) {
                cout << "CURRENT " << s.record.source << '\n';
                continue;
            }
            cout << "STALE " << s.record.source;
            if (s.sourceStale) cout << " [source]";
            for (const auto& m : s.missingOutputs) cout << " [missing:" << m << "]";
            for (const auto& c : s.corruptOutputs) cout << " [corrupt:" << c << "]";
            cout << '\n';
        }
        cout << "summary: " << result.records.size() << " records, "
             << (result.anyStale ? "has stale" : "all current") << '\n';
    }
    return result.anyStale ? 1 : 0;
}
