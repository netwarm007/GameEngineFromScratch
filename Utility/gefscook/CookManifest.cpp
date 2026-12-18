#include "CookManifest.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <system_error>

namespace My::Cook {
namespace {

std::string Escape(const std::string& text) {
    std::string out;
    out.reserve(text.size() + 2);
    for (const char c : text) {
        switch (c) {
            case '\\':
                out += "\\\\";
                break;
            case '"':
                out += "\\\"";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                out += c;
        }
    }
    return out;
}

void AppendField(std::string& out, const char* key, const std::string& value,
                 bool last) {
    out += '"';
    out += key;
    out += "\":\"";
    out += Escape(value);
    out += last ? "\"" : "\",";
}

// Extract the string value of `key` from one record object. Scans for the
// quoted key followed by a colon, then unescapes the following string.
bool FindStringField(const std::string& object, const std::string& key,
                     std::string& value) {
    const std::string needle = '"' + key + "\":";
    size_t pos = object.find(needle);
    if (pos == std::string::npos) return false;
    pos += needle.size();
    while (pos < object.size() &&
           (object[pos] == ' ' || object[pos] == '\n' ||
            object[pos] == '\r' || object[pos] == '\t')) {
        ++pos;
    }
    if (pos >= object.size() || object[pos] != '"') return false;
    ++pos;
    value.clear();
    while (pos < object.size()) {
        const char c = object[pos++];
        if (c == '"') return true;
        if (c == '\\' && pos < object.size()) {
            const char escaped = object[pos++];
            switch (escaped) {
                case 'n':
                    value += '\n';
                    break;
                case 'r':
                    value += '\r';
                    break;
                case 't':
                    value += '\t';
                    break;
                case '"':
                    value += '"';
                    break;
                case '\\':
                    value += '\\';
                    break;
                case '/':
                    value += '/';
                    break;
                default:
                    value += escaped;
            }
            continue;
        }
        value += c;
    }
    return false;
}

// Split the document's top-level array into object substrings, respecting
// nested arrays/objects and string escapes.
bool SplitObjects(const std::string& json, std::vector<std::string>& objects,
                  std::string* error) {
    size_t pos = json.find('[');
    if (pos == std::string::npos) {
        if (error) *error = "manifest is not a JSON array";
        return false;
    }
    ++pos;
    while (pos < json.size()) {
        while (pos < json.size() &&
               (json[pos] == ' ' || json[pos] == '\n' || json[pos] == '\r' ||
                json[pos] == '\t' || json[pos] == ',')) {
            ++pos;
        }
        if (pos >= json.size()) break;
        if (json[pos] == ']') return true;
        if (json[pos] != '{') {
            if (error) *error = "expected record object in manifest array";
            return false;
        }
        const size_t begin = pos;
        int depth = 0;
        bool inString = false;
        bool escaped = false;
        for (; pos < json.size(); ++pos) {
            const char c = json[pos];
            if (inString) {
                if (escaped) {
                    escaped = false;
                } else if (c == '\\') {
                    escaped = true;
                } else if (c == '"') {
                    inString = false;
                }
                continue;
            }
            if (c == '"') {
                inString = true;
            } else if (c == '{') {
                ++depth;
            } else if (c == '}') {
                --depth;
                if (depth == 0) {
                    ++pos;
                    break;
                }
            }
        }
        if (depth != 0) {
            if (error) *error = "unbalanced braces in manifest record";
            return false;
        }
        objects.push_back(json.substr(begin, pos - begin));
    }
    if (error) *error = "manifest array not terminated";
    return false;
}

}  // namespace

std::string Emit(const std::vector<SourceRecord>& records) {
    std::string out = "[\n";
    for (size_t i = 0; i < records.size(); ++i) {
        const auto& record = records[i];
        out += " {";
        AppendField(out, "source", record.source, false);
        AppendField(out, "source_sha256", record.sourceSha256, false);
        AppendField(out, "baker", record.baker, false);
        AppendField(out, "platform", record.platform, false);
        out += "\"outputs\":[";
        for (size_t j = 0; j < record.outputs.size(); ++j) {
            out += "{";
            AppendField(out, "path", record.outputs[j].path, false);
            AppendField(out, "sha256", record.outputs[j].sha256, true);
            out += j + 1 == record.outputs.size() ? "}" : "},";
        }
        out += "],";
        AppendField(out, "built_at", record.builtAt, true);
        out += i + 1 == records.size() ? "}\n" : "},\n";
    }
    out += "]\n";
    return out;
}

bool Parse(const std::string& json, std::vector<SourceRecord>& out,
           std::string* error) {
    std::vector<std::string> objects;
    if (!SplitObjects(json, objects, error)) return false;
    std::vector<SourceRecord> parsed;
    parsed.reserve(objects.size());
    for (const auto& object : objects) {
        SourceRecord record;
        if (!FindStringField(object, "source", record.source) ||
            !FindStringField(object, "source_sha256", record.sourceSha256) ||
            !FindStringField(object, "baker", record.baker) ||
            !FindStringField(object, "platform", record.platform) ||
            !FindStringField(object, "built_at", record.builtAt)) {
            if (error) *error = "record is missing a required string field";
            return false;
        }
        // outputs: [{..},{..}] between "outputs":[ and its closing bracket
        const std::string marker = "\"outputs\":[";
        size_t pos = object.find(marker);
        if (pos == std::string::npos) {
            if (error) *error = "record is missing outputs";
            return false;
        }
        pos += marker.size();
        std::vector<std::string> outputs;
        int depth = 1;  // inside the outputs array
        bool inString = false;
        bool escaped = false;
        const size_t begin = pos;
        for (; pos < object.size() && depth > 0; ++pos) {
            const char c = object[pos];
            if (inString) {
                if (escaped) {
                    escaped = false;
                } else if (c == '\\') {
                    escaped = true;
                } else if (c == '"') {
                    inString = false;
                }
                continue;
            }
            if (c == '"') {
                inString = true;
            } else if (c == '[' || c == '{') {
                ++depth;
            } else if (c == ']' || c == '}') {
                --depth;
            }
        }
        if (depth != 0) {
            if (error) *error = "unbalanced outputs array";
            return false;
        }
        const std::string outputsJson =
            "[" + object.substr(begin, pos - begin - 1) + "]";
        std::vector<std::string> outputObjects;
        if (!SplitObjects(outputsJson, outputObjects, error)) return false;
        for (const auto& outputObject : outputObjects) {
            OutputRecord output;
            if (!FindStringField(outputObject, "path", output.path) ||
                !FindStringField(outputObject, "sha256", output.sha256)) {
                if (error) *error = "output record is missing a field";
                return false;
            }
            record.outputs.push_back(output);
        }
        parsed.push_back(std::move(record));
    }
    out = std::move(parsed);
    return true;
}

bool WriteAtomic(const std::string& path, const std::string& content,
                 std::string* error) {
    namespace fs = std::filesystem;
    const fs::path destination(path);
    std::error_code code;
    const fs::path directory =
        destination.has_parent_path() ? destination.parent_path() : fs::path(".");
    const fs::path temporary =
        directory / (destination.filename().string() + ".tmp");
    {
        std::ofstream stream(temporary, std::ios::binary | std::ios::trunc);
        if (!stream) {
            if (error) *error = "cannot open temporary file: " + temporary.string();
            return false;
        }
        stream.write(content.data(),
                     static_cast<std::streamsize>(content.size()));
        stream.flush();
        if (!stream) {
            if (error) *error = "cannot write temporary file: " + temporary.string();
            stream.close();
            fs::remove(temporary, code);
            return false;
        }
    }
    fs::rename(temporary, destination, code);
    if (code) {
        if (error) {
            *error = "cannot rename " + temporary.string() + " over " +
                     destination.string() + ": " + code.message();
        }
        std::error_code ignored;
        fs::remove(temporary, ignored);
        return false;
    }
    return true;
}

}  // namespace My::Cook
