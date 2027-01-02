#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "GLB.hpp"
#include "IAssetReader.hpp"
#include "ISceneParser.hpp"
#include "ISceneResourceLoader.hpp"
#include "SceneManager.hpp"
#include "Scene.hpp"

// K-38 stage K38.1: GLB container + core conversion tests (headless, fast).
// GLB byte sequences are built in-test per glb-direct-load-design.md §6.1;
// no binary fixtures are committed.
using namespace My;
using namespace std;

namespace {
int failures = 0;

void Expect(bool condition, const char* what) {
    if (!condition) {
        cerr << "FAILED: " << what << '\n';
        ++failures;
    }
}

void PutU32(vector<uint8_t>& out, uint32_t v) {
    out.insert(out.end(), reinterpret_cast<uint8_t*>(&v),
               reinterpret_cast<uint8_t*>(&v) + 4);
}

// Assemble a spec-shaped GLB: 12-byte header, space-padded JSON chunk first,
// zero-padded BIN chunk last.
vector<uint8_t> MakeGlb(const string& json_in, const vector<uint8_t>& bin,
                        bool bad_magic = false, uint32_t declared_len = 0,
                        bool drop_tail = false) {
    string json = json_in;
    while (json.size() % 4) json += ' ';
    vector<uint8_t> body = bin;
    while (body.size() % 4) body.push_back(0);

    vector<uint8_t> out;
    PutU32(out, bad_magic ? 0xdeadbeefu : 0x46546C67u);
    PutU32(out, 2);
    PutU32(out, declared_len
                    ? declared_len
                    : static_cast<uint32_t>(12 + 8 + json.size() +
                                            (body.empty() ? 0 : 8 + body.size())));
    PutU32(out, static_cast<uint32_t>(json.size()));
    PutU32(out, 0x4E4F534A);
    out.insert(out.end(), json.begin(), json.end());
    if (!body.empty()) {
        PutU32(out, static_cast<uint32_t>(body.size()));
        PutU32(out, 0x004E4942);
        out.insert(out.end(), body.begin(), body.end());
    }
    if (drop_tail) out.resize(out.size() - 8);
    return out;
}

Buffer AsBuffer(const vector<uint8_t>& bytes) {
    auto* copy = new uint8_t[bytes.size()];
    memcpy(copy, bytes.data(), bytes.size());
    Buffer buffer;
    buffer.SetData(copy, bytes.size());
    return buffer;
}

// One triangle: POSITION vec3 (36B @0), TEXCOORD_0 vec2 (24B @36),
// indices u16 (6B @60), buffer length 68 (padded).
const char* kMinimalJson = R"({
 "asset":{"version":"2.0"},
 "scene":0,"scenes":[{"nodes":[0]}],
 "nodes":[{"mesh":0,"name":"tri","translation":[1.0,2.0,3.0]}],
 "meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},
   "indices":2,"material":0}]}],
 "materials":[{"name":"red","pbrMetallicRoughness":{
   "baseColorFactor":[1,0,0,1],"metallicFactor":0,"roughnessFactor":0.5}}],
 "buffers":[{"byteLength":68}],
 "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},
   {"buffer":0,"byteOffset":36,"byteLength":24},
   {"buffer":0,"byteOffset":60,"byteLength":6}],
 "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3",
    "min":[0,0,0],"max":[1,1,0]},
   {"bufferView":1,"componentType":5126,"count":3,"type":"VEC2"},
   {"bufferView":2,"componentType":5123,"count":3,"type":"SCALAR"}]
})";

vector<uint8_t> kMinimalBin = [] {
    vector<uint8_t> b;
    const float positions[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    const float uvs[6] = {0, 0, 1, 0, 0, 1};
    const uint16_t indices[3] = {0, 1, 2};
    auto push = [&b](const void* p, size_t n) {
        const auto* q = static_cast<const uint8_t*>(p);
        b.insert(b.end(), q, q + n);
    };
    push(positions, sizeof positions);
    push(uvs, sizeof uvs);
    push(indices, sizeof indices);
    while (b.size() % 4) b.push_back(0);
    return b;
}();

unique_ptr<Scene> Parse(const vector<uint8_t>& bytes) {
    GlbParser parser;
    return parser.ParseBinary(AsBuffer(bytes));
}

class RecordingParser final : public ISceneParser {
   public:
    unique_ptr<Scene> Parse(const string&) override {
        ++text_calls;
        return make_unique<Scene>("from-text");
    }
    unique_ptr<Scene> ParseBinary(const Buffer&) override {
        ++binary_calls;
        return make_unique<Scene>("from-binary");
    }
    int text_calls = 0;
    int binary_calls = 0;
};

class FakeAssets final : public IAssetReader {
   public:
    Buffer SyncOpenAndReadBinary(const char*) override {
        return AsBuffer(kMinimalBin);  // size non-zero is all dispatch needs
    }
    string SyncOpenAndReadTextFileToString(const char*) override {
        return "text";
    }
};

class FakeResources final : public ISceneResourceLoader {
   public:
    bool Load(Scene&) override { return true; }
};
}  // namespace

int main() {
    GlbParser parser;

    // 1. Container validation
    {
        auto bytes = MakeGlb(kMinimalJson, kMinimalBin, true);
        Expect(!Parse(bytes), "bad magic must fail");
    }
    {
        auto bytes = MakeGlb(kMinimalJson, kMinimalBin, false, 0, true);
        Expect(!Parse(bytes), "truncated container must fail");
    }
    {
        vector<uint8_t> out;
        PutU32(out, 0x46546C67);
        PutU32(out, 2);
        PutU32(out, 20);
        PutU32(out, 4);
        PutU32(out, 0x004E4942);  // BIN before JSON is invalid
        out.insert(out.end(), {0, 0, 0, 0});
        Expect(!Parse(out), "first chunk must be JSON");
    }
    {
        auto bytes = MakeGlb(R"({"asset":{"version":"2.0"}})", {});
        auto scene = Parse(bytes);
        Expect(!scene, "scene-less glTF must fail explicitly");
    }

    // 2. Minimal valid file converts to engine structures
    {
        auto scene = Parse(MakeGlb(kMinimalJson, kMinimalBin));
        Expect(scene != nullptr, "minimal GLB must load");
        if (scene) {
            Expect(scene->Materials.size() == 1 &&
                       scene->Materials.contains("red"),
                   "material converts by name");
            auto material = scene->Materials.at("red");
            Expect(material->GetBaseColor().Value[0] == 1.0f &&
                       material->GetBaseColor().Value[1] == 0.0f,
                   "baseColorFactor maps to diffuse");
            Expect(material->GetRoughness().Value == 0.5f &&
                       material->GetMetallic().Value == 0.0f,
                   "pbr factors map to params");
            Expect(scene->Geometries.size() == 1 &&
                       scene->Geometries.contains("mesh_0"),
                   "unnamed mesh gets a stable geometry key");
            auto geometry = scene->Geometries.at("mesh_0");
            auto mesh = geometry->GetMesh().lock();
            Expect(mesh != nullptr, "geometry carries its mesh");
            if (mesh) {
                Expect(mesh->GetVertexCount() == 3, "three vertices");
                Expect(mesh->GetVertexPropertiesCount() == 2,
                       "position + texcoord attribute names");
                bool position_seen = false, texcoord_seen = false;
                for (size_t i = 0;
                     i < mesh->GetVertexPropertiesCount(); ++i) {
                    const auto& array = mesh->GetVertexPropertyArray(i);
                    if (array.GetAttributeName() == "position") {
                        position_seen = true;
                        const auto* floats =
                            static_cast<const float*>(array.GetData());
                        Expect(floats[3] == 1.0f && floats[7] == 1.0f,
                               "POSITION floats widen in order");
                    } else if (array.GetAttributeName() == "texcoord") {
                        texcoord_seen = true;
                    }
                }
                Expect(position_seen && texcoord_seen,
                       "glTF semantics rename to engine attribute names");
                Expect(mesh->GetIndexGroupCount() == 1 &&
                           mesh->GetIndexCount(0) == 3,
                       "u16 indices load as one I16 group");
                Expect(mesh->GetPrimitiveType() ==
                           PrimitiveType::kPrimitiveTypeTriList,
                       "TRIANGLES maps to TriList");
            }
            auto root = scene->SceneGraph;
            Expect(root && root->GetChildNodes().size() == 1,
                   "default scene root hosts one node");
            // translation [1,2,3] must produce one node transform
            if (root && !root->GetChildNodes().empty()) {
                auto child = root->GetChildNodes()[0];
                Expect(child->GetName() == "tri", "node name preserved");
            }
        }
    }

    // 3. Unsupported constructs fail explicitly (never half-loaded)
    {
        // same layout as kMinimalBin, one extra vec4 COLOR_0 view at [68,116)
        string json = R"({
 "asset":{"version":"2.0"},
 "scene":0,"scenes":[{"nodes":[0]}],
 "nodes":[{"mesh":0}],
 "meshes":[{"primitives":[{"attributes":{"POSITION":0,"COLOR_0":1}}]}],
 "buffers":[{"byteLength":116}],
 "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},
   {"buffer":0,"byteOffset":68,"byteLength":48}],
 "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3",
   "min":[0,0,0],"max":[1,1,0]},
   {"bufferView":1,"componentType":5126,"count":3,"type":"VEC4"}]
})";
        auto bin = kMinimalBin;
        bin.resize(68);
        for (int i = 0; i < 3; ++i) {
            const float rgba[4] = {1, 1, 1, 1};
            bin.insert(bin.end(), reinterpret_cast<const uint8_t*>(rgba),
                       reinterpret_cast<const uint8_t*>(rgba) + 16);
        }
        auto scene = Parse(MakeGlb(json, bin));
        Expect(!scene, "COLOR_0 must be refused for now (K38.2 scope)");
    }
    {
        string json = R"({
 "asset":{"version":"2.0"},
 "scene":0,"scenes":[{"nodes":[0]}],
 "nodes":[{"mesh":0}],
 "meshes":[{"primitives":[{"attributes":{"POSITION":0},"mode":0}]}],
 "buffers":[{"byteLength":36}],
 "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],
 "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3",
   "min":[0,0,0],"max":[1,1,0]}]
})";
        auto bin = kMinimalBin;
        bin.resize(36);
        auto scene = Parse(MakeGlb(json, bin));
        Expect(!scene, "POINTS primitive mode must fail explicitly");
    }
    {
        string json = kMinimalJson;
        // index value 9 > 3 vertices: rewrite the u16 stream
        auto bin = kMinimalBin;
        bin[60] = 9;  // first index, little-endian u16
        auto scene = Parse(MakeGlb(json, bin));
        Expect(!scene, "out-of-range index must fail explicitly");
    }
    {
        // kMinimalJson + a skins array (joints reference node 0)
        string skins_only = kMinimalJson;
        const size_t anchor = skins_only.find("\"buffers\"");
        skins_only.insert(anchor != string::npos ? anchor : 0,
                          "\"skins\":[{\"joints\":[0]}],");
        auto scene = Parse(MakeGlb(skins_only, kMinimalBin));
        Expect(!scene, "skinned assets defer to K38.2");
    }

    // 4. Interface default: parsers without binary support refuse
    {
        class TextOnly final : public ISceneParser {
           public:
            unique_ptr<Scene> Parse(const string&) override { return nullptr; }
        } text_only;
        Expect(!text_only.ParseBinary(AsBuffer(kMinimalBin)),
               "default ParseBinary refuses with nullptr");
        Expect(text_only.ParseBinary(AsBuffer(kMinimalBin)) == nullptr,
               "default ParseBinary stays refused");
    }

    // 5. SceneManager dispatches on the extension
    {
        FakeAssets assets;
        RecordingParser recording;
        FakeResources resources;
        SceneManager manager(assets, recording, resources);
        Expect(manager.LoadScene("hero.glb") == 0, ".glb load succeeds");
        Expect(recording.binary_calls == 1 && recording.text_calls == 0,
               ".glb routes to ParseBinary");
        Expect(manager.LoadScene("hero.ogex") == 0, ".ogex load succeeds");
        Expect(recording.text_calls == 1 && recording.binary_calls == 1,
               ".ogex keeps the text path");
        Expect(manager.LoadScene("UPPER.GLB") == 0,
               "extension match is case-insensitive");
        Expect(recording.binary_calls == 2, "uppercase .GLB routes to binary");
    }

    if (failures) return 1;
    cout << "GLB parser tests passed\n";
    return 0;
}
