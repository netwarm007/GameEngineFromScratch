#include "GLB.hpp"

#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "cgltf.h"

using namespace My;
using namespace std;

namespace {

constexpr size_t kGlbHeaderSize = 12;
constexpr size_t kGlbChunkHeaderSize = 8;
constexpr uint32_t kGlbMagic = 0x46546C67;  // "glTF"
constexpr uint32_t kGlbChunkJson = 0x4E4F534A;
constexpr uint32_t kGlbChunkBin = 0x004E4942;

uint32_t ReadU32(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

bool IsLittleEndian() {
    const uint16_t one = 1;
    return *reinterpret_cast<const uint8_t*>(&one) == 1;
}

void Fail(const string& message) {
    cerr << "[GlbParser] " << message << endl;
}

string NodeKey(const cgltf_node* node, size_t index) {
    return node->name && *node->name ? node->name : "node_" + to_string(index);
}

// glTF matrices are column-major (v' = M * v); the engine stores the
// transpose implicitly by reading a Matrix's flat data row-major (v' = v * M).
// A direct 16-float copy therefore maps to the engine convention unchanged.
Matrix4X4f ToEngineMatrix(const float* column_major) {
    Matrix4X4f matrix;
    memcpy(static_cast<float*>(matrix), column_major, sizeof(float) * 16);
    return matrix;
}

Matrix4X4f TrsMatrix(const cgltf_node* node) {
    Matrix4X4f result;
    BuildIdentityMatrix(result);
    if (node->has_translation) {
        Matrix4X4f t;
        BuildIdentityMatrix(t);
        MatrixTranslation(t, node->translation[0], node->translation[1],
                          node->translation[2]);
        result = result * t;
    }
    if (node->has_rotation) {
        Quaternion<float> q;
        q[0] = node->rotation[0];
        q[1] = node->rotation[1];
        q[2] = node->rotation[2];
        q[3] = node->rotation[3];
        Matrix4X4f r;
        BuildIdentityMatrix(r);
        MatrixRotationQuaternion(r, q);
        result = result * r;
    }
    if (node->has_scale) {
        Matrix4X4f s;
        BuildIdentityMatrix(s);
        MatrixScale(s, node->scale[0], node->scale[1], node->scale[2]);
        result = result * s;
    }
    return result;
}

// Reads an accessor as tightly packed floats through the cgltf accessor
// reader (stride + normalization are its documented responsibility; sparse
// accessors are explicitly deferred per design §4.2). Returns nullptr on any
// rejection.
float* ReadFloatAccessor(const cgltf_data* data, const cgltf_accessor* acc,
                         size_t expected_components, size_t& out_count,
                         const string& what) {
    (void)data;
    if (!acc) {
        Fail(what + ": accessor is missing");
        return nullptr;
    }
    if (acc->is_sparse) {
        Fail(what + ": sparse accessors are deferred (design §4.2)");
        return nullptr;
    }
    if (cgltf_num_components(acc->type) != expected_components) {
        Fail(what + ": expected " + to_string(expected_components) +
             " components, got " + to_string(cgltf_num_components(acc->type)));
        return nullptr;
    }
    const size_t count = acc->count;
    if (!count) {
        Fail(what + ": accessor is empty");
        return nullptr;
    }
    auto* values = new float[count * expected_components];
    for (size_t i = 0; i < count; ++i) {
        // v1.13 returns a success flag, not a component count
        if (!cgltf_accessor_read_float(acc, i,
                                       values + i * expected_components,
                                       expected_components)) {
            delete[] values;
            Fail(what + ": accessor element read failed");
            return nullptr;
        }
    }
    out_count = count;
    return values;
}

}  // namespace

unique_ptr<Scene> GlbParser::Parse(const string& buf) {
    (void)buf;
    Fail("text input is not a GLB container; .glb must load as binary");
    return nullptr;
}

unique_ptr<Scene> GlbParser::ParseBinary(const Buffer& buffer) {
    const uint8_t* bytes = buffer.GetData();
    const size_t size = buffer.GetDataSize();

    if (!IsLittleEndian()) {
        Fail("GLB container parsing requires a little-endian host");
        return nullptr;
    }
    if (size < kGlbHeaderSize || ReadU32(bytes) != kGlbMagic) {
        Fail("not a GLB container (bad magic)");
        return nullptr;
    }
    if (ReadU32(bytes + 4) != 2) {
        Fail("unsupported glTF binary version " +
             to_string(ReadU32(bytes + 4)) + " (only v2)");
        return nullptr;
    }
    if (ReadU32(bytes + 8) != size) {
        Fail("GLB total length " + to_string(ReadU32(bytes + 8)) +
             " disagrees with the supplied byte count " + to_string(size));
        return nullptr;
    }

    // Container walk per spec: the JSON chunk must be first; at most one BIN
    // chunk may follow; every chunk length must be 4-byte aligned and fully
    // inside the buffer. Doing this here gives byte-attributable failures
    // instead of a generic cgltf parse error deep in the JSON.
    size_t offset = kGlbHeaderSize;
    bool has_json = false;
    while (offset + kGlbChunkHeaderSize <= size) {
        const uint32_t chunk_length = ReadU32(bytes + offset);
        const uint32_t chunk_type = ReadU32(bytes + offset + 4);
        const size_t body = offset + kGlbChunkHeaderSize;
        if (chunk_length % 4 || body + chunk_length > size) {
            Fail("GLB chunk at byte " + to_string(offset) +
                 " is misaligned or truncated");
            return nullptr;
        }
        if (!has_json) {
            if (chunk_type != kGlbChunkJson) {
                Fail("the first GLB chunk must be JSON");
                return nullptr;
            }
            has_json = true;
        } else if (chunk_type != kGlbChunkBin) {
            Fail("unexpected GLB chunk type 0x" +
                 ([&] { ostringstream os; os << hex << chunk_type; return os.str(); })() +
                 " after JSON (only BIN is allowed)");
            return nullptr;
        } else if (body + chunk_length != size) {
            // Spec: a BIN chunk runs to the end of the container.
            Fail("GLB BIN chunk must be the last chunk");
            return nullptr;
        }
        offset = body + chunk_length;
    }
    if (!has_json) {
        Fail("GLB container carries no JSON chunk");
        return nullptr;
    }
    if (offset != size) {
        Fail("GLB has " + to_string(size - offset) +
             " trailing bytes after the last chunk");
        return nullptr;
    }

    cgltf_options options = {};
    options.type = cgltf_file_type_glb;
    cgltf_data* data = nullptr;
    if (cgltf_parse(&options, bytes, size, &data) != cgltf_result_success) {
        Fail("cgltf rejected the JSON chunk");
        return nullptr;
    }
    auto guard = unique_ptr<cgltf_data, void (*)(cgltf_data*)>(
        data, [](cgltf_data* p) { cgltf_free(p); });
    if (cgltf_load_buffers(&options, data, nullptr) != cgltf_result_success) {
        Fail("GLB buffer view references outside the container");
        return nullptr;
    }
    if (cgltf_validate(data) != cgltf_result_success) {
        Fail("glTF document failed validation");
        return nullptr;
    }

    if (data->skins_count || data->animations_count) {
        Fail("skinned/animated assets arrive with the K38.2 segment; "
             "refusing a half-loaded scene");
        return nullptr;
    }
    for (cgltf_size i = 0; i < data->materials_count; ++i) {
        const cgltf_material& material = data->materials[i];
        if (material.has_pbr_metallic_roughness &&
            (material.pbr_metallic_roughness.base_color_texture.texture ||
             material.pbr_metallic_roughness.metallic_roughness_texture
                 .texture ||
             material.normal_texture.texture ||
             material.occlusion_texture.texture ||
             material.emissive_texture.texture)) {
            Fail("material textures arrive with the K38.2 segment; "
                 "refusing a half-loaded scene");
            return nullptr;
        }
    }
    for (cgltf_size i = 0; i < data->images_count; ++i) {
        if (data->images[i].buffer_view || data->images[i].uri) {
            Fail("embedded images arrive with the K38.2 segment; "
                 "refusing a half-loaded scene");
            return nullptr;
        }
    }
    for (cgltf_size i = 0; i < data->meshes_count; ++i) {
        for (cgltf_size p = 0; p < data->meshes[i].primitives_count; ++p) {
            if (data->meshes[i].primitives[p].indices) {
                const cgltf_component_type ct =
                    data->meshes[i].primitives[p].indices->component_type;
                if (ct != cgltf_component_type_r_8u &&
                    ct != cgltf_component_type_r_16u &&
                    ct != cgltf_component_type_r_32u) {
                    Fail("mesh " + string(data->meshes[i].name ? data->meshes[i].name : "") +
                         " uses a signed index accessor");
                    return nullptr;
                }
            }
        }
    }

    const cgltf_scene* scene_data = data->scene;
    if (!scene_data && data->scenes_count) scene_data = &data->scenes[0];
    if (!scene_data) {
        Fail("glTF file has no scene to load");
        return nullptr;
    }

    auto scene = make_unique<Scene>("glb");

    // Materials convert factor-for-factor (§4.1); texture slots are refused
    // above so nothing can load half-styled.
    unordered_map<const cgltf_material*, uint32_t> material_group;
    unordered_map<const cgltf_material*, string> material_key;
    for (cgltf_size i = 0; i < data->materials_count; ++i) {
        const cgltf_material& src = data->materials[i];
        const string key =
            src.name && *src.name ? src.name : "material_" + to_string(i);
        if (scene->Materials.contains(key)) {
            Fail("duplicate material name '" + key + "'");
            return nullptr;
        }
        auto material = make_shared<SceneObjectMaterial>(key);
        if (src.has_pbr_metallic_roughness) {
            const float* base = src.pbr_metallic_roughness.base_color_factor;
            material->SetColor("diffuse", Vector4f({base[0], base[1], base[2], base[3]}));
            material->SetParam("metallic", src.pbr_metallic_roughness.metallic_factor);
            material->SetParam("roughness", src.pbr_metallic_roughness.roughness_factor);
        }
        if (src.emissive_factor[0] || src.emissive_factor[1] ||
            src.emissive_factor[2]) {
            material->SetColor("emission",
                               Vector4f({src.emissive_factor[0],
                                         src.emissive_factor[1],
                                         src.emissive_factor[2], 0.0f}));
        }
        material_group.emplace(&src, static_cast<uint32_t>(i));
        material_key.emplace(&src, key);
        scene->Materials.emplace(key, std::move(material));
    }

    // One geometry per mesh; multi-primitive meshes become
    // name_p<k> geometries so material refs stay one-per-primitive (§4.1).
    unordered_map<const cgltf_mesh*, vector<string>> geometry_keys;
    for (cgltf_size m = 0; m < data->meshes_count; ++m) {
        const cgltf_mesh& mesh = data->meshes[m];
        if (!mesh.primitives_count) {
            Fail("mesh has no primitives");
            return nullptr;
        }
        const string base =
            mesh.name && *mesh.name ? mesh.name : "mesh_" + to_string(m);
        const bool multi = mesh.primitives_count > 1;
        for (cgltf_size p = 0; p < mesh.primitives_count; ++p) {
            const cgltf_primitive& src = mesh.primitives[p];
            string key = base;
            if (multi) key += "_p" + to_string(p);
            if (scene->Geometries.contains(key)) {
                Fail("duplicate geometry name '" + key + "'");
                return nullptr;
            }
            size_t vertex_count = 0;
            bool have_position = false;
            auto geometry = make_shared<SceneObjectGeometry>();
            geometry->SetVisibility(true);
            geometry->SetIfCastShadow(true);
            auto engine_mesh = make_shared<SceneObjectMesh>();

            switch (src.type) {
                case cgltf_primitive_type_triangles:
                    engine_mesh->SetPrimitiveType(
                        PrimitiveType::kPrimitiveTypeTriList);
                    break;
                case cgltf_primitive_type_triangle_strip:
                    engine_mesh->SetPrimitiveType(
                        PrimitiveType::kPrimitiveTypeTriStrip);
                    break;
                default:
                    Fail("mesh '" + base +
                         "' uses an unsupported primitive mode (only "
                         "TRIANGLES and TRIANGLE_STRIP load)");
                    return nullptr;
            }

            for (cgltf_size a = 0; a < src.attributes_count; ++a) {
                const cgltf_attribute& attr = src.attributes[a];
                const char* name = nullptr;
                size_t components = 0;
                VertexDataType dtype = VertexDataType::kVertexDataTypeFloat3;
                switch (attr.type) {
                    case cgltf_attribute_type_position:
                        name = "position";
                        components = 3;
                        break;
                    case cgltf_attribute_type_normal:
                        name = "normal";
                        components = 3;
                        break;
                    case cgltf_attribute_type_tangent:
                        name = "tangent";
                        components = 4;
                        break;
                    case cgltf_attribute_type_texcoord:
                        if (attr.index != 0) {
                            Fail("mesh '" + base + "': only TEXCOORD_0 loads");
                            return nullptr;
                        }
                        name = "texcoord";
                        components = 2;
                        dtype = VertexDataType::kVertexDataTypeFloat2;
                        break;
                    case cgltf_attribute_type_joints:
                    case cgltf_attribute_type_weights:
                        Fail("mesh '" + base +
                             "': skinned attributes arrive with K38.2");
                        return nullptr;
                    default:
                        Fail("mesh '" + base + "': unsupported vertex attribute");
                        return nullptr;
                }
                size_t count = 0;
                float* values = ReadFloatAccessor(
                    data, attr.data, components, count,
                    "mesh '" + base + "' attribute " + name);
                if (!values) return nullptr;
                if (attr.type == cgltf_attribute_type_position) {
                    have_position = true;
                    vertex_count = count;
                } else if (!have_position || count != vertex_count) {
                    delete[] values;
                    Fail("mesh '" + base + "' attribute " + name +
                         " disagrees with the POSITION vertex count");
                    return nullptr;
                }
                engine_mesh->AddVertexArray(SceneObjectVertexArray(
                    name, 0, dtype, reinterpret_cast<uint8_t*>(values),
                    count * components));
            }
            if (!have_position) {
                Fail("mesh '" + base + "' has no POSITION accessor");
                return nullptr;
            }

            if (src.indices) {
                const cgltf_accessor* acc = src.indices;
                const size_t count = acc->count;
                const bool wide =
                    acc->component_type == cgltf_component_type_r_32u;
                auto* out = new (nothrow)
                    uint8_t[count * (wide ? sizeof(uint32_t) : sizeof(uint16_t))];
                if (!out) {
                    Fail("mesh '" + base + "': index allocation failed");
                    return nullptr;
                }
                for (size_t i = 0; i < count; ++i) {
                    const uint32_t value = static_cast<uint32_t>(
                        cgltf_accessor_read_index(acc, i));
                    if (value >= vertex_count) {
                        delete[] out;
                        Fail("mesh '" + base + "': index " + to_string(value) +
                             " is out of range for " +
                             to_string(vertex_count) + " vertices");
                        return nullptr;
                    }
                    if (wide) {
                        reinterpret_cast<uint32_t*>(out)[i] = value;
                    } else {
                        reinterpret_cast<uint16_t*>(out)[i] =
                            static_cast<uint16_t>(value);
                    }
                }
                uint32_t group = 0;
                const auto found = material_group.find(src.material);
                if (src.material && found != material_group.end()) {
                    group = found->second;
                }
                engine_mesh->AddIndexArray(SceneObjectIndexArray(
                    group, 0,
                    wide ? IndexDataType::kIndexDataTypeInt32
                         : IndexDataType::kIndexDataTypeInt16,
                    out, count));
            }

            geometry->AddMesh(std::move(engine_mesh));
            scene->Geometries.emplace(key, std::move(geometry));
            geometry_keys[&mesh].push_back(key);
        }
    }

    // Node tree: depth-first, per-node transform as one matrix (§4.1
    // hierarchy row; the engine composes AppendTransform rows).
    unordered_set<const cgltf_node*> visiting;
    function<shared_ptr<BaseSceneNode>(const cgltf_node*, size_t)> build =
        [&](const cgltf_node* node, size_t index) -> shared_ptr<BaseSceneNode> {
        if (!visiting.insert(node).second) {
            Fail("node '" + NodeKey(node, index) +
                 "' participates in a reference cycle");
            return nullptr;
        }
        const string key = NodeKey(node, index);
        shared_ptr<BaseSceneNode> engine_node;
        if (node->mesh) {
            const auto found = geometry_keys.find(node->mesh);
            if (found == geometry_keys.end()) {
                Fail("node references a mesh without geometries");
                return nullptr;
            }
            auto geo_node = make_shared<SceneGeometryNode>(key);
            geo_node->SetVisibility(true);
            const cgltf_mesh& mesh = *node->mesh;
            for (size_t p = 0; p < found->second.size(); ++p) {
                geo_node->AddSceneObjectRef(found->second[p]);
                const cgltf_material* mat =
                    p < static_cast<size_t>(mesh.primitives_count)
                        ? mesh.primitives[p].material
                        : nullptr;
                const auto known = material_key.find(mat);
                geo_node->AddMaterialRef(
                    mat && known != material_key.end() ? known->second
                                                       : "default");
            }
            engine_node = std::move(geo_node);
        } else {
            engine_node = make_shared<BaseSceneNode>(key);
        }

        Matrix4X4f matrix;
        if (node->has_matrix) {
            matrix = ToEngineMatrix(node->matrix);
        } else {
            matrix = TrsMatrix(node);
        }
        bool identity = true;
        for (int r = 0; r < 4 && identity; ++r) {
            for (int c = 0; c < 4 && identity; ++c) {
                identity = matrix[r][c] == (r == c ? 1.0f : 0.0f);
            }
        }
        if (!identity) {
            engine_node->AppendTransform(
                key.c_str(), make_shared<SceneObjectTransform>(matrix, true));
        }

        for (cgltf_size c = 0; c < node->children_count; ++c) {
            auto child = build(node->children[c], index * 1000 + c + 1);
            if (!child) return nullptr;
            engine_node->AppendChild(std::static_pointer_cast<TreeNode>(child));
        }
        return engine_node;
    };

    for (cgltf_size n = 0; n < scene_data->nodes_count; ++n) {
        auto root = build(scene_data->nodes[n], n);
        if (!root) return nullptr;
        scene->SceneGraph->AppendChild(
            std::static_pointer_cast<TreeNode>(root));
    }

    return scene;
}
