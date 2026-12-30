#include <cmath>
#include <array>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>

#include "AssetLoader.hpp"
#include "OGEX.hpp"
#include "SceneSkinning.hpp"

using namespace My;
using namespace std;

template <typename Key, typename T>
static ostream& operator<<(ostream& out,
                           unordered_map<Key, shared_ptr<T>> map) {
    for (const auto& p : map) {
        if (auto ptr = p.second) out << *ptr << endl;
    }

    return out;
}

int main(int, char**) {
    AssetLoader assetLoader;
    assetLoader.Initialize();

    string ogex_text =
        assetLoader.SyncOpenAndReadTextFileToString("Scene/splash.ogex");

    OgexParser ogexParser;
    if (ogexParser.Parse("Node {")) {
        cerr << "FAILED: malformed OpenGEX must report parse failure" << endl;
        return 1;
    }
    const string cameraPrefix =
        "CameraObject $camera { Param (attrib = \"fov\") {float {1.0}} }\n"
        "CameraNode $node { ObjectRef {ref {$camera}}\n";
    const string targetPrefix =
        "Extension (applic = \"MyGameEngine\", type = \"camera_target\") {";
    for (const auto& invalid : {"float {1.0, 2.0}", "string {\"target\"}",
                                "float {1.0, 2.0, 3.0} float {4.0, 5.0, 6.0}",
                                "float {1.0, 2.0, 0x7F800000}"}) {
        if (ogexParser.Parse(cameraPrefix + targetPrefix + invalid + "}}")) {
            cerr << "FAILED: invalid camera target must fail parsing" << endl;
            return 1;
        }
    }
    auto targetScene = ogexParser.Parse(cameraPrefix + targetPrefix +
                                        "float[3] {{0.5, -0.25, 0.83}}}}");
    if (!targetScene || !targetScene->GetFirstCameraNode() ||
        std::abs(targetScene->GetFirstCameraNode()->GetTarget()[0] - 0.5f) >
            0.001f ||
        std::abs(targetScene->GetFirstCameraNode()->GetTarget()[1] + 0.25f) >
            0.001f ||
        std::abs(targetScene->GetFirstCameraNode()->GetTarget()[2] - 0.83f) >
            0.001f) {
        cerr
            << "FAILED: valid world-space camera target must load after failure"
            << endl;
        return 1;
    }
    auto defaultScene = ogexParser.Parse(cameraPrefix + "}");
    if (!defaultScene || !defaultScene->GetFirstCameraNode() ||
        Length(defaultScene->GetFirstCameraNode()->GetTarget()) > 0.001f) {
        cerr << "FAILED: cameras without target extension must retain origin "
                "target"
             << endl;
        return 1;
    }
    auto makeContourData = [](const std::array<std::array<float, 2>, 4>& points) {
        std::ostringstream data;
        data << "float {";
        bool first = true;
        for (size_t edge = 0; edge < points.size(); ++edge) {
            const auto& start = points[edge];
            const auto& end = points[(edge + 1) % points.size()];
            for (int control = 0; control < 4; ++control) {
                const float t = static_cast<float>(control) / 3.0f;
                if (!first) data << ',';
                data << (start[0] + (end[0] - start[0]) * t) << ','
                     << (start[1] + (end[1] - start[1]) * t);
                first = false;
            }
        }
        data << '}';
        return data.str();
    };
    const std::string areaBezierPrefix =
        "LightObject $profile (type = \"area\") {"
        "Extension (applic = \"MyGameEngine\", "
        "type = \"area_light_bezier\") {";
    const std::string areaBezierSuffix = "}}";
    auto profileScene = ogexParser.Parse(
        areaBezierPrefix +
        makeContourData({{{-1.f, -1.f}, {1.f, -1.f},
                          {1.f, 1.f}, {-1.f, 1.f}}}) +
        areaBezierSuffix);
    auto profile = profileScene
        ? std::dynamic_pointer_cast<SceneObjectAreaLight>(
              profileScene->GetLight("profile"))
        : nullptr;
    if (!profile || profile->GetBezierContours().size() != 1 ||
        profile->GetBezierContours()[0].size() != 4) {
        cerr << "FAILED: closed Bezier area-light contour must load" << endl;
        return 1;
    }
    if (ogexParser.Parse(areaBezierPrefix +
                         "float {0, 0, 1, 0, 1, 1, 0}" +
                         areaBezierSuffix) ||
        ogexParser.Parse(areaBezierPrefix +
                         "float {0, 0, 1, 0, 1, 1, 0, 1}" +
                         areaBezierSuffix)) {
        cerr << "FAILED: malformed Bezier contour must be rejected" << endl;
        return 1;
    }
    const string geometryPrefix =
        "GeometryObject $geo { Mesh (primitive = \"triangles\") {"
        "VertexArray (attrib = \"position\") {float[3] {{0,0,0},{1,0,0},"
        "{0,1,0}}}}\n";
    const string geometrySuffix = "}\nGeometryNode $node { Name {string {\"node\"}} "
                                  "ObjectRef {ref {$geo}} }\n";
    const string ext = "Extension (applic = \"MyGameEngine\", type = ";
    for (const auto& invalid :
         {"\"physics_material\") {float {-1.0, 0.5}}",
          "\"physics_material\") {float {0.5}}",
          "\"rigid_body\") {string {\"kinematic\"} float {1, 0, 0, 0}}",
          "\"rigid_body\") {string {\"dynamic\"} float {0, 0, 0, 0}}",
          "\"motion_constraint\") {string {\"plane\"} float {0.5, 0.5, 0.5}}",
          "\"collision\") {string {\"sphere\"}}"}) {
        if (ogexParser.Parse(geometryPrefix + ext + invalid + geometrySuffix)) {
            cerr << "FAILED: invalid physics extension must fail parsing"
                 << endl;
            return 1;
        }
    }
    auto physicsScene = ogexParser.Parse(
        geometryPrefix + ext + "\"collision\") {string {\"bvhmesh\"}}\n" + ext +
        "\"physics_material\") {float {0.4, 0.95}}\n" + ext +
        "\"rigid_body\") {string {\"dynamic\"} float {2, 1.5, 0, 0}}\n" + ext +
        "\"motion_constraint\") {string {\"plane\"} float {0, 1, 0}}" +
        geometrySuffix);
    auto physicsGeometry =
        physicsScene ? physicsScene->GetGeometry("geo") : nullptr;
    if (!physicsGeometry) {
        cerr << "FAILED: valid physics extensions must load" << endl;
        return 1;
    }
    const auto& physics = physicsGeometry->PhysicsProperties();
    if (physicsGeometry->CollisionType() !=
            SceneObjectCollisionType::kSceneObjectCollisionTypeBvhMesh ||
        std::abs(physics.friction - 0.4f) > 1e-5f ||
        std::abs(physics.restitution - 0.95f) > 1e-5f ||
        physics.bodyType != SceneObjectBodyType::kDynamic ||
        std::abs(physics.mass - 2.0f) > 1e-5f ||
        std::abs(physics.linearVelocity[0] - 1.5f) > 1e-5f ||
        physics.planeNormalAxis != 1) {
        cerr << "FAILED: physics extension values were not preserved" << endl;
        return 1;
    }
    auto deepNodes = [](int depth) {
        string text;
        for (int i = 0; i < depth; i++) text += "Node {";
        for (int i = 0; i < depth; i++) text += "}";
        return text;
    };
    if (!ogexParser.Parse(deepNodes(64)) || ogexParser.Parse(deepNodes(5000))) {
        cerr << "FAILED: nesting must be bounded without rejecting normal "
                "scenes"
             << endl;
        return 1;
    }
    if (ogexParser.Parse(string("Node {}\0Node {}", 15))) {
        cerr << "FAILED: embedded NUL must fail parsing" << endl;
        return 1;
    }
    const string indexPrefix =
        "GeometryObject $geo { Mesh (primitive = \"triangles\") {"
        "VertexArray (attrib = \"position\") {float[3] {{0,0,0},{1,0,0},"
        "{0,1,0}}} IndexArray {";
    for (const auto& invalid : {"unsigned_int32[3] {{0, 1, 3}}",
                                "unsigned_int8[3] {{0, 1, 255}}",
                                "unsigned_int8[3] {{0, 1, 257}}"}) {
        if (ogexParser.Parse(indexPrefix + invalid + "}}}")) {
            cerr << "FAILED: invalid index array must fail parsing" << endl;
            return 1;
        }
    }
    if (!ogexParser.Parse(indexPrefix + "unsigned_int16[3] {{0, 1, 2}}}}}")) {
        cerr << "FAILED: valid index array must load" << endl;
        return 1;
    }
    const string lodMeshPrefix =
        "Mesh (lod = ";
    const string lodMeshSuffix =
        ", primitive = \"triangles\") {"
        "VertexArray (attrib = \"position\") {float[3] "
        "{{0,0,0},{1,0,0},{0,1,0}}}"
        "IndexArray {unsigned_int16[3] {{0,1,2}}}}";
    const string lodScene =
        "Material $vegetation_material {Name {string {\"vegetation\"}}"
        "Color (attrib = \"diffuse\") "
        "{float[4] {{0.2,0.5,0.1,1.0}}}}"
        "GeometryObject $vegetation_geometry {"
        + lodMeshPrefix + "0" + lodMeshSuffix + lodMeshPrefix + "1" +
        lodMeshSuffix + lodMeshPrefix + "2" + lodMeshSuffix +
        "} GeometryNode $vegetation_node {Name {string {\"vegetation\"}}"
        "ObjectRef {ref {$vegetation_geometry}}"
        "MaterialRef (index = 0) {ref {$vegetation_material}}}";
    auto vegetationScene = ogexParser.Parse(lodScene);
    auto vegetationGeometry = vegetationScene
                                  ? vegetationScene->GetGeometry(
                                        "vegetation_geometry")
                                  : nullptr;
    if (!vegetationGeometry || !vegetationGeometry->GetMeshLOD(0).lock() ||
        !vegetationGeometry->GetMeshLOD(1).lock() ||
        !vegetationGeometry->GetMeshLOD(2).lock()) {
        cerr << "FAILED: native vegetation scene must expose three LOD meshes"
             << endl;
        return 1;
    }
    if (ogexParser.Parse(geometryPrefix + ext +
                         "\"collision\") {string {\"cone\"}}" +
                         geometrySuffix)) {
        cerr << "FAILED: unknown collision shape must fail parsing" << endl;
        return 1;
    }
    const string animationPrefix =
        "Node $n { Translation %t (kind = \"x\") {float {0}}\n"
        "Animation { Track (target = %t) { Time (curve = \"linear\") {Key "
        "{float {0, 1, 2}}} Value (curve = \"linear\") {Key {float {";
    if (ogexParser.Parse(animationPrefix + "0, 1}}}}}}") ||
        ogexParser.Parse(animationPrefix + "0, 1, 0x7F800000}}}}}}")) {
        cerr << "FAILED: inconsistent animation keys must fail parsing" << endl;
        return 1;
    }
    if (!ogexParser.Parse(animationPrefix + "0, 1, 4}}}}}}")) {
        cerr << "FAILED: valid animation must load" << endl;
        return 1;
    }
    {
        const auto text = assetLoader.SyncOpenAndReadTextFileToString(
            "Scene/skeletal_stick_figure.ogex");
        auto scene = ogexParser.Parse(text);
        auto node = scene ? scene->GetFirstGeometryNode() : nullptr;
        auto geometry = node ? scene->GetGeometry(node->GetSceneObjectRef()) : nullptr;
        auto mesh = geometry ? geometry->GetMesh().lock() : nullptr;
        if (!mesh || !mesh->GetSkin() || mesh->GetSkin()->boneNames.size() != 6) {
            cerr << "FAILED: skeletal scene skin must load" << endl;
            return 1;
        }
        SkinnedVertexStreams bind, animated;
        string error;
        if (!DeformSkin(*scene, *node, *mesh, bind, error)) {
            cerr << "FAILED: bind skinning: " << error << endl;
            return 1;
        }
        for (size_t stream = 0; stream < bind.attributes.size(); ++stream) {
            if (bind.attributes[stream].empty()) continue;
            const auto& array = mesh->GetVertexPropertyArray(stream);
            const auto* original = static_cast<const float*>(array.GetData());
            for (size_t i = 0; i < bind.attributes[stream].size(); ++i) {
                if (std::abs(bind.attributes[stream][i] - original[i]) > 1e-4f) {
                    cerr << "FAILED: bind pose must preserve vertex streams" << endl;
                    return 1;
                }
            }
        }
        // Evaluated Blender vertex 159 at frames 1, 13, 19, 25, 31, 37, and 49.
        const float blenderBind[] = {0.7680074f, -0.0606218f, 1.2800121f};
        const struct {
            int milliseconds;
            float position[3];
        } blenderFrames[] = {
            {500, {0.4118866f, 0.4955977f, 1.1044898f}},
            {750, {0.5650239f, 0.3402445f, 1.1213105f}},
            {1000, {0.7680074f, -0.0606218f, 1.2800121f}},
            {1250, {0.7443130f, -0.4437864f, 1.5623345f}},
            {1500, {0.6579499f, -0.5804366f, 1.7097685f}},
            {2000, {0.7680074f, -0.0606218f, 1.2800121f}},
        };
        size_t sampleVertex = bind.attributes[0].size();
        for (size_t i = 0; i < bind.attributes[0].size(); i += 3) {
            if (std::abs(bind.attributes[0][i] - blenderBind[0]) < 1e-4f &&
                std::abs(bind.attributes[0][i + 1] - blenderBind[1]) < 1e-4f &&
                std::abs(bind.attributes[0][i + 2] - blenderBind[2]) < 1e-4f) {
                sampleVertex = i;
                break;
            }
        }
        if (sampleVertex == bind.attributes[0].size()) {
            cerr << "FAILED: Blender reference vertex missing" << endl;
            return 1;
        }
        SkinnedVertexStreams previous = bind;
        float maxDelta = 0.0f;
        for (int step = 1; step <= 2000; ++step) {
            for (const auto& weak : scene->AnimatableNodes) {
                if (auto animatedNode = weak.lock()) {
                    BaseSceneNode::animation_clip_iterator it;
                    if (animatedNode->GetFirstAnimationClip(it))
                        it->second->Update(step * 0.001f);
                }
            }
            SkinnedVertexStreams current;
            if (!DeformSkin(*scene, *node, *mesh, current, error)) {
                cerr << "FAILED: skin at " << step << " ms: " << error << endl;
                return 1;
            }
            for (const auto& reference : blenderFrames) {
                if (step != reference.milliseconds) continue;
                for (size_t component = 0; component < 3; ++component) {
                    if (std::abs(current.attributes[0][sampleVertex + component] -
                                 reference.position[component]) > 1e-3f) {
                        cerr << "FAILED: Blender vertex at " << step
                             << " ms, component " << component << ": "
                             << current.attributes[0][sampleVertex + component] << endl;
                        return 1;
                    }
                }
            }
            for (size_t i = 0; i < current.attributes[0].size(); ++i) {
                const auto delta = std::abs(current.attributes[0][i] -
                                            previous.attributes[0][i]);
                maxDelta = (std::max)(maxDelta, delta);
                if (delta > 0.025f) {
                    cerr << "FAILED: discontinuous skin at " << step
                         << " ms, component " << i << ", delta " << delta << endl;
                    return 1;
                }
            }
            previous = std::move(current);
        }
        cout << "Maximum skin vertex component displacement per millisecond: "
             << maxDelta << endl;
        for (const auto& weak : scene->AnimatableNodes) {
            if (auto animatedNode = weak.lock()) {
                BaseSceneNode::animation_clip_iterator it;
                if (animatedNode->GetFirstAnimationClip(it)) it->second->Update(0.5f);
            }
        }
        if (!DeformSkin(*scene, *node, *mesh, animated, error)) {
            cerr << "FAILED: animated skinning: " << error << endl;
            return 1;
        }
        bool changed = false;
        for (size_t stream = 0; stream < bind.attributes.size(); ++stream) {
            for (size_t i = 0; i < bind.attributes[stream].size(); ++i)
                changed |= std::abs(bind.attributes[stream][i] -
                                    animated.attributes[stream][i]) > 1e-4f;
        }
        if (!changed) {
            cerr << "FAILED: bone animation must deform vertices" << endl;
            return 1;
        }
        auto invalidSkin = text;
        const auto array = invalidSkin.find("BoneIndexArray");
        const auto firstIndex = invalidSkin.find("0, 0", array);
        if (array == string::npos || firstIndex == string::npos) {
            cerr << "FAILED: expected skin fixture layout" << endl;
            return 1;
        }
        invalidSkin.replace(firstIndex, 1, "65535");
        if (ogexParser.Parse(invalidSkin)) {
            cerr << "FAILED: out-of-range skin bone index must fail" << endl;
            return 1;
        }
    }
    {
        Scene scene("weighted skin");
        auto parent = make_shared<BaseSceneNode>("parent");
        auto parentTranslation = make_shared<SceneObjectTranslation>('x', 10.0f);
        parent->AppendTransform("parent", parentTranslation);
        auto first = make_shared<SceneBoneNode>("first");
        auto second = make_shared<SceneBoneNode>("second");
        auto translation = make_shared<SceneObjectTranslation>('x', 0.0f);
        second->AppendTransform("translation", translation);
        auto node = make_shared<SceneGeometryNode>("mesh");
        scene.BoneNodes["first"] = first;
        scene.BoneNodes["second"] = second;
        parent->AppendChild(shared_ptr<TreeNode>(first));
        parent->AppendChild(shared_ptr<TreeNode>(second));
        parent->AppendChild(shared_ptr<TreeNode>(node));
        scene.SceneGraph->AppendChild(shared_ptr<TreeNode>(parent));

        SceneObjectMesh mesh;
        auto data = make_unique<uint8_t[]>(3 * sizeof(float));
        const float initial[] = {0.0f, 0.0f, 0.0f};
        memcpy(data.get(), initial, sizeof(initial));
        mesh.AddVertexArray(SceneObjectVertexArray(
            "position", 0, VertexDataType::kVertexDataTypeFloat3, data.release(), 3));
        SceneObjectSkin skin;
        BuildIdentityMatrix(skin.meshBind);
        MatrixTranslation(skin.meshBind, 10.0f, 0.0f, 0.0f);
        Matrix4X4f inverseBind;
        MatrixTranslation(inverseBind, -10.0f, 0.0f, 0.0f);
        skin.boneNames = {"first", "second"};
        skin.inverseBoneBinds = {inverseBind, inverseBind};
        skin.boneCounts = {2};
        skin.boneIndices = {0, 1};
        skin.boneWeights = {0.25f, 0.75f};
        mesh.SetSkin(std::move(skin));
        SkinnedVertexStreams result;
        string error;
        if (!DeformSkin(scene, *node, mesh, result, error) ||
            std::abs(result.attributes[0][0]) > 1e-5f) {
            cerr << "FAILED: transformed bind pose: " << error << endl;
            return 1;
        }
        translation->Update(4.0f);
        if (!DeformSkin(scene, *node, mesh, result, error) ||
            std::abs(result.attributes[0][0] - 3.0f) > 1e-5f) {
            cerr << "FAILED: weighted, parented bones: " << error << endl;
            return 1;
        }
        auto invalidSkin = *mesh.GetSkin();
        invalidSkin.boneWeights[0] = -1.0f;
        mesh.SetSkin(std::move(invalidSkin));
        if (DeformSkin(scene, *node, mesh, result, error)) {
            cerr << "FAILED: negative skin weight accepted" << endl;
            return 1;
        }
        invalidSkin = *mesh.GetSkin();
        invalidSkin.boneWeights[0] = std::numeric_limits<float>::quiet_NaN();
        mesh.SetSkin(std::move(invalidSkin));
        if (DeformSkin(scene, *node, mesh, result, error)) {
            cerr << "FAILED: non-finite skin weight accepted" << endl;
            return 1;
        }
        invalidSkin = *mesh.GetSkin();
        invalidSkin.boneWeights[0] = 0.25f;
        invalidSkin.boneCounts[0] = 0;
        mesh.SetSkin(std::move(invalidSkin));
        if (DeformSkin(scene, *node, mesh, result, error)) {
            cerr << "FAILED: zero skin influences accepted" << endl;
            return 1;
        }
        invalidSkin = *mesh.GetSkin();
        invalidSkin.boneCounts[0] = 2;
        invalidSkin.boneNames[0] = "missing";
        mesh.SetSkin(std::move(invalidSkin));
        if (DeformSkin(scene, *node, mesh, result, error)) {
            cerr << "FAILED: missing skin bone accepted" << endl;
            return 1;
        }
        invalidSkin = *mesh.GetSkin();
        invalidSkin.inverseBoneBinds.clear();
        mesh.SetSkin(std::move(invalidSkin));
        if (DeformSkin(scene, *node, mesh, result, error)) {
            cerr << "FAILED: incomplete inverse binds accepted" << endl;
            return 1;
        }
    }
    {
        shared_ptr<Scene> pScene = ogexParser.Parse(ogex_text);
        if (!pScene) {
            cerr << "FAILED: valid OpenGEX must load after a parse failure"
                 << endl;
            return 1;
        }
    }  // note texture in the scene will be async loaded until process terminate

    assetLoader.Finalize();

    return 0;
}
