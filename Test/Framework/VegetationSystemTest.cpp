#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <iostream>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4100)
#endif
#include "IAssetReader.hpp"
#ifdef _MSC_VER
#pragma warning(pop)
#endif
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4100 4244 4305 4996)
#endif
#include "FrameStructure.hpp"
#include "ISceneParser.hpp"
#include "SceneObjectGeometry.hpp"
#include "SceneManager.hpp"
#ifdef _MSC_VER
#pragma warning(pop)
#endif
#include "VegetationCatalog.hpp"
#include "VegetationSceneLoader.hpp"
#include "VegetationStreaming.hpp"

using namespace My;

namespace {

int failures = 0;

void Expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAILED: " << message << '\n';
        ++failures;
    }
}

class MemoryAssets : public IAssetReader {
   public:
    Buffer SyncOpenAndReadBinary(const char*) override {
        return {};
    }

    std::string SyncOpenAndReadTextFileToString(
        const char* fileName) override {
        const auto it = files.find(fileName);
        return it == files.end() ? std::string{} : it->second;
    }

    std::unordered_map<std::string, std::string> files;
};

class MemorySceneParser : public ISceneParser {
   public:
    std::unique_ptr<Scene> Parse(const std::string& text) override {
        lastText = text;
        ++parseCount;
        return std::move(nextScene);
    }

    std::unique_ptr<Scene> nextScene;
    std::string lastText;
    int parseCount = 0;
};

class RecordingResources : public ISceneResourceLoader {
   public:
    bool Load(Scene& scene) override {
        ++loadCount;
        if (onLoad) onLoad(scene);
        return succeed;
    }

    std::function<void(Scene&)> onLoad;
    int loadCount = 0;
    bool succeed = true;
};

std::unique_ptr<Scene> MakeLodScene(
    size_t lodCount, const std::string& geometryKey = "vegetation") {
    auto scene = std::make_unique<Scene>("vegetation");
    auto geometry = std::make_shared<SceneObjectGeometry>();
    for (size_t lod = 0; lod < lodCount; ++lod) {
        geometry->AddMesh(std::make_shared<SceneObjectMesh>());
    }
    scene->Geometries.emplace(geometryKey, std::move(geometry));
    const std::string materialKey = geometryKey + "_material";
    scene->Materials.emplace(
        materialKey, std::make_shared<SceneObjectMaterial>(materialKey));
    const std::string nodeKey = geometryKey + "_node";
    auto node = std::make_shared<SceneGeometryNode>(nodeKey);
    node->AddSceneObjectRef(geometryKey);
    node->AddMaterialRef(materialKey);
    scene->GeometryNodes.emplace(nodeKey, node);
    scene->LUT_Name_GeometryNode.emplace(geometryKey, node);
    scene->SceneGraph->AppendChild(std::move(node));
    return scene;
}

void TestSceneManagerIntegration() {
    MemoryAssets assets;
    assets.files["base.ogex"] = "scene data";
    assets.files["vegetation/catalog.json"] =
        "{\"schema\":\"gefs.vegetation-catalog.v1\",\"species\":["
        "{\"id\":\"grass\",\"manifest\":\"vegetation/grass.json\"},"
        "{\"id\":\"grass-collision\","
        "\"manifest\":\"vegetation/grass-collision.json\"},"
        "{\"id\":\"grass-failure\","
        "\"manifest\":\"vegetation/grass-failure.json\"}]}";
    assets.files["vegetation/grass.json"] =
        "{\"schema\":\"gefs.vegetation.v1\",\"species\":\"grass\","
        "\"seed\":1,\"height\":1.0,\"radius\":1.0,\"wind\":\"leaf\","
        "\"engine_scene\":\"grass.ogex\",\"lods\":["
        "{\"lod\":0,\"file\":\"0.glb\",\"vertices\":30,\"triangles\":3,"
        "\"distance\":0.0},{\"lod\":1,\"file\":\"1.glb\",\"vertices\":20,"
        "\"triangles\":2,\"distance\":10.0},{\"lod\":2,\"file\":\"2.glb\","
        "\"vertices\":10,\"triangles\":1,\"distance\":20.0}]}";
    assets.files["vegetation/grass-collision.json"] =
        "{\"schema\":\"gefs.vegetation.v1\",\"species\":\"grass-collision\","
        "\"seed\":2,\"height\":1.0,\"radius\":1.0,\"wind\":\"leaf\","
        "\"engine_scene\":\"grass.ogex\",\"lods\":["
        "{\"lod\":0,\"file\":\"0.glb\",\"vertices\":30,\"triangles\":3,"
        "\"distance\":0.0},{\"lod\":1,\"file\":\"1.glb\",\"vertices\":20,"
        "\"triangles\":2,\"distance\":10.0},{\"lod\":2,\"file\":\"2.glb\","
        "\"vertices\":10,\"triangles\":1,\"distance\":20.0}]}";
    assets.files["vegetation/grass-failure.json"] =
        "{\"schema\":\"gefs.vegetation.v1\",\"species\":\"grass-failure\","
        "\"seed\":3,\"height\":1.0,\"radius\":1.0,\"wind\":\"leaf\","
        "\"engine_scene\":\"grass.ogex\",\"lods\":["
        "{\"lod\":0,\"file\":\"0.glb\",\"vertices\":30,\"triangles\":3,"
        "\"distance\":0.0},{\"lod\":1,\"file\":\"1.glb\",\"vertices\":20,"
        "\"triangles\":2,\"distance\":10.0},{\"lod\":2,\"file\":\"2.glb\","
        "\"vertices\":10,\"triangles\":1,\"distance\":20.0}]}";
    assets.files["vegetation/grass.ogex"] = "scene data";
    MemorySceneParser parser;
    RecordingResources resources;
    SceneManager scenes(assets, parser, resources);

    parser.nextScene = std::make_unique<Scene>("active");
    parser.nextScene->Geometries.emplace("base",
                                         std::make_shared<SceneObjectGeometry>());
    Expect(scenes.LoadScene("base.ogex") == 0,
           "load base scene before adding vegetation");
    auto activeScene = scenes.GetSceneForRendering();
    const auto revision = scenes.GetSceneRevision();
    bool resourcesSawUnpublishedScene = false;
    resources.onLoad = [&](Scene& additional) {
        resourcesSawUnpublishedScene =
            scenes.GetSceneRevision() == revision &&
            activeScene->Geometries.count("vegetation") == 0 &&
            !additional.SkyBox && !additional.Terrain;
    };

    parser.nextScene = MakeLodScene(3);
    Expect(scenes.LoadVegetationSpecies("vegetation/catalog.json", "grass") ==
               0,
           "append parsed vegetation to the active scene");
    Expect(resourcesSawUnpublishedScene && resources.loadCount == 2,
           "load vegetation resources before merging the scene");
    Expect(scenes.GetSceneForRendering().get() == activeScene.get() &&
               scenes.GetSceneRevision() == revision + 1 &&
               activeScene->Geometries.count("base") == 1 &&
               activeScene->Geometries.count("vegetation") == 1 &&
               activeScene->Materials.count("vegetation_material") == 1 &&
               activeScene->GeometryNodes.count("vegetation_node") == 1 &&
               activeScene->LUT_Name_GeometryNode.count("vegetation") == 1 &&
               activeScene->vegetationSpecies.count("grass") == 1 &&
               activeScene->GetVegetationPlacements().size() == 1 &&
               activeScene->SceneGraph->GetChildCount() == 1 &&
               activeScene->SceneGraph->GetChildNodes()[0]->GetChildCount() ==
                   1,
           "publish vegetation objects and graph under a new scene revision");
    const auto vegetation =
        activeScene->Geometries.at("vegetation");
    Expect(vegetation->GetMeshLOD(0).lock() &&
               vegetation->GetMeshLOD(1).lock() &&
               vegetation->GetMeshLOD(2).lock(),
           "retain all vegetation LOD meshes after merging");
    const auto vegetationNode = scenes.GetSceneGeometryNode("vegetation").lock();
    Expect(vegetationNode &&
               vegetationNode->GetSceneObjectRef() == "vegetation" &&
               vegetationNode->GetMaterialRef(0) == "vegetation_material" &&
               vegetationNode->GetVegetationSpeciesId() == "grass",
           "preserve geometry-node object and material references");

    std::string placementError;
    const auto originalPlacements = activeScene->GetVegetationPlacements();
    auto invalidPlacements = originalPlacements;
    invalidPlacements.front().scale = 0.0f;
    Expect(!activeScene->ReplaceVegetationPlacements(
               std::move(invalidPlacements), placementError) &&
               !placementError.empty() &&
               activeScene->GetVegetationPlacements() == originalPlacements,
           "reject invalid placement replacements transactionally");
    auto unknownSpeciesPlacements = originalPlacements;
    unknownSpeciesPlacements.front().speciesId = "missing";
    Expect(!activeScene->ReplaceVegetationPlacements(
               std::move(unknownSpeciesPlacements), placementError) &&
               !placementError.empty() &&
               activeScene->GetVegetationPlacements() == originalPlacements,
           "reject placements for species that are not loaded");
    std::vector<VegetationPlacement> duplicateIds{
        {10, "grass", 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 10, "demo"},
        {10, "grass", 2.0f, 0.0f, 0.0f, 0.8f, 0.5f, 11, "demo"}};
    Expect(!activeScene->ReplaceVegetationPlacements(
               std::move(duplicateIds), placementError) &&
               !placementError.empty() &&
               activeScene->GetVegetationPlacements() == originalPlacements,
           "reject duplicate per-species instance IDs transactionally");
    std::vector<VegetationPlacement> repeatedPlacements{
        {10, "grass", 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 10, "demo"},
        {11, "grass", 2.0f, 0.0f, 0.0f, 0.8f, 0.5f, 11, "demo"}};
    Expect(activeScene->ReplaceVegetationPlacements(
               std::move(repeatedPlacements), placementError) &&
               placementError.empty() &&
               activeScene->GetVegetationPlacements().size() == 2 &&
               scenes.GetSceneRevision() == revision + 1,
           "publish repeated placements through the scene runtime API");

    const int loadsBeforeCollision = resources.loadCount;
    const auto revisionBeforeCollision = scenes.GetSceneRevision();
    const auto placementsBeforeCollision =
        activeScene->GetVegetationPlacements();
    parser.nextScene = MakeLodScene(3, "base");
    Expect(scenes.LoadVegetationSpecies("vegetation/catalog.json",
                                        "grass-collision") != 0,
           "reject vegetation object-key collisions");
    Expect(resources.loadCount == loadsBeforeCollision &&
               scenes.GetSceneRevision() == revisionBeforeCollision &&
               activeScene->Geometries.count("vegetation") == 1 &&
               activeScene->GetVegetationPlacements() ==
                   placementsBeforeCollision,
           "collision failure leaves the active scene unchanged");

    resources.succeed = false;
    parser.nextScene = MakeLodScene(3, "otherVegetation");
    Expect(scenes.LoadVegetationSpecies("vegetation/catalog.json",
                                        "grass-failure") != 0,
           "reject vegetation resource-loading failures");
    Expect(scenes.GetSceneRevision() == revisionBeforeCollision &&
               activeScene->SceneGraph->GetChildCount() == 1 &&
               activeScene->GetVegetationPlacements() ==
                   placementsBeforeCollision,
           "resource failure leaves scene graph and revision unchanged");
}

void TestCatalogAndLod() {
    VegetationCatalog catalog;
    const std::string catalogText =
        "{\"schema\":\"gefs.vegetation-catalog.v1\",\"species\":"
        "[{\"id\":\"grass-meadow\",\"manifest\":\"grass-meadow/grass-meadow_manifest.json\"}]}";
    Expect(catalog.LoadCatalogManifest(catalogText),
           "load a vegetation catalog manifest");

    const std::string speciesText =
        "{\"schema\":\"gefs.vegetation.v1\",\"species\":\"grass-meadow\","
        "\"seed\":2026,\"height\":0.75,\"radius\":1.2,"
        "\"wind\":\"leaf\",\"engine_scene\":\"grass-meadow_scene.ogex\","
        "\"lods\":["
        "{\"lod\":0,\"file\":\"grass-meadow_lod0.glb\",\"vertices\":560,"
        "\"triangles\":140,\"distance\":0.0},"
        "{\"lod\":1,\"file\":\"grass-meadow_lod1.glb\",\"vertices\":237,"
        "\"triangles\":93,\"distance\":25.0},"
        "{\"lod\":2,\"file\":\"grass-meadow_lod2.glb\",\"vertices\":75,"
        "\"triangles\":19,\"distance\":60.0}]}";
    Expect(catalog.LoadSpeciesManifest("grass-meadow", speciesText),
           "load and validate a decreasing LOD manifest");

    const VegetationSpecies* species = catalog.Find("grass-meadow");
    Expect(species != nullptr && species->lods.size() == 3,
           "find a catalog species");
    if (species) {
        Expect(species->manifestFile ==
                   "grass-meadow/grass-meadow_manifest.json",
               "retain the species manifest path");
        Expect(species->engineSceneFile == "grass-meadow_scene.ogex",
               "retain the engine-native scene path");
        Expect(species->wind == VegetationWindMode::kLeaf,
               "load the authored wind response mode");
        Expect(SelectVegetationLod(*species, 24.0f) == 0,
               "LOD0 before the first threshold");
        Expect(SelectVegetationLod(*species, 25.0f) == 1,
               "LOD1 at the exact threshold");
        Expect(SelectVegetationLod(*species, 60.0f) == 2,
               "LOD2 at the exact threshold");
        Expect(SelectVegetationLod(*species, -1.0f) == 0,
               "invalid distance safely falls back to LOD0");

        VegetationPlacement placement;
        placement.x = 2.0f;
        placement.y = 3.0f;
        placement.z = 4.0f;
        placement.scale = 2.0f;
        std::array<float, 16> transform{};
        Expect(BuildVegetationInstanceTransform(placement, transform) &&
                   transform[0] == 2.0f && transform[5] == 2.0f &&
                   transform[10] == 2.0f && transform[12] == 2.0f &&
                   transform[13] == 3.0f && transform[14] == 4.0f &&
                   transform[15] == 1.0f,
               "pack a row-major, row-vector instance transform");

        placement.yawRadians = 1.57079632679f;
        Expect(BuildVegetationInstanceTransform(placement, transform) &&
                   std::abs(transform[0]) < 0.00001f &&
                   transform[2] == -2.0f && transform[8] == 2.0f &&
                   std::abs(transform[10]) < 0.00001f,
               "include instance yaw in the transform");

        const auto previousTransform = transform;
        placement.scale = 0.0f;
        Expect(!BuildVegetationInstanceTransform(placement, transform) &&
                   transform == previousTransform,
               "reject invalid instance scale without changing output");
    }

    const std::string badText =
        "{\"schema\":\"gefs.vegetation.v1\",\"species\":\"grass-meadow\","
        "\"height\":1.0,\"radius\":1.0,\"lods\":["
        "{\"lod\":0,\"file\":\"0.glb\",\"vertices\":300,\"triangles\":100,\"distance\":0.0},"
        "{\"lod\":1,\"file\":\"1.glb\",\"vertices\":200,\"triangles\":200,\"distance\":25.0},"
        "{\"lod\":2,\"file\":\"2.glb\",\"vertices\":100,\"triangles\":50,\"distance\":60.0}]}";
    VegetationCatalog badCatalog;
    badCatalog.LoadCatalogManifest(catalogText);
    Expect(!badCatalog.LoadSpeciesManifest("grass-meadow", badText),
           "reject a non-decreasing LOD manifest");

    const std::string badDistanceText =
        "{\"schema\":\"gefs.vegetation.v1\",\"species\":\"grass-meadow\","
        "\"height\":1.0,\"radius\":1.0,\"lods\":["
        "{\"lod\":0,\"file\":\"0.glb\",\"vertices\":300,\"triangles\":100,\"distance\":0.0},"
        "{\"lod\":1,\"file\":\"1.glb\",\"vertices\":200,\"triangles\":50,\"distance\":0.0},"
        "{\"lod\":2,\"file\":\"2.glb\",\"vertices\":100,\"triangles\":20,\"distance\":60.0}]}";
    Expect(!badCatalog.LoadSpeciesManifest("grass-meadow", badDistanceText),
           "reject duplicate LOD distance thresholds");

    const std::string badIndexText =
        "{\"schema\":\"gefs.vegetation.v1\",\"species\":\"grass-meadow\","
        "\"height\":1.0,\"radius\":1.0,\"lods\":["
        "{\"lod\":0,\"file\":\"0.glb\",\"vertices\":300,\"triangles\":100,\"distance\":0.0},"
        "{\"lod\":2,\"file\":\"1.glb\",\"vertices\":200,\"triangles\":50,\"distance\":25.0},"
        "{\"lod\":2,\"file\":\"2.glb\",\"vertices\":100,\"triangles\":20,\"distance\":60.0}]}";
    Expect(!badCatalog.LoadSpeciesManifest("grass-meadow", badIndexText),
           "reject duplicated or missing LOD indices");

    const std::string overflowingNumberText =
        "{\"schema\":\"gefs.vegetation.v1\",\"species\":\"grass-meadow\","
        "\"seed\":18446744073709551616,\"height\":1.0,\"radius\":1.0,"
        "\"lods\":["
        "{\"lod\":0,\"file\":\"0.glb\",\"vertices\":300,\"triangles\":100,\"distance\":0.0},"
        "{\"lod\":1,\"file\":\"1.glb\",\"vertices\":200,\"triangles\":50,\"distance\":25.0},"
        "{\"lod\":2,\"file\":\"2.glb\",\"vertices\":100,\"triangles\":20,\"distance\":60.0}]}";
    Expect(!badCatalog.LoadSpeciesManifest("grass-meadow",
                                           overflowingNumberText),
           "reject overflowing manifest numbers without throwing");

    const std::string invalidWindText =
        "{\"schema\":\"gefs.vegetation.v1\",\"species\":\"grass-meadow\","
        "\"height\":1.0,\"radius\":1.0,\"wind\":\"unknown\",\"lods\":["
        "{\"lod\":0,\"file\":\"0.glb\",\"vertices\":300,\"triangles\":100,\"distance\":0.0},"
        "{\"lod\":1,\"file\":\"1.glb\",\"vertices\":200,\"triangles\":50,\"distance\":25.0},"
        "{\"lod\":2,\"file\":\"2.glb\",\"vertices\":100,\"triangles\":20,\"distance\":60.0}]}";
    Expect(!badCatalog.LoadSpeciesManifest("grass-meadow", invalidWindText),
           "reject unknown wind response modes");
}

void TestLoadingCatalogFromAssets() {
    MemoryAssets assets;
    assets.files.emplace(
        "vegetation/catalog.json",
        "{\"schema\":\"gefs.vegetation-catalog.v1\",\"species\":["
        "{\"id\":\"grass-meadow\",\"manifest\":"
        "\"vegetation/grass-meadow/manifest.json\"}]}");
    assets.files.emplace(
        "vegetation/grass-meadow/manifest.json",
        "{\"schema\":\"gefs.vegetation.v1\",\"species\":\"grass-meadow\","
        "\"height\":0.75,\"radius\":1.2,\"engine_scene\":\"scene.ogex\","
        "\"lods\":["
        "{\"lod\":0,\"file\":\"0.glb\",\"vertices\":300,"
        "\"triangles\":100,\"distance\":0.0},"
        "{\"lod\":1,\"file\":\"1.glb\",\"vertices\":200,"
        "\"triangles\":50,\"distance\":25.0},"
        "{\"lod\":2,\"file\":\"2.glb\",\"vertices\":100,"
        "\"triangles\":20,\"distance\":60.0}]}");

    VegetationCatalog catalog;
    Expect(catalog.LoadFromAssets(assets, "vegetation/catalog.json"),
           "load catalog and species manifests from the asset reader");
    const auto* species = catalog.Find("grass-meadow");
    Expect(species != nullptr &&
               species->engineSceneFile ==
                   "vegetation/grass-meadow/scene.ogex",
           "resolve the native scene path beside its species manifest");

    assets.files["vegetation/grass-meadow/manifest.json"] = "{}";
    Expect(!catalog.LoadFromAssets(assets, "vegetation/catalog.json"),
           "reject an invalid species manifest during asset loading");
    species = catalog.Find("grass-meadow");
    Expect(species != nullptr &&
               species->engineSceneFile ==
                   "vegetation/grass-meadow/scene.ogex",
           "preserve the previous catalog when asset loading fails");

    Expect(!catalog.LoadFromAssets(assets, "../catalog.json"),
           "reject a catalog manifest path outside the asset root");
    assets.files["vegetation/catalog.json"] =
        "{\"schema\":\"gefs.vegetation-catalog.v1\",\"species\":["
        "{\"id\":\"grass-meadow\",\"manifest\":\"../outside.json\"}]}";
    Expect(!catalog.LoadFromAssets(assets, "vegetation/catalog.json"),
           "reject asset manifest paths that escape the asset root");
}

void TestInstancingAndStreaming() {
    VegetationCatalog catalog;
    const std::string speciesText =
        "{\"schema\":\"gefs.vegetation.v1\",\"species\":\"grass-meadow\","
        "\"height\":0.75,\"radius\":1.2,\"lods\":["
        "{\"lod\":0,\"file\":\"0.glb\",\"vertices\":560,\"triangles\":140,\"distance\":0.0},"
        "{\"lod\":1,\"file\":\"1.glb\",\"vertices\":237,\"triangles\":93,\"distance\":25.0},"
        "{\"lod\":2,\"file\":\"2.glb\",\"vertices\":75,\"triangles\":19,\"distance\":60.0}]}";
    Expect(catalog.LoadSpeciesManifest("grass-meadow", speciesText),
           "load species for batch tests");

    std::vector<VegetationPlacement> placements;
    placements.reserve(10000);
    for (std::uint64_t i = 0; i < 10000; ++i) {
        placements.push_back(VegetationPlacement{
            i, "grass-meadow",
            i % 100 == 0 ? 10.0f : 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f, i, "chunk-a"});
    }
    const auto batches =
        BatchVegetationInstances(placements, catalog, 0.0f, 0.0f, 0.0f);
    std::uint64_t batched = 0;
    for (const auto& batch : batches) {
        batched += batch.placements.size();
    }
    Expect(batched == 10000, "batch all placements without loss");
    Expect(batches.size() >= 1,
           "produce at least one shared instance batch");

    const std::vector<VegetationPlacement> chunkPlacements{
        {10001, "grass-meadow", 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1,
         "chunk-a"},
        {10002, "grass-meadow", 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 2,
         "chunk-b"},
        {10003, "grass-meadow", 2.0f, 0.0f, 0.0f, 1.0f, 0.0f, 3,
         "chunk-a"},
    };
    const auto chunkBatches =
        BatchVegetationInstances(chunkPlacements, catalog, 0.0f, 0.0f, 0.0f);
    Expect(chunkBatches.size() == 2,
           "keep batches separate across streaming chunks");
    if (chunkBatches.size() == 2) {
        Expect(chunkBatches[0].chunkId == "chunk-a" &&
                   chunkBatches[0].placements.size() == 2 &&
                   chunkBatches[1].chunkId == "chunk-b" &&
                   chunkBatches[1].placements.size() == 1,
               "retain each batch's chunk ownership");
    }

    std::vector<std::array<float, 16>> instanceTransforms;
    std::string transformError;
    Expect(!chunkBatches.empty() &&
               BuildVegetationInstanceTransforms(
                   chunkBatches[0], instanceTransforms, transformError) &&
               instanceTransforms.size() == 2 &&
               instanceTransforms[0][12] == 0.0f &&
               instanceTransforms[1][12] == 2.0f &&
               transformError.empty(),
           "pack transforms in the same order as a chunk's instance batch");

    VegetationPlacement invalidPlacement{
        10004, "grass-meadow", 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 4,
        "chunk-a"};
    VegetationInstanceBatch invalidBatch{
        "grass-meadow", "chunk-a", 0, {&invalidPlacement}};
    const auto transformsBeforeFailure = instanceTransforms;
    Expect(!BuildVegetationInstanceTransforms(
               invalidBatch, instanceTransforms, transformError) &&
               !transformError.empty() &&
               instanceTransforms == transformsBeforeFailure,
           "reject invalid batches without partially replacing upload data");

    VegetationInstanceBatch nullPlacementBatch{
        "grass-meadow", "chunk-a", 0, {nullptr}};
    transformError.clear();
    Expect(!BuildVegetationInstanceTransforms(
               nullPlacementBatch, instanceTransforms, transformError) &&
               !transformError.empty() &&
               instanceTransforms == transformsBeforeFailure,
           "reject null placements without partially replacing upload data");

    auto sharedTransforms =
        std::make_shared<const std::vector<std::array<float, 16>>>(
            instanceTransforms);
    auto firstDraw = std::make_shared<DrawBatchContext>();
    auto secondDraw = std::make_shared<DrawBatchContext>();
    auto ordinaryDraw = std::make_shared<DrawBatchContext>();
    firstDraw->vegetationInstanceTransforms = sharedTransforms;
    secondDraw->vegetationInstanceTransforms = sharedTransforms;
    Frame instanceFrame;
    instanceFrame.batchContexts = {firstDraw, secondDraw, ordinaryDraw};
    Expect(PrepareFrameInstanceTransformData(instanceFrame, transformError) &&
               instanceFrame.instanceTransformData.size() == 3 &&
               instanceFrame.instanceTransformRanges.size() == 3 &&
               instanceFrame.instanceTransformRanges[0].offset == 1 &&
               instanceFrame.instanceTransformRanges[0].count == 2 &&
               instanceFrame.instanceTransformRanges[1].offset == 1 &&
               instanceFrame.instanceTransformRanges[1].count == 2 &&
               instanceFrame.instanceTransformRanges[2].offset == 0 &&
               instanceFrame.instanceTransformRanges[2].count == 1 &&
               instanceFrame.instanceTransformData[0][0] == 1.0f &&
               instanceFrame.instanceTransformData[0][5] == 1.0f &&
               instanceFrame.instanceTransformData[0][10] == 1.0f &&
               instanceFrame.instanceTransformData[0][15] == 1.0f,
           "prepare one shared frame stream with identity fallback ranges");

    VegetationSpecies frameSpecies;
    frameSpecies.id = "grass-meadow";
    frameSpecies.lods = {{0, "0.glb", 30, 3, 0.0f},
                         {1, "1.glb", 20, 2, 10.0f},
                         {2, "2.glb", 10, 1, 20.0f}};
    const std::unordered_map<std::string, VegetationSpecies> frameSpeciesMap{
        {frameSpecies.id, frameSpecies}};
    auto vegetationNode = std::make_shared<SceneGeometryNode>("vegetation");
    vegetationNode->SetVegetationSpeciesId(frameSpecies.id);
    auto ordinaryNode = std::make_shared<SceneGeometryNode>("ordinary");
    auto lod0Draw = std::make_shared<DrawBatchContext>();
    auto lod1Draw = std::make_shared<DrawBatchContext>();
    auto lod2Draw = std::make_shared<DrawBatchContext>();
    auto vegetationOrdinaryDraw = std::make_shared<DrawBatchContext>();
    lod0Draw->node = vegetationNode;
    lod0Draw->meshLOD = 0;
    lod1Draw->node = vegetationNode;
    lod1Draw->meshLOD = 1;
    lod2Draw->node = vegetationNode;
    lod2Draw->meshLOD = 2;
    vegetationOrdinaryDraw->node = ordinaryNode;
    Frame vegetationFrame;
    vegetationFrame.scene = std::make_shared<Scene>("vegetation-frame");
    vegetationFrame.batchContexts = {lod0Draw, lod1Draw, lod2Draw,
                                     vegetationOrdinaryDraw};
    const std::vector<VegetationPlacement> framePlacements{
        {1, frameSpecies.id, 5.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1, "near"},
        {2, frameSpecies.id, 15.0f, 0.0f, 0.0f, 1.0f, 0.0f, 2, "mid"},
        {3, frameSpecies.id, 25.0f, 0.0f, 0.0f, 1.0f, 0.0f, 3, "far"}};
    Expect(PrepareVegetationFrameInstanceTransforms(
               vegetationFrame, frameSpeciesMap, framePlacements, 0.0f, 0.0f,
               0.0f, transformError) &&
               PrepareFrameInstanceTransformData(vegetationFrame,
                                                 transformError) &&
               vegetationFrame.instanceTransformRanges.size() == 4 &&
               vegetationFrame.instanceTransformRanges[0].count == 1 &&
               vegetationFrame.instanceTransformRanges[1].count == 1 &&
               vegetationFrame.instanceTransformRanges[2].count == 1 &&
               vegetationFrame.instanceTransformRanges[3].count == 1 &&
               vegetationFrame.instanceTransformData.size() == 4 &&
               vegetationFrame.instanceTransformData[1][12] == 5.0f &&
               vegetationFrame.instanceTransformData[2][12] == 15.0f &&
               vegetationFrame.instanceTransformData[3][12] == 25.0f &&
               SelectDrawBatchMeshLOD(vegetationFrame, *lod0Draw) == 0 &&
               SelectDrawBatchMeshLOD(vegetationFrame, *lod1Draw) == 1 &&
               SelectDrawBatchMeshLOD(vegetationFrame, *lod2Draw) == 2,
           "feed camera-selected placement transforms to their matching LOD batches");

    Expect(PrepareVegetationFrameInstanceTransforms(
               vegetationFrame, frameSpeciesMap, {}, 0.0f, 0.0f, 0.0f,
               transformError) &&
               PrepareFrameInstanceTransformData(vegetationFrame,
                                                 transformError) &&
               vegetationFrame.instanceTransformRanges[0].count == 0 &&
               vegetationFrame.instanceTransformRanges[1].count == 0 &&
               vegetationFrame.instanceTransformRanges[2].count == 0 &&
               vegetationFrame.instanceTransformRanges[3].count == 1,
           "suppress vegetation LOD draws without placements and retain ordinary identity draws");

    auto invalidFrameTransforms = std::make_shared<std::vector<
        std::array<float, 16>>>(1);
    invalidFrameTransforms->front()[0] =
        (std::numeric_limits<float>::quiet_NaN)();
    auto invalidFrameDraw = std::make_shared<DrawBatchContext>();
    invalidFrameDraw->vegetationInstanceTransforms = invalidFrameTransforms;
    const auto previousFrameTransforms = instanceFrame.instanceTransformData;
    const auto previousFrameRanges = instanceFrame.instanceTransformRanges;
    instanceFrame.batchContexts.push_back(invalidFrameDraw);
    Expect(!PrepareFrameInstanceTransformData(instanceFrame, transformError) &&
               !transformError.empty() &&
               instanceFrame.instanceTransformData == previousFrameTransforms &&
               instanceFrame.instanceTransformRanges == previousFrameRanges,
           "reject invalid frame transforms without replacing upload data");

    VegetationStreamingState streaming;
    const std::uint64_t first = streaming.Request("chunk-a");
    const std::uint64_t stale = streaming.Request("chunk-a");
    Expect(first != 0 && stale == first,
           "deduplicate repeated chunk requests");
    Expect(!streaming.Publish("chunk-a", first + 1),
           "reject stale or mismatched chunk publication");
    Expect(streaming.Publish("chunk-a", first),
           "publish a matching ready chunk");
    Expect(streaming.Get("chunk-a").state ==
               VegetationChunkState::kReady,
           "chunk reaches ready state");

    const std::uint64_t second = streaming.Request("chunk-b");
    Expect(streaming.Cancel("chunk-b"),
           "cancel a requested chunk");
    Expect(!streaming.Publish("chunk-b", second),
           "cancelled chunk cannot be published");

    Expect(streaming.PublishFallback("chunk-c",
                                     streaming.Request("chunk-c")),
           "publish fallback for a requested chunk");
    Expect(streaming.Deactivate("chunk-a"),
           "deactivate a resident chunk");
    Expect(streaming.Get("chunk-a").state ==
               VegetationChunkState::kMissing,
           "deactivation removes active chunk state");
}

void TestLoadingVegetationScene() {
    MemoryAssets assets;
    assets.files.emplace("vegetation/grass-meadow/scene.ogex",
                         "valid OGEX text");
    MemorySceneParser parser;
    parser.nextScene = MakeLodScene(3);

    VegetationSpecies species;
    species.id = "grass-meadow";
    species.engineSceneFile = "vegetation/grass-meadow/scene.ogex";
    species.lods = {{0, "0.glb", 300, 100, 0.0f},
                    {1, "1.glb", 200, 50, 25.0f},
                    {2, "2.glb", 100, 20, 60.0f}};
    auto scene = LoadVegetationScene(species, assets, parser);
    Expect(scene != nullptr && parser.lastText == "valid OGEX text",
           "load and parse the scene from its resolved asset path");
    if (scene) {
        const auto geometry = scene->Geometries.at("vegetation");
        Expect(geometry->SelectMeshLOD(24.0f) == 0 &&
                   geometry->SelectMeshLOD(25.0f) == 1 &&
                   geometry->SelectMeshLOD(60.0f) == 2,
               "apply manifest LOD thresholds to the parsed scene geometry");

        Frame frame;
        frame.scene = std::shared_ptr<Scene>(std::move(scene));
        frame.frameContext.camPos = {0.0f, 0.0f, 0.0f, 1.0f};
        DrawBatchContext batch;
        batch.node = std::make_shared<SceneGeometryNode>("vegetation-node");
        batch.node->AddSceneObjectRef("vegetation");
        MatrixTranslation(batch.modelMatrix, 25.0f, 0.0f, 0.0f);
        batch.meshLOD = 1;
        Expect(SelectDrawBatchMeshLOD(frame, batch) == 1,
               "select the frame LOD from transformed node and camera positions");
        frame.frameContext.camPos = {25.0f, 0.0f, 0.0f, 1.0f};
        Expect(SelectDrawBatchMeshLOD(frame, batch) == 0,
               "select LOD0 when camera and node positions coincide");
        MatrixTranslation(batch.modelMatrix, 60.0f, 0.0f, 0.0f);
        frame.frameContext.camPos = {0.0f, 0.0f, 0.0f, 1.0f};
        Expect(SelectDrawBatchMeshLOD(frame, batch) == 2,
               "select LOD2 at its exact camera distance threshold");
    }

    species.lods[1].distance = 0.0f;
    parser.nextScene = MakeLodScene(3);
    Expect(!LoadVegetationScene(species, assets, parser),
           "reject invalid LOD thresholds when attaching them to a scene");
    species.lods[1].distance = 25.0f;

    parser.nextScene = MakeLodScene(2);
    Expect(!LoadVegetationScene(species, assets, parser),
           "reject parsed scenes missing one of the three LOD meshes");

    assets.files.erase(species.engineSceneFile);
    const int parseCount = parser.parseCount;
    Expect(!LoadVegetationScene(species, assets, parser) &&
               parser.parseCount == parseCount,
           "do not parse an unavailable scene asset");
}

void TestAsynchronousChunkLoading() {
    std::atomic<int> loadCount{0};
    VegetationStreamingWorker worker(
        [&loadCount](const std::string& chunkId,
                     std::vector<VegetationPlacement>& placements,
                     std::string&) {
            ++loadCount;
            placements.push_back(
                VegetationPlacement{1, "grass-meadow", 1.0f, 0.0f, 0.0f,
                                    1.0f, 0.0f, 17, chunkId});
            return true;
        });

    const auto generation = worker.Request("async-chunk");
    Expect(generation != 0, "queue asynchronous chunk loading");
    Expect(worker.Request("async-chunk") == generation,
           "deduplicate in-flight asynchronous chunk loading");

    const auto completed = worker.WaitForCompleted(std::chrono::seconds(5));
    Expect(completed.size() == 1,
           "receive one asynchronous chunk load result");
    if (!completed.empty()) {
        Expect(completed[0].loaded && completed[0].placements.size() == 1,
               "return CPU placements from the background loader");
        Expect(completed[0].chunkId == "async-chunk",
               "retain the completed chunk identity");
    }
    Expect(loadCount == 1, "run one loader call for a deduplicated request");
    Expect(worker.Get("async-chunk").state == VegetationChunkState::kReady,
           "publish a completed chunk on the calling thread");
    Scene streamedScene("streamed-vegetation");
    VegetationSpecies streamedSpecies;
    streamedSpecies.id = "grass-meadow";
    streamedScene.vegetationSpecies.emplace(streamedSpecies.id,
                                            streamedSpecies);
    std::string publishError;
    const std::vector<VegetationPlacement> basePlacements{
        {99, streamedSpecies.id, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 99,
         "prototype"}};
    Expect(streamedScene.ReplaceVegetationPlacements(basePlacements,
                                                     publishError),
           "seed the scene with a separate resident chunk");
    if (!completed.empty()) {
        Expect(PublishVegetationChunkToScene(streamedScene, completed[0],
                                             worker,
                                             publishError) &&
                   streamedScene.GetVegetationPlacements().size() == 2,
               "publish a completed chunk into scene placements");
        const auto publishedPlacements =
            streamedScene.GetVegetationPlacements();
        auto invalidChunk = completed[0];
        invalidChunk.placements[0].chunkId = "other-chunk";
        Expect(!PublishVegetationChunkToScene(streamedScene, invalidChunk,
                                              worker,
                                              publishError) &&
                   !publishError.empty() &&
                   streamedScene.GetVegetationPlacements() ==
                       publishedPlacements,
               "reject mismatched chunk results without replacing live placements");
        Expect(worker.Deactivate("async-chunk") &&
                   !PublishVegetationChunkToScene(streamedScene, completed[0],
                                                  worker, publishError) &&
                   !publishError.empty() &&
                   streamedScene.GetVegetationPlacements() ==
                       publishedPlacements,
               "reject a completed result after its chunk was deactivated");
        Expect(RemoveVegetationChunkFromScene(streamedScene, "async-chunk",
                                              publishError) &&
                   streamedScene.GetVegetationPlacements() == basePlacements,
               "deactivate a streamed chunk without changing other placements");
    }

    VegetationStreamingWorker failing(
        [](const std::string&, std::vector<VegetationPlacement>&,
           std::string& error) {
            error = "asset file is unavailable";
            return false;
        });
    failing.Request("missing-chunk");
    const auto failed = failing.WaitForCompleted(std::chrono::seconds(5));
    Expect(failed.size() == 1 && !failed[0].loaded &&
               failed[0].error == "asset file is unavailable",
           "surface asynchronous chunk load errors");
    Expect(failing.Get("missing-chunk").state ==
               VegetationChunkState::kFallback,
           "retain fallback state after an asynchronous load failure");
    const auto beforeFailedPublish = streamedScene.GetVegetationPlacements();
    if (!failed.empty()) {
        Expect(!PublishVegetationChunkToScene(streamedScene, failed[0],
                                              failing, publishError) &&
                   publishError == "asset file is unavailable" &&
                   streamedScene.GetVegetationPlacements() ==
                       beforeFailedPublish,
               "preserve live placements when a chunk load falls back");
    }

    std::mutex gateMutex;
    std::condition_variable gate;
    bool loaderStarted = false;
    bool releaseLoader = false;
    VegetationStreamingWorker cancellable(
        [&gate, &gateMutex, &loaderStarted, &releaseLoader](
            const std::string& chunkId,
            std::vector<VegetationPlacement>& placements, std::string&) {
            std::unique_lock lock(gateMutex);
            loaderStarted = true;
            gate.notify_all();
            gate.wait(lock, [&releaseLoader] { return releaseLoader; });
            placements.push_back(
                VegetationPlacement{2, "grass-meadow", 2.0f, 0.0f, 0.0f,
                                    1.0f, 0.0f, 18, chunkId});
            return true;
        });
    const auto staleGeneration = cancellable.Request("cancelled-chunk");
    {
        std::unique_lock lock(gateMutex);
        gate.wait_for(lock, std::chrono::seconds(5),
                      [&loaderStarted] { return loaderStarted; });
    }
    Expect(cancellable.Cancel("cancelled-chunk"),
           "cancel an in-flight asynchronous load");
    {
        std::lock_guard lock(gateMutex);
        releaseLoader = true;
    }
    gate.notify_all();

    const auto stale = cancellable.WaitForCompleted(std::chrono::seconds(5));
    Expect(stale.empty(), "discard a completed result after cancellation");
    Expect(cancellable.Get("cancelled-chunk").state ==
               VegetationChunkState::kMissing,
           "leave a cancelled chunk unpublished");
    Expect(staleGeneration != 0, "assign a generation to cancellable work");
}

}  // namespace

int main() {
    TestSceneManagerIntegration();
    TestCatalogAndLod();
    TestLoadingCatalogFromAssets();
    TestLoadingVegetationScene();
    TestInstancingAndStreaming();
    TestAsynchronousChunkLoading();
    return failures == 0 ? 0 : 1;
}
