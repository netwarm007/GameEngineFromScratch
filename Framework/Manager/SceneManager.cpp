#include "SceneManager.hpp"

#include <cstdlib>
#include <iostream>
#include <utility>

#include "InteriorCubemap.hpp"
#include "VegetationCatalog.hpp"
#include "VegetationSceneLoader.hpp"

using namespace My;
using namespace std;

namespace {
template <typename Map>
bool HasKeyCollision(const Map& existing, const Map& additional) {
    for (const auto& [key, value] : additional) {
        (void)value;
        if (existing.find(key) != existing.end()) {
            return true;
        }
    }
    return false;
}

bool CanMerge(const Scene& existing, const Scene& additional) {
    return !HasKeyCollision(existing.Cameras, additional.Cameras) &&
           !HasKeyCollision(existing.Lights, additional.Lights) &&
           !HasKeyCollision(existing.Materials, additional.Materials) &&
           !HasKeyCollision(existing.Geometries, additional.Geometries) &&
           !HasKeyCollision(existing.BoneNodes, additional.BoneNodes) &&
           !HasKeyCollision(existing.LUT_Name_GeometryNode,
                            additional.LUT_Name_GeometryNode);
}

template <typename Map>
void MergeMap(Map& destination, Map& source) {
    destination.merge(source);
}
}  // namespace

SceneManager::~SceneManager() = default;

int SceneManager::Initialize() {
    int result = 0;

    return result;
}

void SceneManager::Finalize() {}

void SceneManager::Tick() {}

int SceneManager::LoadScene(const char* scene_file_name) {
    if (!scene_file_name || !*scene_file_name) {
        cerr << "[SceneManager] Scene filename is empty" << endl;
        return -1;
    }

    string scene_text =
        m_Assets.SyncOpenAndReadTextFileToString(scene_file_name);

    if (scene_text.empty()) {
        cerr << "[SceneManager] Scene data is empty or unavailable: "
             << scene_file_name << endl;
        return -1;
    }

    auto scene = m_Parser.Parse(scene_text);
    if (!scene) {
        cerr << "[SceneManager] Scene parse failed: " << scene_file_name << endl;
        return -1;
    }

    if (const char* interior = std::getenv("GEFS_INTERIOR_CUBEMAP");
        interior && *interior) {
        string roomType;
        string buildingInstance;
        if (!ParseInteriorCubemapKey(interior, roomType, buildingInstance) ||
            !scene->SetActiveInteriorCubemap(roomType, buildingInstance)) {
            cerr << "[SceneManager] Invalid GEFS_INTERIOR_CUBEMAP: " << interior
                 << endl;
            return -1;
        }
        cout << "[SceneManager] Active interior cubemap: "
             << scene->ActiveInteriorCubemap << endl;
        if (const char* source = std::getenv("GEFS_INTERIOR_CUBEMAP_SOURCE");
            source && *source) {
            const char* extension = std::getenv("GEFS_INTERIOR_CUBEMAP_EXT");
            scene->RegisterInteriorCubemapSource(
                roomType, buildingInstance, source,
                extension && *extension ? extension : "dds");
        }
    }

    if (!m_Resources.Load(*scene)) {
        cerr << "[SceneManager] Scene resource loading failed: "
             << scene_file_name << endl;
        return -1;
    }

    m_pScene = std::move(scene);
    ++m_nSceneRevision;
    return 0;
}

int SceneManager::LoadVegetationSpecies(const char* catalog_file_name,
                                        const char* species_id) {
    if (!m_pScene || !m_pScene->SceneGraph) {
        cerr << "[SceneManager] Cannot append vegetation without a loaded scene"
             << endl;
        return -1;
    }
    if (!catalog_file_name || !*catalog_file_name || !species_id ||
        !*species_id) {
        cerr << "[SceneManager] Vegetation catalog and species ID are required"
             << endl;
        return -1;
    }

    VegetationCatalog catalog;
    if (!catalog.LoadFromAssets(m_Assets, catalog_file_name)) {
        cerr << "[SceneManager] Vegetation catalog loading failed: "
             << catalog_file_name << endl;
        return -1;
    }
    const VegetationSpecies* species = catalog.Find(species_id);
    if (!species) {
        cerr << "[SceneManager] Vegetation species not found: " << species_id
             << endl;
        return -1;
    }
    if (m_pScene->vegetationSpecies.find(species->id) !=
        m_pScene->vegetationSpecies.end()) {
        cerr << "[SceneManager] Vegetation species is already loaded: "
             << species->id << endl;
        return -1;
    }

    auto vegetation = My::LoadVegetationScene(*species, m_Assets, m_Parser);
    if (!vegetation || !vegetation->SceneGraph) {
        cerr << "[SceneManager] Vegetation scene loading failed: "
             << species->id << endl;
        return -1;
    }
    for (const auto& [key, weakNode] : vegetation->GeometryNodes) {
        (void)key;
        if (const auto node = weakNode.lock()) {
            node->SetVegetationSpeciesId(species->id);
        }
    }

    if (!CanMerge(*m_pScene, *vegetation)) {
        cerr << "[SceneManager] Vegetation scene contains colliding object "
                "keys: "
             << species->id << endl;
        return -1;
    }

    // Scene-global background and terrain remain owned by the active scene.
    vegetation->SkyBox.reset();
    vegetation->Terrain.reset();
    if (!m_Resources.Load(*vegetation)) {
        cerr << "[SceneManager] Vegetation resource loading failed: "
             << species->id << endl;
        return -1;
    }

    const auto [speciesEntry, inserted] =
        m_pScene->vegetationSpecies.emplace(species->id, *species);
    if (!inserted) {
        cerr << "[SceneManager] Vegetation species is already loaded: "
             << species->id << endl;
        return -1;
    }
    auto placements = m_pScene->GetVegetationPlacements();
    placements.push_back(VegetationPlacement{
        species->seed, species->id, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f,
        species->seed, "prototype"});
    std::string placementError;
    if (!m_pScene->ReplaceVegetationPlacements(std::move(placements),
                                                placementError)) {
        m_pScene->vegetationSpecies.erase(speciesEntry);
        cerr << "[SceneManager] Default vegetation placement failed: "
             << placementError << endl;
        return -1;
    }
    MergeMap(m_pScene->Cameras, vegetation->Cameras);
    MergeMap(m_pScene->Lights, vegetation->Lights);
    MergeMap(m_pScene->Materials, vegetation->Materials);
    MergeMap(m_pScene->Geometries, vegetation->Geometries);
    MergeMap(m_pScene->CameraNodes, vegetation->CameraNodes);
    MergeMap(m_pScene->LightNodes, vegetation->LightNodes);
    MergeMap(m_pScene->GeometryNodes, vegetation->GeometryNodes);
    MergeMap(m_pScene->BoneNodes, vegetation->BoneNodes);
    MergeMap(m_pScene->LUT_Name_GeometryNode,
             vegetation->LUT_Name_GeometryNode);
    m_pScene->AnimatableNodes.insert(m_pScene->AnimatableNodes.end(),
                                     vegetation->AnimatableNodes.begin(),
                                     vegetation->AnimatableNodes.end());
    m_pScene->SceneGraph->AppendChild(std::move(vegetation->SceneGraph));

    ++m_nSceneRevision;
    return 0;
}

void SceneManager::ResetScene() { m_nSceneRevision++; }

const std::shared_ptr<Scene> SceneManager::GetSceneForRendering() const {
    // TODO: we should perform CPU scene crop at here
    return m_pScene;
}

const std::shared_ptr<Scene> SceneManager::GetSceneForPhysicalSimulation()
    const {
    // TODO: we should perform CPU scene crop at here
    return m_pScene;
}

weak_ptr<BaseSceneNode> SceneManager::GetRootNode() const {
    return m_pScene->SceneGraph;
}

weak_ptr<SceneGeometryNode> SceneManager::GetSceneGeometryNode(
    const string& name) const {
    auto it = m_pScene->LUT_Name_GeometryNode.find(name);
    if (it != m_pScene->LUT_Name_GeometryNode.end()) {
        return it->second;
    }

    return weak_ptr<SceneGeometryNode>();
}

weak_ptr<SceneObjectGeometry> SceneManager::GetSceneGeometryObject(
    const string& key) const {
    return m_pScene->Geometries.find(key)->second;
}
