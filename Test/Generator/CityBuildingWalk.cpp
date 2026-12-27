#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <numbers>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include "BuildingMaterials.hpp"
#include "BuildingStream.hpp"
#include "BuildingVisibility.hpp"
#include "InteriorMapVisibility.hpp"
#include "Bullet/BulletPhysicsManager.hpp"
#include "ISceneManager.hpp"

using namespace My;
using namespace std::chrono_literals;

namespace {
using Point = BuildingStream::Point;

class EmptyScenes final : public ISceneManager {
   public:
    int Initialize() override { return 0; }
    void Finalize() override {}
    void Tick() override {}
    int LoadScene(const char*) override { return -1; }
    uint64_t GetSceneRevision() const override { return 0; }
    const std::shared_ptr<Scene> GetSceneForRendering() const override { return {}; }
    const std::shared_ptr<Scene> GetSceneForPhysicalSimulation() const override { return {}; }
    void ResetScene() override {}
    std::weak_ptr<BaseSceneNode> GetRootNode() const override { return {}; }
    std::weak_ptr<SceneGeometryNode> GetSceneGeometryNode(const std::string&) const override {
        return {};
    }
    std::weak_ptr<SceneObjectGeometry> GetSceneGeometryObject(const std::string&) const override {
        return {};
    }
};

class WalkPhysics final : public BulletPhysicsManager {
   public:
    explicit WalkPhysics(ISceneManager& scenes) : BulletPhysicsManager(scenes) {
        if (Initialize() != 0) throw std::runtime_error("Cannot initialize Bullet");
    }
    ~WalkPhysics() override { Finalize(); }

    bool Supported(const Point& point) const {
        const auto [x, y, z] = point;
        const btVector3 start(x, y, z + .04), end(x, y, z - .24);
        btCollisionWorld::ClosestRayResultCallback hit(start, end);
        m_btDynamicsWorld->rayTest(start, end, hit);
        return hit.hasHit() && hit.m_hitNormalWorld.z() > .95;
    }

    std::optional<double> CeilingZ(const Point& point, double limit) const {
        const auto [x, y, z] = point;
        const btVector3 start(x, y, z + 2.4), end(x, y, limit);
        btCollisionWorld::ClosestRayResultCallback hit(start, end);
        m_btDynamicsWorld->rayTest(start, end, hit);
        if (!hit.hasHit() || hit.m_hitNormalWorld.z() >= -.95) return std::nullopt;
        return hit.m_hitPointWorld.z();
    }

    bool Clear(const Point& from, const Point& to, double radius = .11) const {
        constexpr double totalHeight = 1.65;
        const btCapsuleShapeZ capsule(radius, totalHeight - 2 * radius);
        const auto transform = [](const Point& p) {
            return btTransform(btQuaternion::getIdentity(),
                               btVector3(p[0], p[1], p[2] + totalHeight / 2 + .04));
        };
        const auto a = transform(from), b = transform(to);
        btCollisionWorld::ClosestConvexResultCallback hit(a.getOrigin(), b.getOrigin());
        m_btDynamicsWorld->convexSweepTest(&capsule, a, b, hit);
        return !hit.hasHit();
    }

    int BodyCount() const { return m_btDynamicsWorld->getNumCollisionObjects(); }
};

[[noreturn]] void Fail(const std::string& message, const Point& p) {
    throw std::runtime_error(message + " at " + std::to_string(p[0]) + "," +
                             std::to_string(p[1]) + "," + std::to_string(p[2]));
}

void WaitForPosition(BuildingStream& stream, const Point& point) {
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (!stream.Update(point)) {
        if (std::chrono::steady_clock::now() >= deadline) {
            Fail("position failed to stream", point);
        }
        std::this_thread::sleep_for(1ms);
    }
}

std::vector<double> ReadEntries(const std::filesystem::path& manifest) {
    std::ifstream input(manifest);
    std::string tag;
    int version;
    if (!(input >> tag >> version) || tag != "GEFS_BUILDING") {
        throw std::runtime_error("Missing building manifest header");
    }
    while (input >> tag && tag != "entries") {}
    int count = 3;
    if (version >= 2 && (!(input >> count) || count < 1 || count > 16))
        throw std::runtime_error("Invalid street entry count");
    std::vector<double> entries(count);
    for (auto& entry : entries)
        if (!(input >> entry)) throw std::runtime_error("Missing street entries");
    return entries;
}

void CheckProxyShell(const std::filesystem::path& directory, const BuildingStream& stream) {
    const auto* shell = stream.GetChunkScene("shell");
    if (!shell) throw std::runtime_error("Shell chunk is not resident");
    size_t proxy = 0, lights = 0;
    for (const auto& [key, weak] : shell->GeometryNodes) {
        const auto node = weak.lock();
        if (!node || !node->GetName().starts_with("node_proxy_")) continue;
        if (node->HasSimulationTransform())
            throw std::runtime_error("Interior proxy mesh has a physics body");
        ++proxy;
    }
    for (const auto& [key, unused] : shell->Lights) {
        if (key.find("proxy_") != std::string::npos) ++lights;
    }
    const bool expectsProxy = std::filesystem::exists(directory / "interior_proxy.json");
    if (expectsProxy && (!proxy || !lights))
        throw std::runtime_error("Interior proxy geometry or lights missing from shell");
}

void CheckInteriorMap(const std::filesystem::path& directory) {
    EmptyScenes scenes;
    WalkPhysics physics(scenes);
    BuildingStream stream(directory / "building.stream", physics);
    const double x = stream.PreferredStreetEntryX();
    WaitForPosition(stream, {x, -1.0, 0});
    const bool expectsMap = std::filesystem::exists(directory / "interior_map.json");
    const auto* shell = stream.GetChunkScene("shell");
    if (!shell) throw std::runtime_error("Shell chunk is not resident");
    size_t mappedNodes = 0;
    std::unordered_set<std::string> mappedMaterials, missingAtlases;
    {
    BuildingMaterials materials(directory);
    for (const auto& [key, weak] : shell->GeometryNodes) {
        const auto node = weak.lock();
        if (!node || !node->GetName().starts_with("node_interior_map_")) continue;
        ++mappedNodes;
        if (node->HasSimulationTransform())
            throw std::runtime_error("Interior-map portal mesh has a physics body");
        const auto geometry = shell->GetGeometry(node->GetSceneObjectRef());
        if (!geometry || geometry->CollisionType() ==
                SceneObjectCollisionType::kSceneObjectCollisionTypeBvhMesh)
            throw std::runtime_error("Interior-map portal mesh has collision data");
        const auto material = shell->GetMaterial(node->GetMaterialRef(0));
        if (!material || !material->GetName().starts_with("interior_map_"))
            throw std::runtime_error("Interior-map portal material is missing");
        materials.Prepare(*material);
        const auto* info = materials.FindInteriorMap(material->GetName());
        if (!info || !(info->boxMin[0] < info->boxMax[0] && info->boxMin[1] < info->boxMax[1] &&
                       info->boxMin[2] < info->boxMax[2]))
            throw std::runtime_error("Interior-map room box metadata is invalid");
        if (info->floor < 0 || info->floor >= 32)
            throw std::runtime_error("Interior-map floor metadata is invalid");
        if (std::abs(info->halfTexelInset - 0.5f / 256.f) > 1e-6f)
            throw std::runtime_error("Interior-map atlas half-texel inset is invalid");
        if (!materials.HasInteriorMap(material->GetName()))
            missingAtlases.insert(material->GetName());
        else
            mappedMaterials.insert(material->GetName());
    }
    }
    const uint32_t allFloors = InteriorMapAllFloorMask(2);
    if (InteriorMapVisibleFloorMask(allFloors, 0) != 3 ||
        InteriorMapVisibleFloorMask(allFloors, 1) != 2 ||
        InteriorMapVisibleFloorMask(allFloors, 2) != 1 ||
        InteriorMapVisibleFloorMask(allFloors, 3) != 0)
        throw std::runtime_error("Interior-map per-floor visibility mask is invalid");
    const uint32_t fourFloors = InteriorMapAllFloorMask(4);
    if (fourFloors != 0xfu || InteriorMapAllFloorMask(0) != 0 ||
        InteriorMapAllFloorMask(32) != 0xffffffffu ||
        InteriorMapVisibleFloorMask(fourFloors, 0) != 0xfu ||
        InteriorMapVisibleFloorMask(fourFloors, 1) != 0xeu ||
        InteriorMapVisibleFloorMask(fourFloors, 2) != 0xdu ||
        InteriorMapVisibleFloorMask(fourFloors, 3) != 0xcu ||
        InteriorMapVisibleFloorMask(fourFloors, 6) != 0x9u ||
        InteriorMapVisibleFloorMask(fourFloors, 12) != 0x3u ||
        InteriorMapVisibleFloorMask(fourFloors, 15) != 0)
        throw std::runtime_error("Interior-map four-floor visibility mask is invalid");
    if (expectsMap && (!mappedNodes || !std::filesystem::exists(directory / "interior_map.txt")))
        throw std::runtime_error("Interior-map package has no portal geometry or atlas metadata");
    if (!expectsMap && (mappedNodes || std::filesystem::exists(directory / "interior_map.txt")))
        throw std::runtime_error("Default package unexpectedly contains interior-map data");
    std::cout << "interior_map nodes=" << mappedNodes << " materials=" << mappedMaterials.size()
              << " default=" << (expectsMap ? 0 : 1) << " shell_only=1"
              << " missing_atlas=" << missingAtlases.size() << '\n';
}

void CheckInteriorMapLazy(const std::filesystem::path& directory) {
    EmptyScenes scenes;
    WalkPhysics physics(scenes);
    BuildingStream stream(directory / "building.stream", physics);
    const double x = stream.PreferredStreetEntryX();
    WaitForPosition(stream, {x, -1.0, 0});
    const auto* shell = stream.GetChunkScene("shell");
    if (!shell) throw std::runtime_error("Shell chunk is not resident");
    BuildingMaterials materials(directory);
    std::map<std::string, std::shared_ptr<SceneObjectMaterial>> portalMaterials;
    size_t portalNodes = 0, nonPortalMaterials = 0;
    for (const auto& [key, material] : shell->Materials) {
        if (material->GetName().starts_with("interior_map_"))
            portalMaterials.emplace(material->GetName(), material);
        else
            ++nonPortalMaterials;
    }
    for (const auto& [key, weak] : shell->GeometryNodes) {
        const auto node = weak.lock();
        if (!node || !node->GetName().starts_with("node_interior_map_")) continue;
        ++portalNodes;
        const auto material = shell->Materials.find(node->GetMaterialRef(0));
        if (material == shell->Materials.end() ||
            !material->second->GetName().starts_with("interior_map_"))
            throw std::runtime_error("Interior-map portal material is missing");
        portalMaterials.try_emplace(material->second->GetName(), material->second);
    }
    const bool expectsMap = std::filesystem::exists(directory / "interior_map.json");
    // The disabled/default path mirrors AddChunk: only non-portal materials are
    // prepared, so no atlas is opened, decoded or retained.
    for (const auto& [key, material] : shell->Materials) materials.PrepareChunkMaterial(*material);
    if (materials.LoadedInteriorMapCount() || materials.InteriorMapReadCount())
        throw std::runtime_error("Disabled mapping read or loaded an interior-map atlas");
    for (const auto& [key, material] : shell->Materials) {
        if (material->GetName().starts_with("interior_map_")) {
            if (materials.HasInteriorMap(material->GetName()) ||
                material->GetInteriorMap().ValueMap || material->GetBaseColor().ValueMap)
                throw std::runtime_error("Disabled mapping prepared an interior-map material");
        } else if (!material->GetBaseColor().ValueMap || !material->GetNormal().ValueMap ||
                   !material->GetMetallic().ValueMap) {
            throw std::runtime_error("Chunk material preparation changed for non-portal materials");
        }
    }
    if (!expectsMap) {
        if (!portalMaterials.empty() || portalNodes)
            throw std::runtime_error("Default package unexpectedly contains interior-map data");
        if (!shell->Materials.empty() &&
            materials.PrepareInteriorMap(*shell->Materials.begin()->second, 3))
            throw std::runtime_error("Non-interior material reported an interior map");
        if (materials.LoadedInteriorMapCount() || materials.InteriorMapReadCount())
            throw std::runtime_error("Default package read interior-map atlases");
        std::cout << "interior_map_lazy default=1 portal_nodes=0 materials=0"
                  << " non_portal=" << nonPortalMaterials
                  << " loaded=0 reads=0 missing_atlas=0 reload_ok=1\n";
        return;
    }
    if (!portalNodes || portalMaterials.empty())
        throw std::runtime_error("Interior-map package has no portal materials");
    // A hidden floor mask must not read atlases either.
    for (const auto& [name, material] : portalMaterials) {
        if (materials.PrepareInteriorMap(*material, 0))
            throw std::runtime_error("Hidden mask enabled an interior-map portal");
    }
    if (materials.LoadedInteriorMapCount() || materials.InteriorMapReadCount())
        throw std::runtime_error("Hidden floor mask read an interior-map atlas");
    std::map<int, size_t> byFloor;
    uint32_t floorMask = 0;
    for (const auto& [name, material] : portalMaterials) {
        const auto* info = materials.FindInteriorMap(name);
        if (!info || info->floor < 0 || info->floor >= 32)
            throw std::runtime_error("Interior-map metadata is invalid");
        ++byFloor[info->floor];
        floorMask |= uint32_t{1} << info->floor;
    }
    if (!floorMask) throw std::runtime_error("Interior-map metadata has no floors");
    const uint32_t firstFloor = floorMask & (~floorMask + 1u);
    size_t expectedLoaded = 0, expectedReads = 0;
    for (const auto& [name, material] : portalMaterials) {
        const auto* info = materials.FindInteriorMap(name);
        const bool visible = (firstFloor & (uint32_t{1} << info->floor)) != 0;
        const bool loaded = materials.PrepareInteriorMap(*material, firstFloor);
        if (visible) {
            ++expectedReads;
            if (loaded) ++expectedLoaded;
        } else if (loaded) {
            throw std::runtime_error("Floor mask loaded a hidden floor atlas");
        }
    }
    if (materials.LoadedInteriorMapCount() != expectedLoaded ||
        materials.InteriorMapReadCount() != expectedReads)
        throw std::runtime_error("Floor-visible interior-map loading count mismatch");
    // Enabling every visible floor loads the remaining atlases; missing atlases
    // fail closed (portal hidden) without aborting or retaining a texture.
    size_t totalLoaded = 0, totalMissing = 0;
    for (const auto& [name, material] : portalMaterials) {
        const bool loaded = materials.PrepareInteriorMap(*material, floorMask);
        if (loaded) {
            ++totalLoaded;
            const auto texture = material->GetInteriorMap().ValueMap;
            const auto image = texture ? texture->GetTextureImage() : nullptr;
            if (!image || image->Width != 768 || image->Height != 512 ||
                image->Width / 3 != image->Height / 2)
                throw std::runtime_error("Interior-map atlas texture or dimensions are wrong");
        } else {
            ++totalMissing;
            if (materials.HasInteriorMap(name) || material->GetInteriorMap().ValueMap)
                throw std::runtime_error("Missing interior-map atlas left a partial texture");
        }
    }
    const size_t allReads = materials.InteriorMapReadCount();
    if (totalLoaded + totalMissing != portalMaterials.size() ||
        materials.LoadedInteriorMapCount() != totalLoaded ||
        allReads != portalMaterials.size())
        throw std::runtime_error("Enabled interior-map loading count mismatch");
    // Disable, hide and re-enable: state transitions must not re-read atlases
    // and re-enabled portals must recover exactly the loaded set.
    for (const auto& [name, material] : portalMaterials) {
        if (materials.PrepareInteriorMap(*material, 0))
            throw std::runtime_error("Disabling mapping kept an interior-map portal enabled");
    }
    for (const auto& [name, material] : portalMaterials) {
        const bool shouldLoad = materials.HasInteriorMap(name);
        if (materials.PrepareInteriorMap(*material, floorMask) != shouldLoad)
            throw std::runtime_error("Re-enabling mapping did not restore the loaded portals");
    }
    if (materials.InteriorMapReadCount() != allReads ||
        materials.LoadedInteriorMapCount() != totalLoaded)
        throw std::runtime_error("Re-enabling mapping re-read an interior-map atlas");
    std::cout << "interior_map_lazy default=0 portal_nodes=" << portalNodes
              << " materials=" << portalMaterials.size()
              << " floor0=" << byFloor[0]
              << " loaded=" << totalLoaded << " reads=" << allReads
              << " missing_atlas=" << totalMissing << " reload_ok=1\n";
}

void CheckResidentialFloors(const std::filesystem::path& directory) {
    std::ifstream input(directory / "walks.txt");
    if (!input) throw std::runtime_error("Missing walks.txt");
    std::map<std::string, std::vector<Point>> routes;
    std::string name;
    while (input >> name) {
        size_t count = 0;
        if (!(input >> count) || count < 2) throw std::runtime_error("Invalid route " + name);
        std::vector<Point> route(count);
        for (auto& point : route) {
            if (!(input >> point[0] >> point[1] >> point[2]))
                throw std::runtime_error("Truncated route " + name);
        }
        routes.emplace(name, std::move(route));
    }
    const std::string routeName = routes.contains("walkup_flat3_1") ? "walkup_flat3_1"
                                                                   : "all_stairs_and_homes";
    const auto points = routes.find(routeName);
    if (points == routes.end()) throw std::runtime_error("Missing residential route " + routeName);
    EmptyScenes scenes;
    WalkPhysics physics(scenes);
    BuildingStream stream(directory / "building.stream", physics);
    const auto checkLevel = [&](int level) {
        if (level == 0) {
            if (!stream.Resident("floor0") || !stream.Resident("floor1") ||
                stream.Resident("floor2") || stream.Resident("floor3"))
                throw std::runtime_error("Residential floor0 residency is wrong");
        } else if (level == 1) {
            if (stream.Resident("floor0") || !stream.Resident("floor1") ||
                !stream.Resident("floor2") || stream.Resident("floor3"))
                throw std::runtime_error("Residential floor1 residency is wrong");
        } else if (level == 2) {
            if (stream.Resident("floor0") || stream.Resident("floor1") ||
                !stream.Resident("floor2") || !stream.Resident("floor3"))
                throw std::runtime_error("Residential floor2 residency is wrong");
        } else if (level == 3) {
            if (stream.Resident("floor0") || stream.Resident("floor1") ||
                stream.Resident("floor2") || !stream.Resident("floor3"))
                throw std::runtime_error("Residential floor3 residency is wrong");
        }
    };
    WaitForPosition(stream, points->second.front());
    if (stream.Level() != -1) throw std::runtime_error("Residential route did not start outside");
    int lastLevel = stream.Level();
    int maxLevel = lastLevel;
    size_t transitions = 0;
    const auto advance = [&](const Point& from, const Point& to) {
        const auto distance = std::sqrt((to[0] - from[0]) * (to[0] - from[0]) +
                                        (to[1] - from[1]) * (to[1] - from[1]) +
                                        (to[2] - from[2]) * (to[2] - from[2]));
        const auto steps = std::max(1, static_cast<int>(std::ceil(distance / .15)));
        for (int step = 1; step <= steps; ++step) {
            const double t = static_cast<double>(step) / steps;
            WaitForPosition(stream, {std::lerp(from[0], to[0], t),
                                     std::lerp(from[1], to[1], t),
                                     std::lerp(from[2], to[2], t)});
            const int level = stream.Level();
            if (level != lastLevel) {
                ++transitions;
                lastLevel = level;
                maxLevel = std::max(maxLevel, level);
            }
            if (level >= 0) {
                if (!stream.Resident("floor" + std::to_string(level)) ||
                    (level + 1 < 4 && !stream.Resident("floor" + std::to_string(level + 1))))
                    throw std::runtime_error("Residential floor stream lost the active floor");
            }
        }
    };
    for (size_t i = 1; i < points->second.size(); ++i) {
        const auto& point = points->second[i];
        advance(points->second[i - 1], point);
        const int level = stream.Level();
        const bool stairZone = point[0] >= 7.75 && point[0] <= 9.55 &&
                               point[1] >= 7.6 && point[1] <= 14.15;
        if (level >= 0 && !stairZone) checkLevel(level);
    }
    if (maxLevel != 3 || lastLevel != -1 || transitions < 7)
        throw std::runtime_error("Residential route did not traverse floors 0-3 and return");
    std::cout << "residential_floors route=" << routeName << " max_level=" << maxLevel
              << " returned=" << lastLevel << " transitions=" << transitions << '\n';
}

size_t InteriorMapNodeCount(BuildingStream& stream);

void CheckResidentialInstances(const std::filesystem::path& directory) {
    EmptyScenes scenes;
    WalkPhysics physics(scenes);
    {
        BuildingStream first(directory / "building.stream", physics);
        BuildingStream second(directory / "building.stream", physics, 0ms,
                              {{40, 25, 4}, std::numbers::pi_v<float> / 2});
        const auto place = [](const Point& p) -> Point { return {40 - p[1], 25 + p[0], 4 + p[2]}; };
        const auto x = first.PreferredStreetEntryX();
        const Point outside{x, -.8, 0}, inside{x, .2, 0};
        WaitForPosition(first, outside);
        WaitForPosition(second, place(outside));
        const auto firstPortals = InteriorMapNodeCount(first);
        if (firstPortals != InteriorMapNodeCount(second) ||
            !std::filesystem::exists(directory / "interior_map.txt") || !firstPortals)
            Fail("residential interior-map portals differ between rotated instances", outside);
        if (first.DoorOpenness("residential_entrance") !=
            second.DoorOpenness("residential_entrance"))
            Fail("residential door state differs between instances", outside);
        const auto initial = first.DoorOpenness("residential_entrance");
        if (!second.ToggleDoor("residential_entrance"))
            Fail("cannot toggle placed residential entrance", outside);
        second.TickDoors(1);
        if (first.DoorOpenness("residential_entrance") != initial ||
            second.DoorOpenness("residential_entrance") == initial)
            Fail("placed residential door affected another instance", outside);
        WaitForPosition(second, place(inside));
        if (second.Level() != 0 || !second.Resident("floor0") || first.Resident("floor0"))
            Fail("placed residential floor residency is not independent", inside);
        WaitForPosition(second, place({x, -.2, 0}));
        WaitForPosition(second, place(outside));
        if (second.Resident("floor0") || second.Resident("floor1"))
            Fail("placed residential floor remained resident", outside);
    }
    if (physics.BodyCount() != 0) throw std::runtime_error("Residential instances left bodies");
}

void CheckInteriorProxy(const std::filesystem::path& directory) {
    EmptyScenes scenes;
    WalkPhysics physics(scenes);
    BuildingStream stream(directory / "building.stream", physics);
    const double x = stream.PreferredStreetEntryX();
    WaitForPosition(stream, {x, -1.0, 0});
    CheckProxyShell(directory, stream);
    const auto* shell = stream.GetChunkScene("shell");
    size_t proxy = 0;
    for (const auto& [key, weak] : shell->GeometryNodes) {
        if (const auto node = weak.lock(); node && node->GetName().starts_with("node_proxy_")) ++proxy;
    }
    if (!proxy) throw std::runtime_error("Package has no interior proxy nodes");
    const std::string door = stream.DoorOpenness("library_entry") ? "library_entry" : "market_entry";
    const auto shellBodies = physics.BodyCount();
    if (stream.DoorOpenness(door) != 0 && stream.DoorOpenness(door) != 1)
        throw std::runtime_error("Missing public-hall street door");
    if (stream.DoorOpenness(door) == 1) {
        if (!stream.ToggleDoor(door, Point{x, -1.0, 0})) throw std::runtime_error("Cannot close street door");
        stream.TickDoors(1);
        const auto deadline = std::chrono::steady_clock::now() + 10s;
        while (!stream.Update({x, -1.0, 0}) || stream.ResidentCount() != 1) {
            if (std::chrono::steady_clock::now() >= deadline)
                throw std::runtime_error("Interior did not unload with closed street door");
            std::this_thread::sleep_for(1ms);
        }
    }
    if (stream.ResidentCount() != 1 || !stream.Resident("shell") ||
        physics.BodyCount() != shellBodies || physics.Clear({x, -1, 0}, {x, .7, 0}, .14))
        throw std::runtime_error("Closed exterior proxy state changed collision or residency");
    if (!stream.ToggleDoor(door, Point{x, -1.0, 0})) throw std::runtime_error("Cannot open street door");
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (!stream.Update({x, -1.0, 0}) || !stream.Resident("floor0") ||
           !stream.Resident("floor1") || stream.DoorOpenness(door) != 1) {
        if (std::chrono::steady_clock::now() >= deadline)
            throw std::runtime_error("Opening street door did not load the real interior");
        stream.TickDoors(.05);
        std::this_thread::sleep_for(1ms);
    }
    CheckProxyShell(directory, stream);
    if (!physics.Clear({x, -1, 0}, {x, .7, 0}, .14))
        throw std::runtime_error("Open street door did not clear collision");
    WaitForPosition(stream, {x, 0.0, 0});
    WaitForPosition(stream, {x, 1.0, 0});
    if (stream.Level() != 0) throw std::runtime_error("Did not enter the ground floor");
    WaitForPosition(stream, {x, -0.2, 0});
    WaitForPosition(stream, {x, -1.0, 0});
    if (stream.Level() != -1) throw std::runtime_error("Did not return to the street");
    if (!stream.ToggleDoor(door, Point{x, -1.0, 0})) throw std::runtime_error("Cannot close street door on exit");
    stream.TickDoors(1);
    const auto releaseDeadline = std::chrono::steady_clock::now() + 10s;
    while (!stream.Update({x, -1.0, 0}) || stream.ResidentCount() != 1) {
        if (std::chrono::steady_clock::now() >= releaseDeadline)
            throw std::runtime_error("Real interior did not unload after exit");
        std::this_thread::sleep_for(1ms);
    }
    if (physics.BodyCount() != shellBodies ||
        !stream.Resident("shell") || stream.Level() != -1)
        throw std::runtime_error("Proxy-only state did not restore shell collision");
    CheckProxyShell(directory, stream);
    std::cout << "interior proxy nodes=" << proxy << " shell_only=1 streaming=1 collision=1\n";
}

void CheckInteractiveEntrances(const std::filesystem::path& directory) {
    const auto manifest = directory / "building.stream";
    const auto entries = ReadEntries(manifest);
    if (entries.size() != 3) throw std::runtime_error("Expected three street entries");

    EmptyScenes scenes;
    WalkPhysics physics(scenes);
    BuildingStream stream(manifest, physics);
    WaitForPosition(stream, {entries[0], -1, 0});
    const bool library = stream.DoorOpenness("library_entry").has_value();
    const std::string centerDoor = stream.DoorOpenness("market_entry") ? "market_entry" :
                                   library ? "library_entry" : "residential_entrance";
    const std::array<std::string, 3> ids{
        library ? "library_side0" : "shopfront_0", centerDoor,
        library ? "library_side1" : "shopfront_2"};
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto x = entries[i];
        const auto& id = ids[i];
        const auto clear = [&] { return physics.Clear({x, -.80, 0}, {x, .70, 0}); };
        if (clear() || stream.DoorOpenness(id) != 0 || !stream.ToggleDoor(id)) {
            Fail("street door not initially closed or interactive", {x, 0, 0});
        }
        stream.TickDoors(.25);
        if (stream.DoorOpenness(id) != .25 || !stream.ToggleDoor(id)) {
            Fail("door did not animate or reverse in flight", {x, 0, 0});
        }
        stream.TickDoors(.25);
        if (clear() || !stream.ToggleDoor(id)) Fail("door did not reverse to closed", {x, 0, 0});
        stream.TickDoors(1);
        if (!clear() || stream.DoorOpenness(id) != 1 || !stream.ToggleDoor(id)) {
            Fail("door did not clear the opening", {x, 0, 0});
        }
        stream.TickDoors(1);
        if (clear()) Fail("door did not restore its collision", {x, 0, 0});
    }
    const auto x = entries[0];
    const std::string stock = "shop_back0_door_0";
    if (stream.ToggleDoor(stock) || stream.ToggleDoor("not_a_door") ||
        !stream.ToggleDoor(ids[0])) {
        Fail("unexpected door interaction outside the resident chunks", {x, 0, 0});
    }
    stream.TickDoors(1);
    WaitForPosition(stream, {x, .2, 0});
    if (!stream.ToggleDoor(stock)) Fail("stockroom door was not interactive", {x, 6.5, 0});
    stream.TickDoors(1);
    WaitForPosition(stream, {x, -.2, 0});
    if (stream.Resident("floor0") || stream.ToggleDoor(stock)) {
        Fail("unloaded stockroom door remained interactive", {x, 0, 0});
    }
    WaitForPosition(stream, {x, .2, 0});
    if (physics.Clear({x, 6, 0}, {x, 7, 0}) || stream.DoorOpenness(stock) != 0) {
        Fail("stockroom door lost its closed pose on reload", {x, 6.5, 0});
    }
    stream.ToggleDoor(stock);
    stream.TickDoors(1);
    if (!physics.Clear({x, 6, 0}, {x, 7, 0})) {
        Fail("stockroom door did not reopen after reload", {x, 6.5, 0});
    }
}

void CheckLibrary(const std::filesystem::path& directory, bool closed) {
    EmptyScenes scenes;
    WalkPhysics physics(scenes);
    BuildingStream stream(directory / "building.stream", physics);
    const auto x = stream.PreferredStreetEntryX();
    const Point outside{x, -.8, 0}, inside{x, .7, 0};
    const Point rear{stream.Width() - 1, 13, 0};
    bool rearInFootprint = false;
    std::ifstream manifest(directory / "building.stream");
    for (std::string line; std::getline(manifest, line);) {
        std::istringstream input(line);
        std::string tag;
        double x0, y0, x1, y1;
        if (input >> tag >> x0 >> y0 >> x1 >> y1 && tag == "footprint_rect")
            rearInFootprint |= rear[0] >= x0 && rear[0] <= x1 && rear[1] >= y0 && rear[1] <= y1;
    }
    if (rearInFootprint) WaitForPosition(stream, {x, .2, 0});
    WaitForPosition(stream, rear);
    CheckProxyShell(directory, stream);
    if ((stream.Level() == 0) != rearInFootprint ||
        stream.Resident("floor0") != rearInFootprint || physics.Supported(rear) != rearInFootprint)
        Fail("rear footprint classification or collision does not match manifest", rear);
    if (rearInFootprint) {
        WaitForPosition(stream, {x, .2, 0});
        WaitForPosition(stream, {x, -.2, 0});
    }
    WaitForPosition(stream, outside);
    if (closed) {
        if (stream.DoorOpenness("library_entry") != 0 || physics.Clear(outside, inside, .14) ||
            !stream.ToggleDoor("library_entry")) Fail("closed library entry", outside);
        for (const double offset : {-1.15, 1.15}) {
            if (physics.Clear({x + offset, -.8, 0}, {x + offset, .7, 0}, .14))
                Fail("closed library entry leaks beside center", outside);
        }
        stream.TickDoors(1);
        if (!physics.Clear(outside, inside, .14)) Fail("library entry did not open", outside);
        for (const double offset : {-1.15, 1.15}) {
            if (!physics.Clear({x + offset, -.8, 0}, {x + offset, .7, 0}, .14))
                Fail("open library entry obstructs the wide passage", outside);
        }
    }
    std::ifstream input(directory / "walks.txt");
    std::string name;
    size_t routeCount = 0, samples = 0;
    while (input >> name) {
        size_t count;
        if (!(input >> count) || count < 2) throw std::runtime_error("Invalid library route");
        std::vector<Point> route(count);
        for (auto& point : route)
            if (!(input >> point[0] >> point[1] >> point[2]))
                throw std::runtime_error("Truncated library route");
        if (!name.starts_with("library_")) continue;
        ++routeCount;
        Point from = route.front();
        WaitForPosition(stream, from);
        const auto segment = [&](const Point& target) {
            const auto start = from;
            const auto distance = std::hypot(target[0] - start[0], target[1] - start[1]);
            const auto steps = std::max(1, static_cast<int>(std::ceil(distance / .10)));
            for (int step = 1; step <= steps; ++step) {
                const double t = static_cast<double>(step) / steps;
                const Point next{std::lerp(start[0], target[0], t), std::lerp(start[1], target[1], t),
                                 std::lerp(start[2], target[2], t)};
                WaitForPosition(stream, next);
                if (!physics.Supported(next) || !physics.Clear(from, next, .14))
                    Fail(name + ": unsupported or obstructed", next);
                from = next;
                ++samples;
            }
        };
        const auto advance = [&](const Point& point) {
            if (point[2] > from[2]) segment({from[0], from[1], point[2]});
            segment({point[0], point[1], from[2]});
            if (point[2] < from[2]) segment(point);
        };
        for (size_t i = 1; i < route.size(); ++i) advance(route[i]);
        if (name == "library_quiet") {
            const Point left{9.5, 4.2, from[2]}, right{10.5, 4.2, from[2]};
            if (stream.Level() != 1 || stream.DoorOpenness("library_quiet_partition_door_0") != 1 ||
                !physics.Clear(left, right, .14) ||
                !stream.ToggleDoor("library_quiet_partition_door_0"))
                Fail("quiet room door did not open", left);
            stream.TickDoors(1);
            if (physics.Clear(left, right, .14) || !stream.ToggleDoor("library_quiet_partition_door_0"))
                Fail("quiet room door did not close", left);
            stream.TickDoors(1);
        }
        for (auto it = route.rbegin() + 1; it != route.rend(); ++it) advance(*it);
        if (stream.Level() != -1) Fail(name + ": did not return to street", from);
    }
    if (routeCount != 6) throw std::runtime_error("Missing library routes");
    std::cout << "library routes=" << routeCount << " samples=" << samples << '\n';
}

void CheckLinearMarket(const std::filesystem::path& directory, bool closed) {
    EmptyScenes scenes;
    WalkPhysics physics(scenes);
    BuildingStream stream(directory / "building.stream", physics);
    const double x = stream.PreferredStreetEntryX();
    const auto entries = ReadEntries(directory / "building.stream");
    if (entries.size() != 2 || entries[1] != x) throw std::runtime_error("Invalid market entries");
    WaitForPosition(stream, {x, -.8, 0});
    CheckProxyShell(directory, stream);
    for (const auto& [id, entryX] :
         std::array<std::pair<std::string, double>, 2>{{
             {"market_service_entry", entries[0]}, {"market_entry", entries[1]}}}) {
        const Point outside{entryX, -.8, 0}, inside{entryX, .7, 0};
        if (closed) {
            if (stream.DoorOpenness(id) != 0 || physics.Clear(outside, inside, .14) ||
                !stream.ToggleDoor(id)) Fail("closed market entry", outside);
            if (id == "market_entry") {
                for (const double offset : {-1.15, 1.15}) {
                    if (physics.Clear({entryX + offset, -.8, 0}, {entryX + offset, .7, 0}, .14))
                        Fail("closed shutter leaks beside center", outside);
                }
                stream.TickDoors(.5);
                if (stream.DoorOpenness(id) != .5 || physics.Clear(outside, inside, .14))
                    Fail("partially raised shutter did not obstruct a standing pedestrian", outside);
                stream.TickDoors(.5);
            } else {
                stream.TickDoors(1);
            }
        } else {
            if (stream.DoorOpenness(id) != 1 || !physics.Clear(outside, inside, .14) ||
                !stream.ToggleDoor(id)) Fail("open market entry", outside);
            stream.TickDoors(1);
            if (physics.Clear(outside, inside, .14) || !stream.ToggleDoor(id))
                Fail("market entry did not close", outside);
            stream.TickDoors(1);
        }
        if (!physics.Clear(outside, inside, .14)) Fail("market entry did not open", outside);
        if (id == "market_entry") {
            for (const double offset : {-1.15, 1.15}) {
                if (!physics.Clear({entryX + offset, -.8, 0}, {entryX + offset, .7, 0}, .14))
                    Fail("open market shutter obstructs the wide passage", outside);
            }
        }
    }

    std::ifstream input(directory / "walks.txt");
    std::string name;
    size_t routeCount = 0, samples = 0;
    while (input >> name) {
        size_t count;
        if (!(input >> count) || count < 2) throw std::runtime_error("Invalid market route");
        std::vector<Point> route(count);
        for (auto& point : route)
            if (!(input >> point[0] >> point[1] >> point[2]))
                throw std::runtime_error("Truncated market route");
        ++routeCount;
        Point from = route.front();
        WaitForPosition(stream, from);
        const auto segment = [&](const Point& target) {
            const auto start = from;
            const auto distance = std::hypot(target[0] - start[0], target[1] - start[1]);
            const auto steps = std::max(1, static_cast<int>(std::ceil(distance / .10)));
            for (int step = 1; step <= steps; ++step) {
                const double t = static_cast<double>(step) / steps;
                const Point next{std::lerp(start[0], target[0], t), std::lerp(start[1], target[1], t),
                                 std::lerp(start[2], target[2], t)};
                WaitForPosition(stream, next);
                if (!physics.Supported(next) || !physics.Clear(from, next, .14))
                    Fail(name + ": unsupported or obstructed", next);
                from = next;
                ++samples;
            }
        };
        const auto advance = [&](const Point& point) {
            if (point[2] > from[2]) segment({from[0], from[1], point[2]});
            segment({point[0], point[1], from[2]});
            if (point[2] < from[2]) segment(point);
        };
        for (size_t i = 1; i < route.size(); ++i) advance(route[i]);
        if (name.starts_with("market_counter_")) {
            const bool left = name.find("_left_") != std::string::npos;
            const Point across{left ? 6.35 : 11.65, from[1], from[2]};
            if (physics.Clear(from, across, .14)) Fail("market counter has no collision", across);
        }
        if (name == "market_storage_left") {
            const Point first{5.75, 11.6, 0}, second{5.75, 12.4, 0};
            const std::string door = "market_storage_left_wall_door_0";
            if (stream.DoorOpenness(door) != 1 || !physics.Clear(first, second, .14) ||
                !stream.ToggleDoor(door)) Fail("market storage door not open", first);
            stream.TickDoors(1);
            if (physics.Clear(first, second, .14) || !stream.ToggleDoor(door))
                Fail("market storage door did not close", first);
            stream.TickDoors(1);
            if (!physics.Clear(first, second, .14)) Fail("market storage door did not reopen", first);
        }
        if (name == "market_office") {
            const Point first{4, 4.2, from[2]}, second{5, 4.2, from[2]};
            const std::string door = "market_office_side1_door_0";
            if (stream.DoorOpenness(door) != 1 || !physics.Clear(first, second, .14) ||
                !stream.ToggleDoor(door)) Fail("market office door not open", first);
            stream.TickDoors(1);
            if (physics.Clear(first, second, .14) || !stream.ToggleDoor(door))
                Fail("market office door did not close", first);
            stream.TickDoors(1);
        }
        if ((name == "civic_assembly" || name == "market_office") && stream.Level() != 1)
            Fail("market assembly is not on the upper floor", from);
        for (auto it = route.rbegin() + 1; it != route.rend(); ++it) advance(*it);
        if (stream.Level() != -1) Fail(name + ": did not return to street", from);
    }
    if (routeCount != 10) throw std::runtime_error("Missing linear market routes");
    std::cout << "linear market routes=" << routeCount << " samples=" << samples << '\n';
}

size_t InteriorMapNodeCount(BuildingStream& stream) {
    const auto* shell = stream.GetChunkScene("shell");
    if (!shell) return 0;
    size_t count = 0;
    for (const auto& [key, weak] : shell->GeometryNodes) {
        if (const auto node = weak.lock(); node && node->GetName().starts_with("node_interior_map_")) {
            ++count;
        }
    }
    return count;
}

void CheckLinearMarketInstances(const std::filesystem::path& directory) {
    EmptyScenes scenes;
    WalkPhysics physics(scenes);
    {
        BuildingStream first(directory / "building.stream", physics);
        BuildingStream second(directory / "building.stream", physics, 0ms,
                              {{40, 25, 4}, std::numbers::pi_v<float> / 2});
        const auto place = [](const Point& p) -> Point { return {40 - p[1], 25 + p[0], 4 + p[2]}; };
        const auto x = first.PreferredStreetEntryX();
        const Point outside{x, -.8, 0}, inside{x, .7, 0};
        WaitForPosition(first, outside);
        WaitForPosition(second, place(outside));
        const auto firstPortals = InteriorMapNodeCount(first);
        if (firstPortals != InteriorMapNodeCount(second) ||
            (std::filesystem::exists(directory / "interior_map.txt") && !firstPortals))
            Fail("market interior-map portals differ between rotated instances", outside);
        if (first.DoorOpenness("market_entry") != 0 || second.DoorOpenness("market_entry") != 0 ||
            !second.ToggleDoor("market_entry")) Fail("independent market entry setup", outside);
        second.TickDoors(1);
        if (first.DoorOpenness("market_entry") != 0 || physics.Clear(outside, inside, .14) ||
            !physics.Clear(place(outside), place(inside), .14))
            Fail("placed market door affected another instance", outside);
        WaitForPosition(second, place({x, .2, 0}));
        if (second.Level() != 0 || !second.Resident("floor0") || first.Resident("floor0"))
            Fail("placed market floor residency is not independent", inside);
        WaitForPosition(second, place({x, -.2, 0}));
        if (second.Resident("floor0")) Fail("placed market floor remained resident", outside);
    }
    if (physics.BodyCount() != 0) throw std::runtime_error("Market bodies survived destruction");
}

void CheckLibraryInstances(const std::filesystem::path& directory) {
    EmptyScenes scenes;
    WalkPhysics physics(scenes);
    {
        BuildingStream first(directory / "building.stream", physics);
        BuildingStream second(directory / "building.stream", physics, 0ms,
                              {{40, 25, 4}, std::numbers::pi_v<float> / 2});
        const auto place = [](const Point& p) -> Point { return {40 - p[1], 25 + p[0], 4 + p[2]}; };
        const double x = first.PreferredStreetEntryX();
        const Point outside{x, -.8, 0}, inside{x, .7, 0};
        const Point notch{first.Width() - 1, 13, 0};
        WaitForPosition(first, notch);
        WaitForPosition(second, place(notch));
        const auto firstPortals = InteriorMapNodeCount(first);
        if (firstPortals != InteriorMapNodeCount(second) ||
            (std::filesystem::exists(directory / "interior_map.txt") && !firstPortals))
            Fail("library interior-map portals differ between rotated instances", notch);
        if (first.Level() != -1 || second.Level() != -1 ||
            first.Resident("floor0") || second.Resident("floor0"))
            Fail("placed courtyard treated as interior", notch);
        WaitForPosition(first, outside);
        WaitForPosition(second, place(outside));
        if (first.DoorOpenness("library_entry") != 0 || second.DoorOpenness("library_entry") != 0 ||
            !second.ToggleDoor("library_entry")) Fail("independent library entry setup", outside);
        second.TickDoors(1);
        if (first.DoorOpenness("library_entry") != 0 || physics.Clear(outside, inside, .14) ||
            !physics.Clear(place(outside), place(inside), .14))
            Fail("placed library door affected another instance", outside);
        WaitForPosition(second, place({x, -.2, 0}));
        WaitForPosition(second, place({x, .2, 0}));
        if (second.Level() != 0 || !second.Resident("floor0") || first.Resident("floor0"))
            Fail("placed library floor residency is not independent", inside);
        WaitForPosition(second, place({x, -.2, 0}));
        if (second.Resident("floor0")) Fail("placed library floor remained resident", outside);
    }
    if (physics.BodyCount() != 0) throw std::runtime_error("Library bodies survived destruction");
}

void CheckBuildingInstances(const std::filesystem::path& directory) {
    const auto manifest = directory / "building.stream";
    const auto x = ReadEntries(manifest)[0];
    std::string street = "shopfront_0";
    const std::string stock = "shop_back0_door_0";
    const auto placed = [](const Point& local) -> Point {
        return {40 - local[1], 25 + local[0], 4 + local[2]};
    };
    const Point streetOutside{x, -.8, 0}, streetInside{x, .7, 0};
    const Point stockFrom{x, 6, 0}, stockTo{x, 7, 0};

    EmptyScenes scenes;
    WalkPhysics physics(scenes);
    BuildingStream first(manifest, physics);
    WaitForPosition(first, streetOutside);
    if (first.DoorOpenness("library_side0")) street = "library_side0";
    const int firstShellBodies = physics.BodyCount();
    int firstInteriorBodies = 0;
    {
        BuildingStream second(manifest, physics, 0ms, {{40, 25, 4}, std::numbers::pi_v<float> / 2});
        WaitForPosition(second, placed(streetOutside));
        const auto doorway = second.DoorwayCenter(street);
        const auto localDoorway = first.DoorwayCenter(street);
        if (!localDoorway) Fail("first building has no street doorway", streetOutside);
        const auto opening = placed(*localDoorway);
        if (!doorway || std::hypot((*doorway)[0] - opening[0], (*doorway)[1] - opening[1]) > .08 ||
            !second.DoorwayOccupied(street, opening, .14, 1.65) ||
            second.DoorwayOccupied(street, placed(streetOutside), .14, 1.65) ||
            first.DoorwayOccupied(street, opening, .14, 1.65)) {
            Fail("doorway selection or occupancy ignored the instance transform", opening);
        }
        if (physics.BodyCount() != 2 * firstShellBodies ||
            !physics.Supported(placed(streetOutside)) ||
            physics.Clear(placed(streetOutside), placed(streetInside)) ||
            !second.ToggleDoor(street)) {
            Fail("placed building is missing its initial shell or door collision", placed(streetOutside));
        }
        second.TickDoors(1);
        if (second.DoorOpenness(street) != 1 || first.DoorOpenness(street) != 0 ||
            second.DoorTargetOpen(street) != true || first.DoorTargetOpen(street) != false ||
            !second.DoorwayOccupied(street, opening, .14, 1.65) ||
            !physics.Clear(placed(streetOutside), placed(streetInside)) ||
            physics.Clear(streetOutside, streetInside)) {
            Fail("opening the placed door changed the wrong collision or state", placed(streetInside));
        }

        first.ToggleDoor(street);
        first.TickDoors(1);
        const Point inside{x, .2, 0}, outside{x, -.2, 0};
        WaitForPosition(first, inside);
        firstInteriorBodies = physics.BodyCount() - firstShellBodies;
        WaitForPosition(second, placed(inside));
        const int bothInteriorBodies = physics.BodyCount();
        if (first.Level() != 0 || second.Level() != 0 ||
            bothInteriorBodies != 2 * firstInteriorBodies ||
            !physics.Clear(placed(stockFrom), placed(stockTo)) || !second.ToggleDoor(stock)) {
            Fail("placed floor did not load at its world-space entry", placed(inside));
        }
        second.TickDoors(1);
        if (physics.Clear(placed(stockFrom), placed(stockTo)) || !physics.Clear(stockFrom, stockTo)) {
            Fail("placed hinge did not close independently", placed(stockFrom));
        }
        const auto deadline = std::chrono::steady_clock::now() + 10s;
        while (!second.Resident("detail0") && std::chrono::steady_clock::now() < deadline) {
            WaitForPosition(second, placed(inside));
            std::this_thread::sleep_for(1ms);
        }
        const auto* detail = second.GetChunkScene("detail0");
        if (!detail || detail->GeometryNodes.empty()) {
            Fail("placed detail chunk failed to load", placed(inside));
        }
        Vector3f point{2, 3, 0};
        if (const auto node = detail->GeometryNodes.begin()->second.lock()) {
            TransformCoord(point, node->GetRenderTransform());
        }
        if (std::abs(point[0] - 37) > .001 || std::abs(point[1] - 27) > .001 ||
            std::abs(point[2] - 4) > .001) {
            Fail("non-collision geometry does not use building placement", placed(inside));
        }

        WaitForPosition(second, placed(outside));
        if (second.Resident("floor0") || second.ToggleDoor(stock) || !first.Resident("floor0") ||
            second.DoorwayCenter(stock) || second.DoorwayOccupied(stock, placed({x, 6.5, 0}), .14, 1.65) ||
            physics.BodyCount() != firstInteriorBodies + firstShellBodies) {
            Fail("unloading the placed interior changed the other instance", placed(outside));
        }
        WaitForPosition(second, placed(inside));
        if (physics.BodyCount() != bothInteriorBodies || first.DoorOpenness(stock) != 1 ||
            second.DoorOpenness(stock) != 0 || physics.Clear(placed(stockFrom), placed(stockTo)) ||
            !physics.Clear(stockFrom, stockTo)) {
            Fail("reload did not restore the placed door independently", placed(stockFrom));
        }
    }
    if (physics.BodyCount() != firstInteriorBodies || !first.Resident("floor0") ||
        !physics.Supported(stockFrom) || !physics.Clear(stockFrom, stockTo) ||
        !physics.Clear(placed(stockFrom), placed(stockTo))) {
        Fail("destroying the placed instance changed the remaining building", stockFrom);
    }
}

void CheckEntryPrefetch(BuildingStream& stream, const std::string& door, const Point& outside,
                        const Point& inside, const BuildingStream& neighbor, WalkPhysics& physics) {
    const auto update = [&stream](const Point& point) {
        return stream.Update(point, BuildingStream::EntryVisibility::KeepWhileOpen);
    };
    const Point away{outside[0], -2.95, 0};
    const Point sidewalk{outside[0], -1.5, 0};
    const auto neighborChunks = neighbor.ResidentChunks();
    const auto shellBodies = physics.BodyCount();
    if (!stream.ToggleDoor(door, outside)) Fail("entry did not accept opening", outside);
    stream.TickDoors(1);
    if (stream.DoorOpenness(door) != 0 || !update(away) ||
        stream.DoorTargetOpen(door) != false || stream.ResidentCount() != 1) {
        Fail("an abandoned opening moved the door or retained the entry", away);
    }

    if (!stream.ToggleDoor(door, sidewalk)) Fail("entry did not accept a new opening", sidewalk);
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (!stream.Resident("floor0")) {
        stream.TickDoors(1);
        if (stream.DoorOpenness(door) != 0 || stream.ResidentCount() != 1 ||
            !update(sidewalk) || stream.Level() != -1) {
            Fail("entry opened early or stalled the sidewalk", sidewalk);
        }
        if (std::chrono::steady_clock::now() >= deadline) Fail("entry was not prefetched", sidewalk);
        std::this_thread::sleep_for(1ms);
    }
    if (!stream.Resident("floor1") || !stream.Resident("detail0") ||
        !stream.Resident("stair0") || !stream.Resident("stair1") ||
        !physics.Supported(inside) || physics.BodyCount() <= shellBodies ||
        neighbor.ResidentChunks() != neighborChunks) {
        Fail("entry did not publish the complete interior on the sidewalk", sidewalk);
    }
    stream.TickDoors(1);
    const auto loads = stream.LoadCount();
    const auto interior = stream.ResidentChunks();
    const auto interiorBodies = physics.BodyCount();
    const Point threshold{outside[0], -.3, 0};
    if (stream.DoorOpenness(door) != 1 || !physics.Clear(threshold, inside) ||
        !update(inside) || stream.Level() != 0 || stream.LoadCount() != loads ||
        !update(threshold) || !update(away) || stream.Level() != -1 ||
        stream.ResidentChunks() != interior || physics.BodyCount() != interiorBodies) {
        Fail("crossing the threshold changed the visible interior", threshold);
    }
    if (!stream.ToggleDoor(door, sidewalk)) Fail("entry did not accept closing", sidewalk);
    stream.TickDoors(.5);
    if (!update(sidewalk) || stream.DoorOpenness(door) != .5 || stream.ResidentChunks() != interior) {
        Fail("partially closed street door dropped the interior", sidewalk);
    }
    stream.TickDoors(.5);
    if (!update(sidewalk) || stream.DoorOpenness(door) != 0 || stream.ResidentCount() != 1 ||
        physics.BodyCount() != shellBodies || neighbor.ResidentChunks() != neighborChunks) {
        Fail("closed street door did not release its own interior", sidewalk);
    }
}

void CheckChunkDrawTags(const std::filesystem::path& directory, const BuildingStream& stream) {
    const auto path = directory / "building.visibility";
    if (!std::filesystem::exists(path)) return;
    const My::BuildingVisibility graph(path);
    const My::BuildingVisibility::View camera{{stream.FirstStreetEntryX(), 1, 1.57},
                                             {0, 0, 1}, {1, 0, 0}, {0, 1, 0}, .1, .1};
    const auto mask = graph.VisibleCells(camera, [](const auto&) { return 0.; });
    bool visible = false, hidden = false;
    for (const auto& [key, node] : stream.GetChunkScene("floor0")->GeometryNodes) {
        if (!graph.BatchCells("floor0", key)) continue;
        if (graph.BatchVisible("floor0", key, mask)) visible = true;
        else hidden = true;
    }
    if (!visible || !hidden) Fail("loaded floor batches did not match their visibility tags", camera.eye);
}

void CheckDetailPrefetch(BuildingStream& stream, const BuildingStream& neighbor, WalkPhysics& physics,
                         const BuildingVisibility& graph, const Point& inside, const Point& outside) {
    constexpr size_t fileLimit = 1024 * 1024, meshLimit = 512 * 1024;
    const auto bodies = physics.BodyCount();
    const auto neighborChunks = neighbor.ResidentChunks();
    if (stream.PrefetchDetail(0, graph, fileLimit, meshLimit) ||
        stream.PrefetchDetail(1, graph, 1, meshLimit) ||
        stream.PrefetchDetail(2, graph, fileLimit, meshLimit) ||
        !stream.PrefetchDetail(1, graph, fileLimit, meshLimit) || stream.PrefetchedLevel() != 1) {
        Fail("unexpected detail prefetch admission", inside);
    }
    stream.SetDetailPrefetchPriority(false);
    std::this_thread::sleep_for(50ms);
    if (!stream.Update(inside) || stream.Resident("detail1")) {
        Fail("deprioritized detail was made resident", inside);
    }
    stream.SetDetailPrefetchPriority(true);
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (!stream.Resident("detail1")) {
        if (!stream.Update(inside) || std::chrono::steady_clock::now() >= deadline) {
            Fail("eligible upper detail did not become resident", inside);
        }
        std::this_thread::sleep_for(1ms);
    }
    stream.SetDetailPrefetchPriority(false);
    if (!stream.Update(inside) || !stream.Resident("detail1") || physics.BodyCount() != bodies ||
        neighbor.ResidentChunks() != neighborChunks) {
        Fail("turning away evicted detail or affected collision or the neighboring building", inside);
    }
    const auto* detail = stream.GetChunkScene("detail1");
    const double stairX = inside[0] - stream.FirstStreetEntryX() + 8;
    const Point top{stairX, 13.65, 3}, bottom{stairX, 7.75, 0};
    WaitForPosition(stream, top);
    if (stream.Level() != 1 || stream.PrefetchedLevel() || stream.GetChunkScene("detail1") != detail) {
        Fail("ascending did not promote the same detail scene", top);
    }
    if (!stream.PrefetchDetail(2, graph, fileLimit, meshLimit)) {
        Fail("promotion did not free the speculative slot", top);
    }
    while (!stream.Resident("detail2")) {
        if (!stream.Update(top) || std::chrono::steady_clock::now() >= deadline) {
            Fail("second upper detail did not become resident", top);
        }
        std::this_thread::sleep_for(1ms);
    }
    WaitForPosition(stream, bottom);
    if (stream.Level() != 0 || stream.PrefetchedLevel() != 1 ||
        stream.GetChunkScene("detail1") != detail || stream.Resident("detail2")) {
        Fail("descent did not reuse the detail or release unsupported speculation", bottom);
    }
    if (!stream.Update(outside) || stream.Resident("detail1") || stream.PrefetchedLevel() ||
        stream.PrefetchDetail(1, graph, fileLimit, meshLimit) ||
        neighbor.ResidentChunks() != neighborChunks) {
        Fail("speculative detail leaked after exiting", outside);
    }
    WaitForPosition(stream, inside);
}

void CheckAppearance(const std::filesystem::path& directory, const BuildingStream& stream, float expectedLampX) {
    BuildingMaterials materials(directory);
    const auto& shell = *stream.GetChunkScene("shell");
    const auto& floor = *stream.GetChunkScene("floor0");
    for (const auto& [chunk, name] : {std::pair{&shell, "brick"}, std::pair{&floor, "partition"},
                                      std::pair{&floor, "timber"}, std::pair{&floor, "door_wood"},
                                      std::pair{&shell, "glass"}, std::pair{&floor, "baseboard"},
                                      std::pair{&floor, "vinyl"}, std::pair{&floor, "ceiling_paint"}}) {
        const auto material = chunk->Materials.at(std::string("mat_") + name);
        materials.Prepare(*material);
        const std::string_view surface(name);
        const bool glass = surface == "glass";
        const bool photographed = surface == "brick" || surface == "timber" || surface == "door_wood";
        const auto base = material->GetBaseColor().ValueMap->GetTextureImage();
        const auto normal = material->GetNormal().ValueMap->GetTextureImage();
        const auto packed = material->GetMetallic().ValueMap->GetTextureImage();
        for (const auto& map : {base, normal, packed}) {
            if (map->Width <= 1) continue;
            if (map->mipmaps.size() < 2 || map->mipmaps[1].Width != map->Width / 2 ||
                map->mipmaps.back().Width != 1 || map->mipmaps.back().Height != 1 ||
                map->mipmaps.back().offset + map->mipmaps.back().data_size != map->data_size) {
                throw std::runtime_error("City material is missing its complete mip chain");
            }
        }
        if (glass != material->AlphaBlended() || glass != (base->data[3] < 255) ||
            normal->Width != base->Width || packed->Width != base->Width ||
            (glass ? packed->data[1] >= 64 : base->Width <= 1) ||
            (photographed && base->Width != 512)) {
            throw std::runtime_error(std::string("Missing or incorrectly bound PBR maps: ") + name);
        }
    }

    size_t finishes = 0;
    for (const auto& [key, weak] : floor.GeometryNodes) {
        const auto node = weak.lock();
        if (!node->GetName().starts_with("node_finish_")) continue;
        if (node->HasSimulationTransform()) throw std::runtime_error("Decorative mesh has a physics body");
        ++finishes;
    }
    if (!finishes) throw std::runtime_error("Missing visual-only interior finishes");
    if (const auto spot = floor.GetLight("light_shop0__accent")) {
        const auto cone = std::dynamic_pointer_cast<SceneObjectSpotLight>(spot);
        if (!cone || cone->GetAngleAttenuation().type != AttenCurveType::kSmooth ||
            !floor.Materials.contains("mat_epoxy") ||
            !std::dynamic_pointer_cast<SceneObjectAreaLight>(floor.GetLight("light_shop0__panel_0_0"))) {
            throw std::runtime_error("Missing shop epoxy, area fill, or accent spotlight");
        }
        const auto panel = std::dynamic_pointer_cast<SceneObjectAreaLight>(floor.GetLight("light_stock0"));
        if (!panel || std::abs(panel->GetDimension()[0] - .50f) > .001f ||
            std::abs(panel->GetDimension()[1] - .96f) > .001f ||
            panel->GetRadianceScale() <= 1.f || panel->GetIfCastShadow()) {
            throw std::runtime_error("Stockroom panel did not export a rectangular emitter");
        }
    } else if (floor.Materials.contains("mat_epoxy")) {
        throw std::runtime_error("Shop finishes without downlights");
    }

    const auto& mesh = *floor.Geometries.begin()->second->GetMesh().lock();
    if (mesh.GetVertexPropertiesCount() != 4 ||
        mesh.GetVertexPropertyArray(2).GetAttributeName() != "texcoord" ||
        mesh.GetVertexPropertyArray(3).GetAttributeName() != "tangent") {
        throw std::runtime_error("PBR geometry did not retain authored UVs and tangents");
    }

    const auto light = floor.LightNodes.find("light_landing0");
    if (light == floor.LightNodes.end()) throw std::runtime_error("Missing lobby fixture");
    const auto node = light->second.lock();
    const auto source = floor.GetLight(node->GetSceneObjectRef());
    const auto& attenuation = source->GetDistanceAttenuation();
    Vector3f world{0, 0, 0};
    TransformCoord(world, *node->GetCalculatedTransform());
    if (source->GetType() != SceneObjectType::kSceneObjectTypeLightOmni ||
        attenuation.type != AttenCurveType::kSmooth || attenuation.u.smooth_params.end_atten <= 2.5f ||
        std::abs(world[0] - expectedLampX) > .001f || std::abs(world[2] - 2.67f) > .001f ||
        shell.LightNodes.size() != 0) {
        throw std::runtime_error("Room fixtures were not placed or attenuated correctly");
    }
}

bool HasDoorWindowPatchFiles(const std::filesystem::path& directory) {
    for (const auto& entry : std::filesystem::directory_iterator(directory)) {
        if (entry.is_regular_file() &&
            entry.path().filename().string().starts_with("city_lm_door_window")) {
            return true;
        }
    }
    return false;
}

bool ValidateDoorWindowPatch(const std::filesystem::path& directory, uint32_t atlasSize) {
    if (!HasDoorWindowPatchFiles(directory)) return false;
    BuildingMaterials materials(directory);
    const auto patch = materials.LoadDoorWindowPatch(atlasSize);
    if (!patch.texture || patch.range <= 0.f || materials.LoadDoorWindowPatch(atlasSize * 2).texture) {
        throw std::runtime_error("Door window delta must be tied to the base atlas size");
    }
    const auto delta = patch.texture->GetTextureImage();
    if (delta->mipmaps.size() != 3 || delta->mipmaps.back().Height != delta->Height / 4 ||
        delta->mipmaps.back().Width != delta->Width / 4 ||
        size_t(delta->Width) * delta->Height >= size_t(atlasSize) * atlasSize) {
        throw std::runtime_error("Expected a compact, mipmapped door window difference");
    }
    const uint32_t directorySize = atlasSize / 32;
    size_t active = 0;
    for (uint32_t y = 0; y < directorySize; ++y) {
        for (uint32_t x = 0; x < directorySize; ++x) {
            const auto* entry = delta->data + y * delta->pitch + x * 4;
            if (!entry[3]) continue;
            ++active;
            if ((entry[0] + 1u) * 40 > delta->Width ||
                directorySize + (entry[1] + 1u) * 40 > delta->Height) {
                throw std::runtime_error("Door window tile directory points outside the packed image");
            }
        }
    }
    if (!active || active == size_t(directorySize) * directorySize) {
        throw std::runtime_error("Expected both present and omitted door window tiles");
    }
    bool hasDelta = false, hasNeutral = false;
    for (size_t i = directorySize * delta->pitch; i < delta->mipmaps[0].data_size; i += 4) {
        if (!delta->data[i + 3]) continue;
        const bool neutral = delta->data[i] == 128 && delta->data[i + 1] == 128 && delta->data[i + 2] == 128;
        hasDelta |= !neutral;
        hasNeutral |= neutral;
    }
    if (!hasDelta || !hasNeutral) throw std::runtime_error("Door map must contain both changed and untouched texels");
    return true;
}

void CheckDoorWindowPatchContract(const std::filesystem::path& directory, uint32_t atlasSize) {
    namespace fs = std::filesystem;
    static std::atomic<uint64_t> sequence{0};
    const auto tempBase = fs::temp_directory_path();
    fs::path tempRoot;
    for (int attempt = 0; attempt < 64 && tempRoot.empty(); ++attempt) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto random = (uint64_t{std::random_device{}()} << 32) ^ std::random_device{}();
        auto candidate = tempBase / ("gefs-door-window-contract-" + std::to_string(stamp) + "-" +
                                     std::to_string(sequence.fetch_add(1)) + "-" +
                                     std::to_string(random));
        std::error_code error;
        if (fs::create_directory(candidate, error)) tempRoot = std::move(candidate);
        else if (error)
            throw std::runtime_error("Cannot create door window contract fixture directory: " + error.message());
    }
    if (tempRoot.empty())
        throw std::runtime_error("Cannot allocate a unique door window contract fixture directory");
    struct Cleanup {
        fs::path path;
        ~Cleanup() {
            std::error_code error;
            fs::remove_all(path, error);
        }
    } cleanup{tempRoot};
    const auto expectReject = [&](const fs::path& fixture, const char* label) {
        try {
            ValidateDoorWindowPatch(fixture, atlasSize);
        } catch (const std::runtime_error&) {
            return;
        }
        throw std::runtime_error(std::string("Door window patch contract: ") + label + " was accepted");
    };
    // The generator supports --bake-lighting without --bake-door-window for every
    // building type, including mixed-use, so an absent patch is legal here.
    const auto missing = tempRoot / "missing";
    fs::create_directories(missing);
    ValidateDoorWindowPatch(missing, atlasSize);
    // A partially present or corrupted patch must still fail even when absent is legal.
    const auto corrupt = tempRoot / "corrupt";
    fs::create_directories(corrupt);
    {
        std::ofstream text(corrupt / "city_lm_door_window.txt");
        text << "GEFS_DOOR_WINDOW 1 " << atlasSize << " 1 1 1\n";
    }
    expectReject(corrupt, "metadata without image");
    {
        std::ofstream image(corrupt / "city_lm_door_window.png", std::ios::binary);
        image << "not a png";
    }
    expectReject(corrupt, "corrupt door window image");
    const auto orphan = tempRoot / "orphan";
    fs::create_directories(orphan);
    {
        std::ofstream image(orphan / "city_lm_door_window.png", std::ios::binary);
        image << "not a png";
    }
    expectReject(orphan, "orphan door window image");
    const auto wrongSize = tempRoot / "wrong-size";
    fs::create_directories(wrongSize);
    {
        std::ofstream text(wrongSize / "city_lm_door_window.txt");
        text << "GEFS_DOOR_WINDOW 1 " << (atlasSize * 2) << " 1 1 1\n";
        std::ofstream image(wrongSize / "city_lm_door_window.png", std::ios::binary);
        image << "not a png";
    }
    expectReject(wrongSize, "door window patch for another atlas size");
    // When the inspected package carries the real mixed-use patch, strict validation
    // must keep accepting it and reject a corrupted copy of the existing patch.
    if (HasDoorWindowPatchFiles(directory)) {
        const auto real = tempRoot / "real";
        fs::create_directories(real);
        for (const auto& entry : fs::directory_iterator(directory)) {
            const auto name = entry.path().filename().string();
            if (entry.is_regular_file() && name.starts_with("city_lm_door_window"))
                fs::copy_file(entry.path(), real / name);
        }
        ValidateDoorWindowPatch(real, atlasSize);
        {
            std::ofstream text(real / "city_lm_door_window.txt");
            text << "BROKEN\n";
        }
        expectReject(real, "corrupted existing door window patch");
    }
}

void CheckBakedLighting(const std::filesystem::path& directory) {
    BuildingMaterials materials(directory);
    const auto maps = materials.LoadLightmaps();
    for (const auto& map : maps) {
        if (!map) throw std::runtime_error("Missing one of the four lighting passes");
        const auto image = map->GetTextureImage();
        if (image->mipmaps.size() != 3 || image->mipmaps[2].Width != image->Width / 4) {
            throw std::runtime_error("Missing chart-safe baked lighting mip levels");
        }
        const auto& coarse = image->mipmaps.back();
        size_t valid = 0;
        for (size_t i = coarse.offset + 3; i < coarse.offset + coarse.data_size; i += 4) {
            valid += image->data[i] == 255;
        }
        if (!valid || valid == coarse.data_size / 4) {
            throw std::runtime_error("Expected both valid and ambiguous baked lighting mip texels");
        }
        bool hasLight = false;
        for (size_t i = 0; i + 3 < image->mipmaps[0].data_size; i += 4) {
            if (image->data[i] || image->data[i + 1] || image->data[i + 2]) {
                hasLight = true;
                break;
            }
        }
        if (!hasLight) throw std::runtime_error("An entire baked lighting pass is black");
    }
    const auto atlasSize = maps[0]->GetTextureImage()->Width;
    ValidateDoorWindowPatch(directory, atlasSize);
    CheckDoorWindowPatchContract(directory, atlasSize);
    EmptyScenes scenes;
    WalkPhysics physics(scenes);
    BuildingStream stream(directory / "building.stream", physics);
    WaitForPosition(stream, {stream.FirstStreetEntryX(), .5, 0});
    const auto floor = stream.GetChunkScene("floor0");
    if (!floor) throw std::runtime_error("Missing baked floor package");
    size_t receivers = 0, unbaked = 0;
    for (const auto& [key, geometry] : floor->Geometries) {
        const auto& uv = geometry->GetMesh().lock()->GetVertexPropertyArray(2);
        if (uv.GetDataType() != VertexDataType::kVertexDataTypeFloat4) {
            ++unbaked;
            continue;
        }
        ++receivers;
        const auto* data = static_cast<const float*>(uv.GetData());
        for (size_t i = 0; i < uv.GetVertexCount(); ++i) {
            for (size_t c = 2; c <= 3; ++c) {
                const auto v = data[i * 4 + c];
                if (!(v >= 0.f && v <= 1.f)) throw std::runtime_error("Baked UV outside its atlas");
            }
        }
    }
    if (!receivers || !unbaked) throw std::runtime_error("Static receivers and movable geometry need distinct UVs");
}

void CheckPublicRoute(const std::filesystem::path& directory, bool library) {
    std::ifstream routes(directory / "walks.txt");
    if (!routes) throw std::runtime_error("Missing walks.txt");
    const std::string routeName = library ? "library_quiet" : "civic_assembly";
    std::string name;
    std::vector<Point> points;
    std::array<std::vector<Point>, 2> readingRoutes;
    std::array<std::vector<Point>, 2> wingRoutes;
    std::vector<Point> studyRoute;
    while (routes >> name) {
        size_t count;
        if (!(routes >> count) || count < 2) throw std::runtime_error("Invalid route " + name);
        std::vector<Point> route(count);
        for (auto& point : route) {
            if (!(routes >> point[0] >> point[1] >> point[2]))
                throw std::runtime_error("Truncated route " + name);
        }
        if (name == routeName) {
            points = std::move(route);
        } else if (library && name == "library_foyer_reading0") {
            readingRoutes[0] = std::move(route);
        } else if (library && name == "library_foyer_reading1") {
            readingRoutes[1] = std::move(route);
        } else if (library && name == "library_wing0") {
            wingRoutes[0] = std::move(route);
        } else if (library && name == "library_wing1") {
            wingRoutes[1] = std::move(route);
        } else if (library && name == "library_study") {
            studyRoute = std::move(route);
        }
    }
    if (points.empty()) throw std::runtime_error("Missing " + routeName + " route");
    if (library && (readingRoutes[0].empty() || readingRoutes[1].empty() ||
                    wingRoutes[0].empty() || wingRoutes[1].empty() || studyRoute.empty() ||
                    std::find(points.begin(), points.end(), studyRoute.back()) == points.end()))
        throw std::runtime_error("Missing library foyer, wing or study route");
    EmptyScenes scenes;
    WalkPhysics physics(scenes);
    BuildingStream stream(directory / "building.stream", physics);
    Point from = points.front();
    WaitForPosition(stream, from);
    CheckProxyShell(directory, stream);
    if (!physics.Supported(from)) Fail(routeName + ": lacks initial support", from);
    size_t samples = 1;
    const auto segment = [&](const Point& target) {
        const auto start = from;
        const auto distance = std::hypot(target[0] - start[0], target[1] - start[1]);
        const auto steps = std::max(1, static_cast<int>(std::ceil(distance / .10)));
        for (int step = 1; step <= steps; ++step) {
            const double t = static_cast<double>(step) / steps;
            const Point next{std::lerp(start[0], target[0], t), std::lerp(start[1], target[1], t),
                             std::lerp(start[2], target[2], t)};
            WaitForPosition(stream, next);
            if (!physics.Supported(next)) Fail(routeName + ": lacks support", next);
            if (!physics.Clear(from, next, .14)) Fail(routeName + ": obstructed", next);
            from = next;
            ++samples;
        }
    };
    const auto advance = [&](const Point& point) {
        if (point[2] > from[2]) segment({from[0], from[1], point[2]});
        segment({point[0], point[1], from[2]});
        if (point[2] < from[2]) segment(point);
    };
    const double center = stream.Width() / 2;
    const double counterX = (center - 1.75) / 2;
    const Point lowerStart = library ? Point{1.4, 2.2, 0} : Point{counterX, 1.3, 0};
    const Point lowerEnd = library ? Point{.75, 2.2, 0} : Point{counterX, 2.2, 0};
    for (size_t i = 1; i < points.size(); ++i) {
        advance(points[i]);
        if (i == 1 && physics.Clear(lowerStart, lowerEnd, .14))
            Fail(routeName + ": lower furniture has no collision", lowerEnd);
    }
    if (stream.Level() != 1) Fail(routeName + ": did not reach the upper floor", from);
    const Point upperStart = library ? Point{center + 1.7, 1.1, from[2]}
                                     : Point{center + 1.45, 2.5, from[2]};
    const Point upperEnd = library ? Point{center + 1.7, 1.5, from[2]}
                                   : Point{center + 1.45, 3.2, from[2]};
    if (physics.Clear(upperStart, upperEnd, .14))
        Fail(routeName + ": upper furniture has no collision", upperEnd);
    const Point upperShelfStart{1.4, 5.0, from[2]}, upperShelfEnd{.75, 5.0, from[2]};
    if (library && physics.Clear(upperShelfStart, upperShelfEnd, .14))
        Fail(routeName + ": upper shelf has no collision", upperShelfEnd);
    if (library) {
        constexpr auto quietDoor = "library_quiet_partition_door_0";
        const Point quietSide{center, 3.0, from[2]}, studySide{center, 3.9, from[2]};
        if (physics.Clear({center + 2.7, 3.0, from[2]}, {center + 2.7, 3.9, from[2]}, .14) ||
            stream.DoorOpenness(quietDoor) != 1 || !physics.Clear(quietSide, studySide, .14) ||
            !stream.ToggleDoor(quietDoor))
            Fail("quiet-room partition or open doorway was not solid and interactive", quietSide);
        stream.TickDoors(1);
        if (physics.Clear(quietSide, studySide, .14) || !stream.ToggleDoor(quietDoor))
            Fail("quiet-room partition did not close the passage", quietSide);
        stream.TickDoors(1);
        if (!physics.Clear(quietSide, studySide, .14))
            Fail("quiet-room door did not reopen", quietSide);
    }
    const Point tableStart{center, 2.0, from[2]}, tableEnd{center, 1.2, from[2]};
    if (!library && physics.Clear(tableStart, tableEnd, .14))
        Fail("assembly table has no collision", tableEnd);
    for (auto it = points.rbegin() + 1; it != points.rend(); ++it) advance(*it);
    if (stream.Level() != -1) Fail(routeName + ": did not return to the street", from);
    if (library) {
        for (size_t side = 0; side < readingRoutes.size(); ++side) {
            const auto& route = readingRoutes[side];
            advance(route.front());
            for (auto it = route.begin() + 1; it != route.end(); ++it) advance(*it);
            const auto wallX = center + (side == 0 ? -1.75 : 1.75);
            const Point firstSide{wallX - .4, 4.2, 0}, secondSide{wallX + .4, 4.2, 0};
            const std::string door = "core0_" + std::to_string(side) + "_door_0";
            if (stream.DoorOpenness(door) != 1 || !physics.Clear(firstSide, secondSide, .14) ||
                !stream.ToggleDoor(door))
                Fail("foyer reading-room door was not open and interactive", firstSide);
            stream.TickDoors(1);
            if (physics.Clear(firstSide, secondSide, .14) || !stream.ToggleDoor(door))
                Fail("foyer reading-room door did not close", firstSide);
            stream.TickDoors(1);
            if (!physics.Clear(firstSide, secondSide, .14))
                Fail("foyer reading-room door did not reopen", firstSide);
            for (auto it = route.rbegin() + 1; it != route.rend(); ++it) advance(*it);
            if (stream.Level() != -1) Fail("reading route did not return to the street", from);
        }
        for (size_t side = 0; side < wingRoutes.size(); ++side) {
            const auto& route = wingRoutes[side];
            advance(route.front());
            for (auto it = route.begin() + 1; it != route.end(); ++it) advance(*it);
            const double x = from[0], y = from[1] - 1;
            const Point firstSide{x, y - .4, from[2]}, secondSide{x, y + .4, from[2]};
            const std::string door = "library_wing" + std::to_string(side) + "_partition_door_0";
            const auto coreWallX = center + (side == 0 ? -1.75 : 1.75);
            if (stream.Level() != 1 || physics.Clear({x + 1.25, y - .4, from[2]},
                                                    {x + 1.25, y + .4, from[2]}, .14) ||
                physics.Clear({coreWallX - .4, 7.15, from[2]},
                              {coreWallX + .4, 7.15, from[2]}, .14) ||
                stream.DoorOpenness(door) != 1 || !physics.Clear(firstSide, secondSide, .14) ||
                !stream.ToggleDoor(door))
                Fail("library wing partition or doorway was not solid and interactive", firstSide);
            stream.TickDoors(1);
            if (physics.Clear(firstSide, secondSide, .14) || !stream.ToggleDoor(door))
                Fail("library wing door did not close", firstSide);
            stream.TickDoors(1);
            if (!physics.Clear(firstSide, secondSide, .14))
                Fail("library wing door did not reopen", firstSide);
            for (auto it = route.rbegin() + 1; it != route.rend(); ++it) advance(*it);
            if (stream.Level() != -1) Fail("library wing route did not return to the street", from);
        }
    }
    if (!physics.Clear(lowerStart, lowerEnd, .14) || !physics.Clear(upperStart, upperEnd, .14) ||
        (library && !physics.Clear(upperShelfStart, upperShelfEnd, .14)) ||
        (!library && !physics.Clear(tableStart, tableEnd, .14)))
        Fail(routeName + ": furniture collision remained after exit", from);
    std::cout << routeName << " round_trip=1 samples=" << samples
              << " final_level=" << stream.Level() << '\n';
}

void CheckSiteFirstLibrary(const std::filesystem::path& directory) {
    EmptyScenes scenes;
    WalkPhysics physics(scenes);
    const auto invalidPath = directory / "_site_invalid_manifest_test.stream";
    if (std::filesystem::exists(invalidPath))
        throw std::runtime_error("Refusing to overwrite an existing manifest test file");
    struct RemoveManifest {
        std::filesystem::path path;
        ~RemoveManifest() {
            std::error_code error;
            std::filesystem::remove(path, error);
        }
    } cleanup{invalidPath};
    std::ifstream source(directory / "building.stream");
    const std::string original{std::istreambuf_iterator<char>(source), {}};
    const auto reject = [&](std::string manifest, std::string_view before, std::string_view after) {
        const auto offset = manifest.find(before);
        if (offset == std::string::npos) throw std::runtime_error("Manifest fixture changed");
        manifest.replace(offset, before.size(), after);
        {
            std::ofstream output(invalidPath, std::ios::binary);
            if (!(output << manifest)) throw std::runtime_error("Cannot write manifest test fixture");
        }
        bool rejected = false;
        try {
            BuildingStream invalid(invalidPath, physics);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        if (!rejected) throw std::runtime_error("Invalid site-first manifest accepted");
    };
    reject(original, "GEFS_BUILDING 5", "GEFS_BUILDING 4");
    reject(original, "core none", "core 1 2 3 4");
    reject(original, "footprint_rect 12.000000 0.000000 20.000000 8.000000",
           "footprint_rect 12.000000 1.000000 20.000000 8.000000");
    reject(original, "chunk floor0 floor0.ogex 1", "chunk floor0 floor0.ogex 0");
    reject(original, "chunk shell shell.ogex 1", "rear_parallel 1 2 3\nchunk shell shell.ogex 1");
    const auto world = [](const Point& local) -> Point {
        return {1158 + local[1], 800 - local[0], 8.3 + local[2]};
    };
    BuildingStream stream(directory / "building.stream", physics, 30ms,
                          {{1158, 800, 8.3f}, -std::numbers::pi_v<float> / 2});
    const auto street = world({16, -4, 0});
    WaitForPosition(stream, street);
    if (stream.Level() != -1 || !stream.Resident("shell") || stream.Resident("floor0"))
        Fail("unexpected distant residency", street);

    const auto near = world({16, -1, 0});
    if (!stream.Update(near)) Fail("open-entry prefetch stalled sidewalk movement", near);
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (!stream.Resident("floor0")) {
        if (!stream.Update(near) || std::chrono::steady_clock::now() >= deadline)
            Fail("open-entry interior prefetch failed", near);
        std::this_thread::sleep_for(1ms);
    }
    if (!physics.Clear(world({16, -.6, 0}), world({16, .6, 0}), .25) ||
        physics.Clear(world({14, -.6, 0}), world({14, .6, 0}), .25))
        Fail("entry opening or neighboring facade collision is incorrect", near);

    const auto entry = world({16, .2, 0});
    WaitForPosition(stream, entry);
    if (stream.Level() != 0 || !physics.Supported(entry))
        Fail("library entrance is not resident and supported", entry);
    const auto center = world({16, 4, 0});
    const auto reading = world({9, 4, 0});
    const auto service = world({16, 10, 0});
    if (!physics.Clear(entry, center, .25) || !physics.Clear(center, reading, .25) ||
        !physics.Clear(center, service, .25) ||
        physics.Clear(world({13, 1, 0}), world({11, 1, 0}), .25))
        Fail("interior doorway or partition collision is incorrect", center);
    for (const auto& point : {center, reading, service}) {
        WaitForPosition(stream, point);
        if (stream.Level() != 0 || !physics.Supported(point))
            Fail("library room is not resident and supported", point);
    }

    BuildingVisibility visibility(directory / "building.visibility");
    const auto readingCell = visibility.FindCell("reading");
    if (!readingCell) throw std::runtime_error("Missing library reading visibility cell");
    std::array<int, 3> lights{};
    const auto* floor = stream.GetChunkScene("floor0");
    for (const auto& [key, weak] : floor->LightNodes) {
        const auto node = weak.lock();
        if (!node) throw std::runtime_error("Expired library light");
        const auto name = node->GetName();
        if (name.starts_with("lamp_landing0__")) ++lights[0];
        else if (name.starts_with("lamp_reading__")) ++lights[1];
        else if (name.starts_with("lamp_service__")) ++lights[2];
        else throw std::runtime_error("Library light has no owning visibility cell");
    }
    if (lights != std::array{4, 9, 4} || !visibility.FindCell("landing0") ||
        !visibility.FindCell("service"))
        throw std::runtime_error("Library light layout does not match the program");
    const BuildingVisibility::View view{{16, 4, 1.6}, {-1, 0, 0}, {0, 1, 0}, {0, 0, 1}, 1, 1};
    const auto mask = visibility.VisibleCells(view, [](const auto&) { return std::nullopt; });
    if (!mask[*readingCell]) throw std::runtime_error("Reading doorway did not expose its visibility cell");

    WaitForPosition(stream, entry);
    WaitForPosition(stream, world({16, -.2, 0}));
    WaitForPosition(stream, near);
    WaitForPosition(stream, street);
    if (stream.Level() != -1 || stream.Resident("floor0") || !stream.Resident("shell"))
        Fail("library interior did not unload after leaving", street);
    std::cout << "site_library placement=verified open_entry_prefetch=1 "
                 "round_trip=1 capsule_radius=0.25 visibility=1\n";
}

void CheckTwoFloorMarketHall(const std::filesystem::path& directory) {
    const auto manifest = directory / "building.stream";
    const auto entries = ReadEntries(manifest);
    std::ifstream index(manifest);
    std::string header, building;
    int version, floors;
    double width, depth, height;
    if (!(index >> header >> version >> building >> width >> depth >> height >> floors) ||
        header != "GEFS_BUILDING" || building != "building" || floors != 2 || height <= 0) {
        throw std::runtime_error("Expected a two-floor building manifest");
    }

    EmptyScenes scenes;
    WalkPhysics physics(scenes);
    BuildingStream stream(manifest, physics);
    const Point street{entries[1], -.2, 0};
    WaitForPosition(stream, street);
    const auto entryDoor = stream.DoorwayCenter("market_entry");
    if (stream.Level() != -1 || !stream.Resident("shell") || stream.Resident("floor0") ||
        !entryDoor || !stream.DoorwayOccupied("market_entry", {entries[1], 0, 0}, .14, 1.65) ||
        stream.DoorOpenness("market_entry") != 1 || stream.DoorTargetOpen("market_entry") != true) {
        Fail("market-hall street doorway did not load in its authored open state", street);
    }
    if (!stream.ToggleDoor("market_entry")) Fail("market-hall entry door was not interactive", street);
    stream.TickDoors(1);
    if (stream.DoorOpenness("market_entry") != 0 ||
        !stream.ToggleDoor("market_entry")) {
        Fail("market-hall entry doorway did not close and reopen", street);
    }
    stream.TickDoors(1);
    if (stream.DoorOpenness("market_entry") != 1 ||
        stream.DoorTargetOpen("market_entry") != true) {
        Fail("market-hall entry doorway did not restore its open state", street);
    }

    const Point inside{entries[1], .2, 0};
    WaitForPosition(stream, inside);
    if (stream.Level() != 0 || !stream.Resident("floor0") || !stream.Resident("floor1") ||
        !stream.Resident("stair0") || !physics.Supported(inside)) {
        Fail("market-hall floor 0 did not stream with its stair and overhead floor", inside);
    }

    const double stairX = entries[1] + .85;
    const int steps = static_cast<int>(std::ceil(height / .18));
    for (const int step : {0, steps / 3, 2 * steps / 3, steps - 2}) {
        const Point tread{stairX, 8 + (step + .5) * 5.6 / steps, (step + 1) * height / steps};
        WaitForPosition(stream, tread);
        if (stream.Level() != 0 || !stream.Resident("stair0") || !physics.Supported(tread)) {
            Fail("market-hall stair0 did not retain floor-0 streaming support", tread);
        }
    }

    const Point upperLanding{stairX, 13.6, height};
    WaitForPosition(stream, upperLanding);
    const auto upperDoor = stream.DoorwayCenter("lobby_front1_door_0");
    if (stream.Level() != 1 || !stream.Resident("floor0") || !stream.Resident("floor1") ||
        !stream.Resident("stair0") || !upperDoor ||
        stream.DoorOpenness("lobby_front1_door_0") != 1) {
        Fail("market-hall floor 1 or its doorway did not stream", upperLanding);
    }
    const double assemblyDoorX = (*upperDoor)[0];
    const Point assemblyDoorApproach{assemblyDoorX, 6.88, height};
    const Point assemblyDoorway{assemblyDoorX, (*upperDoor)[1], height};
    const Point assemblyRoomEntry{assemblyDoorX, 6.0, height};
    if (!stream.DoorwayOccupied("lobby_front1_door_0", assemblyDoorway, .11, 1.65))
        Fail("market-hall capsule probe is outside the upper doorway bounds", assemblyDoorway);
    if (!physics.Supported(assemblyDoorApproach))
        Fail("market-hall capsule probe has no support outside the upper doorway", assemblyDoorApproach);
    if (!physics.Supported(assemblyRoomEntry))
        Fail("market-hall capsule probe has no support inside the upper doorway", assemblyRoomEntry);
    if (!physics.Clear(assemblyDoorApproach, assemblyRoomEntry))
        Fail("market-hall upper assembly doorway blocked the capsule sweep", assemblyDoorApproach);
    if (!stream.ToggleDoor("lobby_front1_door_0")) {
        Fail("market-hall upper doorway did not toggle closed", upperLanding);
    }
    stream.TickDoors(1);
    if (stream.DoorOpenness("lobby_front1_door_0") != 0) {
        Fail("market-hall floor-1 doorway did not animate closed", upperLanding);
    }
    std::cout << "market_hall floors=2 route=street->floor0->stair0->floor1 levels=-1,0,1 "
                 "entry=market_entry open=1 floor0=resident stair0=resident floor1=resident "
                 "upper_door=lobby_front1_door_0 capsule_clear=1 x=" << assemblyDoorX
              << " state=closed\n";
}

void CheckPublicBuildingPair(const std::filesystem::path& market, const std::filesystem::path& library) {
    EmptyScenes scenes;
    WalkPhysics physics(scenes);
    {
        BuildingStream first(market / "building.stream", physics);
        const auto offset = first.Width() + 4;
        BuildingStream second(library / "building.stream", physics, 0ms,
                              {{static_cast<float>(offset), 0, 0}, 0});
        const auto marketX = ReadEntries(market / "building.stream")[1];
        const auto libraryX = offset + ReadEntries(library / "building.stream")[0];
        if (first.PreferredStreetEntryX() != first.FirstStreetEntryX() ||
            std::abs(second.PreferredStreetEntryX() + offset - libraryX) > .001) {
            Fail("public buildings did not retain their preferred entries", {libraryX, -.2, 0});
        }
        const Point marketOutside{marketX, -.2, 0}, libraryOutside{libraryX, -.2, 0};
        const Point marketInside{marketX, .2, 0}, libraryInside{libraryX, .2, 0};
        WaitForPosition(first, marketOutside);
        WaitForPosition(second, libraryOutside);
        const auto exteriorBodies = physics.BodyCount();
        if (first.DoorOpenness("market_entry") != 0 || second.DoorOpenness("library_entry") != 0 ||
            first.DoorOpenness("library_entry") || second.DoorOpenness("market_entry") ||
            !first.ToggleDoor("market_entry")) {
            Fail("public buildings did not retain independent entry doors", marketOutside);
        }
        first.TickDoors(1);
        if (second.DoorOpenness("library_entry") != 0 ||
            !physics.Clear({marketX, -.8, 0}, {marketX, .7, 0}) ||
            physics.Clear({libraryX, -.8, 0}, {libraryX, .7, 0}) ||
            !second.ToggleDoor("library_entry")) {
            Fail("opening the market changed the library entry", libraryOutside);
        }
        second.TickDoors(1);
        WaitForPosition(first, marketInside);
        WaitForPosition(second, libraryInside);
        // 12-26 furniture re-fit moved the library stacks; sample their actual footprint.
        // Legacy market stall counters stay at the bay centre (0..core_left=5.45)/2 = 2.725
        // (box x 2.245..3.205, first row y 1.72..2.28, z .04....87). The library
        // reading-room stacks row 8 occupies local x 19.70..20.12, y 7.63..9.37
        // (width 21.6), so the shelf probe runs across that depth at y 8.4.
        const double counterX = (first.Width() / 2 - 1.75) / 2;
        const Point counterStart{counterX, 1.3, 0}, counterEnd{counterX, 2.2, 0};
        const Point shelfStart{offset + second.Width() - 1.9, 8.4, 0};
        const Point shelfEnd{offset + second.Width() - 1.55, 8.4, 0};
        if (first.Level() != 0 || second.Level() != 0) {
            Fail("public buildings did not load their ground floors together", libraryInside);
        }
        if (physics.Clear(counterStart, counterEnd, .14)) {
            Fail("market stall counter did not load", libraryInside);
        }
        if (physics.Clear(shelfStart, shelfEnd, .14)) {
            Fail("library stacks did not load", libraryInside);
        }
        WaitForPosition(second, libraryOutside);
        if (second.Resident("floor0") || !first.Resident("floor0") ||
            !physics.Clear(shelfStart, shelfEnd, .14) || physics.Clear(counterStart, counterEnd, .14)) {
            Fail("unloading the library affected the market", libraryOutside);
        }
        WaitForPosition(first, marketOutside);
        if (physics.BodyCount() != exteriorBodies || !physics.Clear(counterStart, counterEnd, .14)) {
            Fail("public-building interiors remained after exit", marketOutside);
        }
    }
    if (physics.BodyCount() != 0) throw std::runtime_error("Public-building bodies survived destruction");
}

void CheckMixedBuildings(const std::filesystem::path& mixed, const std::filesystem::path& walkup) {
    EmptyScenes scenes;
    WalkPhysics physics(scenes);
    {
        const BuildingVisibility mixedGraph(mixed / "building.visibility");
        const BuildingVisibility walkupGraph(walkup / "building.visibility");
        BuildingStream first(mixed / "building.stream", physics, 25ms);
        const auto offset = static_cast<float>(first.Width() + 4);
        BuildingStream second(walkup / "building.stream", physics, 25ms, {{offset, 0, 0}, 0});
        const auto x0 = first.FirstStreetEntryX(), x1 = offset + second.FirstStreetEntryX();
        const Point outside0{x0, -.2, 0}, outside1{x1, -.2, 0};
        const Point inside0{x0, .2, 0}, inside1{x1, .2, 0};
        constexpr auto entry = "residential_entrance";
        WaitForPosition(first, outside0);
        WaitForPosition(second, outside1);
        const int exteriorBodies = physics.BodyCount();
        if (first.DoorOpenness(entry) != 0 || second.DoorOpenness(entry) != 1 ||
            second.DoorOpenness("shopfront_0")) {
            Fail("mixed-use and walk-up packages did not retain their authored door sets", outside1);
        }
        CheckEntryPrefetch(first, "shopfront_0", outside0, inside0, second, physics);
        second.ToggleDoor(entry);
        second.TickDoors(1);
        CheckEntryPrefetch(second, entry, outside1, inside1, first, physics);
        first.ToggleDoor("shopfront_0");
        second.ToggleDoor(entry);
        first.TickDoors(1);
        second.TickDoors(1);
        WaitForPosition(first, inside0);
        CheckDetailPrefetch(first, second, physics, mixedGraph, inside0, outside0);
        const auto before = first.GetChunkScene("floor0");
        const auto firstBodies = physics.BodyCount();
        WaitForPosition(second, inside1);
        CheckDetailPrefetch(second, first, physics, walkupGraph, inside1, outside1);
        if (!before || !second.Resident("floor0") || !second.Resident("floor1") ||
            !physics.Supported(inside1) ||
            !physics.Clear({x1, -.8, 0}, {x1, .7, 0}) ||
            physics.BodyCount() <= firstBodies || !second.ToggleDoor(entry)) {
            Fail("walk-up did not load at its single street entrance", inside1);
        }
        CheckChunkDrawTags(mixed, first);
        CheckChunkDrawTags(walkup, second);
        CheckAppearance(mixed, first, static_cast<float>(x0 + 3.6));
        CheckAppearance(walkup, second, static_cast<float>(x1));
        second.TickDoors(1);
        if (first.DoorOpenness("shopfront_0") != 1 || first.DoorOpenness(entry) != 0 ||
            physics.Clear({x1, -.8, 0}, {x1, .7, 0}) ||
            !physics.Clear({x0, -.8, 0}, {x0, .7, 0})) {
            Fail("walk-up door operation changed the other building", inside1);
        }
        WaitForPosition(second, outside1);
        if (second.Level() != -1 || second.ResidentCount() != 1 ||
            first.GetChunkScene("floor0") != before || physics.BodyCount() != firstBodies) {
            Fail("walk-up unload changed the other building's residency", outside1);
        }
        WaitForPosition(first, outside0);
        if (physics.BodyCount() != exteriorBodies) Fail("interior collision remained outside", outside0);
    }
    if (physics.BodyCount() != 0) throw std::runtime_error("Mixed building bodies survived destruction");
}

void DoorConsole(const std::filesystem::path& directory) {
    EmptyScenes scenes;
    WalkPhysics physics(scenes);
    BuildingStream stream(directory / "building.stream", physics);
    WaitForPosition(stream, {1, -1, 0});
    std::cout << "Commands: list, toggle <door-id>, quit\n";
    for (std::string command; std::cout << "> " << std::flush && std::cin >> command;) {
        if (command == "quit") return;
        if (command == "list") {
            for (const auto& id : stream.ResidentDoors()) {
                std::cout << id << ' ' << *stream.DoorOpenness(id) << '\n';
            }
        } else if (command == "toggle") {
            std::string id;
            if (!(std::cin >> id)) throw std::runtime_error("toggle requires a door ID");
            if (!stream.ToggleDoor(id)) {
                std::cerr << "Door is unknown or not loaded: " << id << '\n';
                continue;
            }
            for (int i = 0; i < 10; ++i) {
                stream.TickDoors(.1);
                std::cout << id << ' ' << *stream.DoorOpenness(id) << '\n';
                std::this_thread::sleep_for(100ms);
            }
        } else {
            std::cerr << "Unknown command: " << command << '\n';
        }
    }
}

void Walk(const std::filesystem::path& directory, std::chrono::milliseconds delay,
          bool requireRearEscape) {
    EmptyScenes scenes;
    WalkPhysics physics(scenes);
    const auto manifest = directory / "building.stream";
    std::ifstream routes(directory / "walks.txt");
    int routeCount = 0;
    int exteriorBodies = 0;
    int balconies = 0, topLevel = 0, rearEscapeRoutes = 0;
    bool shopCounterRoutes[2] = {false, false};
    bool shopOperatorRoutes[2] = {false, false};
    bool traversedHomes = false;
    size_t blocked = 0, samples = 0;
    std::weak_ptr<SceneObjectGeometry> lastInteriorGeometry;
    {
        BuildingStream stream(manifest, physics, delay);
        std::ifstream index(manifest);
        std::string header, building, core;
        int version, storeys;
        double width, depth, storeyHeight, stairLeft, stairRight, stairStart, stairEnd;
        if (!(index >> header >> version >> building >> width >> depth >> storeyHeight >> storeys >>
              core >> stairLeft >> stairRight >> stairStart >> stairEnd)) {
            throw std::runtime_error("Missing building dimensions");
        }
        std::string route;
        while (routes >> route) {
            size_t count;
            if (!(routes >> count) || count < 2) throw std::runtime_error("Invalid route " + route);
            Point from{};
            const auto update = [&](const Point& next, bool haveFrom) {
                const auto deadline = std::chrono::steady_clock::now() + 10s;
                while (!stream.Update(next)) {
                    if (haveFrom && !physics.Supported(from)) {
                        Fail(route + ": source support lost before target is ready", from);
                    }
                    if (stream.Level() == -1 && stream.ResidentCount() > 1) {
                        Fail(route + ": partially loaded interior published at the street entrance", next);
                    }
                    ++blocked;
                    if (std::chrono::steady_clock::now() >= deadline) {
                        Fail(route + ": streaming transition did not complete", next);
                    }
                    std::this_thread::sleep_for(1ms);
                }
                if (!physics.Supported(next)) Fail(route + ": no supporting collision", next);
                if (haveFrom && !physics.Clear(from, next)) Fail(route + ": obstructed sweep", next);
                from = next;
                ++samples;
            };
            const auto segment = [&](const Point& to) {
                const auto start = from;
                const auto distance = std::hypot(to[0] - start[0], to[1] - start[1]);
                const auto steps = std::max(1, static_cast<int>(std::ceil(distance / .10)));
                for (int step = 1; step <= steps; ++step) {
                    const double t = static_cast<double>(step) / steps;
                    update({std::lerp(start[0], to[0], t), std::lerp(start[1], to[1], t),
                            std::lerp(start[2], to[2], t)}, true);
                }
            };
            for (size_t i = 0; i < count; ++i) {
                Point point;
                if (!(routes >> point[0] >> point[1] >> point[2])) {
                    throw std::runtime_error("Truncated route " + route);
                }
                if (i == 0) {
                    update(point, false);
                    if (routeCount == 0) exteriorBodies = physics.BodyCount();
                    if (route == "outside" && physics.Clear({.5, -.5, 0}, {.5, .5, 0})) {
                        Fail("solid facade did not block a sweep", {.5, 0, 0});
                    }
                } else {
                    // A step-up moves vertically before moving forward; a step-down reverses it.
                    if (point[2] > from[2]) segment({from[0], from[1], point[2]});
                    segment({point[0], point[1], from[2]});
                    if (point[2] < from[2]) segment(point);
                }
                topLevel = std::max(topLevel, stream.Level());
                const double storey = point[2] / storeyHeight;
                if (point[0] > stairLeft && point[0] < stairRight &&
                    point[1] > stairStart && point[1] < stairEnd &&
                    std::abs(storey - std::round(storey)) > .01) {
                    const bool topFlight = std::floor(storey) + 2 == storeys;
                    const double expected = topFlight ? storeys * storeyHeight - .18
                                                      : point[2] + storeyHeight - .23;
                    const auto ceiling = physics.CeilingZ(point, expected + .08);
                    if (!ceiling || std::abs(*ceiling - expected) > .08) {
                        Fail(route + ": missing ceiling above stair tread", point);
                    }
                }
                const bool onStreet = point[1] < -.75 && std::abs(point[2]) < .025;
                const bool onBalcony = point[1] < -.75 && !onStreet;
                if (onStreet && (stream.Level() != -1 || stream.ResidentCount() != 1)) {
                    Fail(route + ": exterior retained interior chunks", point);
                }
                if (onStreet && physics.BodyCount() != exteriorBodies) {
                    Fail(route + ": exterior retained interior rigid bodies", point);
                }
                if (onStreet && !lastInteriorGeometry.expired()) {
                    Fail(route + ": exterior retained an interior mesh", point);
                }
                if (onBalcony) {
                    if (stream.Level() <= 0 ||
                        physics.Clear(point, {point[0], point[1] - 1, point[2]})) {
                        Fail(route + ": balcony lost its floor or guardrail collision", point);
                    }
                    ++balconies;
                }
                if (onBalcony || (point[1] > 1 && point[1] < 6.5)) {
                    const int level = stream.Level();
                    const auto* floor = stream.GetChunkScene("floor" + std::to_string(level));
                    const auto detail = "detail" + std::to_string(level);
                    const auto deadline = std::chrono::steady_clock::now() + 10s;
                    while (!stream.Resident(detail) && std::chrono::steady_clock::now() < deadline) {
                        std::this_thread::sleep_for(1ms);
                        if (!stream.Update(point)) Fail("lost collision at a stationary waypoint", point);
                    }
                    if (route.starts_with("shop") && !physics.CeilingZ(point, point[2] + storeyHeight)) {
                        Fail(route + ": missing ceiling above shop", point);
                    }
                    const bool upperFloor = level + 1 < storeys;
                    int stairChunks = 0;
                    for (int flight = std::max(0, level - 1); flight <= level + 1 && flight + 1 < storeys; ++flight) {
                        if (!stream.Resident("stair" + std::to_string(flight))) {
                            Fail(route + ": adjacent stair was not loaded with the floor", point);
                        }
                        ++stairChunks;
                    }
                    if (level < 0 || !floor || !stream.Resident(detail) ||
                        (upperFloor && !stream.Resident("floor" + std::to_string(level + 1))) ||
                        stream.ResidentCount() != (upperFloor ? 4 : 3) + stairChunks || floor->Geometries.empty()) {
                        Fail(route + ": incorrect residency at a room waypoint", point);
                    }
                    lastInteriorGeometry = floor->Geometries.begin()->second;
                }
            }
            if (route == "rear_escape") {
                if (stream.Level() != -1 || stream.ResidentCount() != 1 ||
                    physics.BodyCount() != exteriorBodies) {
                    Fail("rear discharge retained interior packages", from);
                }
                ++rearEscapeRoutes;
            }
            if (route == "shop_counter0" || route == "shop_counter1") {
                const int shop = route.back() - '0';
                if (shopCounterRoutes[shop]) throw std::runtime_error("Duplicate shop counter route");
                shopCounterRoutes[shop] = true;
            }
            if (route == "shop_operator0" || route == "shop_operator1") {
                const int shop = route.back() - '0';
                if (shopOperatorRoutes[shop]) throw std::runtime_error("Duplicate shop operator route");
                shopOperatorRoutes[shop] = true;
            }
            if (route == "all_stairs_and_homes") traversedHomes = true;
            ++routeCount;
        }
        const int counters = static_cast<int>(shopCounterRoutes[0]) + static_cast<int>(shopCounterRoutes[1]);
        const int operators = static_cast<int>(shopOperatorRoutes[0]) + static_cast<int>(shopOperatorRoutes[1]);
        if (!traversedHomes || (counters != 0 && counters != 2) ||
            operators != counters ||
            (version == 1 && routeCount != 4 + rearEscapeRoutes + counters + operators) || rearEscapeRoutes > 1 ||
            (requireRearEscape && rearEscapeRoutes != 1) ||
            topLevel != storeys - 1 || balconies != (version == 1 ? 2 * topLevel : 0) ||
            stream.ReleaseCount() == 0 || stream.ResidentCount() != 1 ||
            stream.PeakResidentCount() > 10 || (delay > 0ms && blocked == 0)) {
            throw std::runtime_error("Incomplete walk coverage or residency invariant failed");
        }
        std::cout << "routes=" << routeCount << " samples=" << samples
                  << " balconies=" << balconies << " rear_escape=" << rearEscapeRoutes
                  << " waits=" << blocked
                  << " loaded=" << stream.LoadCount()
                  << " released=" << stream.ReleaseCount()
                  << " peak_chunks=" << stream.PeakResidentCount()
                  << " exterior_chunks=" << stream.ResidentCount() << '\n';
    }
    if (physics.BodyCount() != 0) throw std::runtime_error("Unloaded bodies are still live");
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string_view(argv[2]) == "--check-interactive-doors") {
            CheckInteractiveEntrances(argv[1]);
            return 0;
        }
        if (argc == 3 && std::string_view(argv[2]) == "--check-building-instances") {
            CheckBuildingInstances(argv[1]);
            return 0;
        }
        if (argc == 3 && std::string_view(argv[2]) == "--check-baked-lighting") {
            CheckBakedLighting(argv[1]);
            return 0;
        }
        if (argc == 3 && std::string_view(argv[2]) == "--check-interior-proxy") {
            CheckInteriorProxy(argv[1]);
            return 0;
        }
        if (argc == 3 && std::string_view(argv[2]) == "--check-interior-map") {
            CheckInteriorMap(argv[1]);
            return 0;
        }
        if (argc == 3 && std::string_view(argv[2]) == "--check-interior-map-lazy") {
            CheckInteriorMapLazy(argv[1]);
            return 0;
        }
        if (argc == 3 && std::string_view(argv[2]) == "--check-residential-floors") {
            CheckResidentialFloors(argv[1]);
            return 0;
        }
        if (argc == 3 && std::string_view(argv[2]) == "--check-residential-instances") {
            CheckResidentialInstances(argv[1]);
            return 0;
        }
        if (argc == 3 && std::string_view(argv[2]) == "--check-two-floor-market-hall") {
            CheckTwoFloorMarketHall(argv[1]);
            return 0;
        }
        if (argc == 3 && std::string_view(argv[2]) == "--check-site-first-library") {
            CheckSiteFirstLibrary(argv[1]);
            return 0;
        }
        if (argc == 3 && std::string_view(argv[2]) == "--check-market-route") {
            CheckPublicRoute(argv[1], false);
            return 0;
        }
        if (argc == 3 && std::string_view(argv[2]) == "--check-library-route") {
            CheckLibrary(argv[1], false);
            return 0;
        }
        if (argc == 3 && std::string_view(argv[2]) == "--check-market-linear") {
            CheckLinearMarket(argv[1], true);
            return 0;
        }
        if (argc == 3 && std::string_view(argv[2]) == "--check-market-linear-open") {
            CheckLinearMarket(argv[1], false);
            return 0;
        }
        if (argc == 3 && std::string_view(argv[2]) == "--check-market-linear-instances") {
            CheckLinearMarketInstances(argv[1]);
            return 0;
        }
        if (argc == 3 && std::string_view(argv[2]) == "--check-library-closed") {
            CheckLibrary(argv[1], true);
            return 0;
        }
        if (argc == 3 && std::string_view(argv[2]) == "--check-library-instances") {
            CheckLibraryInstances(argv[1]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[2]) == "--check-public-building-pair") {
            CheckPublicBuildingPair(argv[1], argv[3]);
            return 0;
        }
        if (argc == 4 && std::string_view(argv[2]) == "--check-mixed-buildings") {
            CheckMixedBuildings(argv[1], argv[3]);
            return 0;
        }
        if (argc == 3 && std::string_view(argv[2]) == "--door-console") {
            DoorConsole(argv[1]);
            return 0;
        }
        if (argc < 2 || argc > 4 || (argc == 4 && std::string_view(argv[3]) != "--require-rear-escape")) {
            throw std::runtime_error(
                "Usage: CityBuildingWalk <generated-directory> "
                "[--door-console | --check-interactive-doors | --check-building-instances | "
                "--check-interior-proxy | --check-interior-map | --check-interior-map-lazy | "
                "--check-site-first-library | "
                "--check-two-floor-market-hall | --check-market-route | --check-library-route | "
                "--check-mixed-buildings <walkup-directory> | "
                "[load-delay-ms] [--require-rear-escape]]");
        }
        const int delay = argc >= 3 ? std::stoi(argv[2]) : 0;
        if (delay < 0 || delay > 500) throw std::runtime_error("Delay must be 0..500 ms");
        Walk(argv[1], std::chrono::milliseconds(delay), argc == 4);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
