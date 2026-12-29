#include "CityBuildingPreview.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "BuildingStream.hpp"
#include "BuildingMaterials.hpp"
#include "BuildingVisibility.hpp"
#include "InteriorMapVisibility.hpp"
#include "Bullet/BulletPhysicsManager.hpp"
#include "SceneManager.hpp"
#include "cbuffer.h"

using namespace My;

namespace {
using Point = BuildingStream::Point;
using Clock = std::chrono::steady_clock;
constexpr double kRadius = .14, kHeight = 1.65;
constexpr double kDoorwayClearance = kRadius + .18;
constexpr float kVerticalFov = 1.23f;
constexpr float kBakedSunTilt = .65f, kBakedSunAzimuth = -.4f;

enum class LightingView { Normal, Material, Direct, Bounce };

LightingView PreviewLightingView() {
    const auto* setting = std::getenv("GEFS_CITY_LIGHTING_VIEW");
    const std::string_view view = setting ? setting : "";
    if (view == "material") return LightingView::Material;
    if (view == "direct") return LightingView::Direct;
    if (view == "bounce") return LightingView::Bounce;
    return LightingView::Normal;
}

float PreviewSunAngle(const char* setting, float fallback, float low, float high) {
    const auto* value = std::getenv(setting);
    if (!value) return fallback;
    char* end = nullptr;
    const float degrees = std::strtof(value, &end);
    return end != value && *end == '\0' && std::isfinite(degrees) && degrees >= low && degrees <= high
        ? degrees * (static_cast<float>(PI) / 180.f) : fallback;
}

class PreviewPhysics final : public BulletPhysicsManager {
   public:
    explicit PreviewPhysics(ISceneManager& scenes) : BulletPhysicsManager(scenes) {
        Initialize();
    }
    ~PreviewPhysics() override { Finalize(); }

    std::optional<double> Ground(const Point& point) const {
        const auto [x, y, z] = point;
        const btVector3 from{x, y, z + .24}, to{x, y, z - .24};
        btCollisionWorld::ClosestRayResultCallback hit(from, to);
        m_btDynamicsWorld->rayTest(from, to, hit);
        if (!hit.hasHit() || hit.m_hitNormalWorld.z() < .95) return std::nullopt;
        return hit.m_hitPointWorld.z();
    }

    bool Clear(const Point& from, const Point& to) const {
        const btCapsuleShapeZ capsule(kRadius, kHeight - 2 * kRadius);
        const auto at = [](const Point& p) {
            return btTransform(btQuaternion::getIdentity(),
                               {p[0], p[1], p[2] + kHeight / 2 + .025});
        };
        const auto a = at(from), b = at(to);
        btCollisionWorld::ClosestConvexResultCallback hit(a.getOrigin(), b.getOrigin());
        m_btDynamicsWorld->convexSweepTest(&capsule, a, b, hit);
        return !hit.hasHit();
    }
};

struct Binding {
    std::weak_ptr<SceneGeometryNode> source;
    std::shared_ptr<SceneGeometryNode> draw;
    size_t building;
    const std::vector<size_t>* cells;
    std::string chunk;
};

struct LightBinding {
    std::shared_ptr<SceneLightNode> draw;
    size_t building;
    std::optional<size_t> cell;
    Point position;
    LightType type;
};

std::shared_ptr<Image> FlatImage(std::array<uint8_t, 4> rgba, uint32_t size = 1) {
    auto image = std::make_shared<Image>();
    image->Width = image->Height = size;
    image->bitcount = 32;
    image->bitdepth = 8;
    image->pitch = size * rgba.size();
    image->data_size = size * image->pitch;
    image->pixel_format = PIXEL_FORMAT::RGBA8;
    image->data = new uint8_t[image->data_size];
    for (size_t offset = 0; offset < image->data_size; offset += rgba.size()) {
        std::ranges::copy(rgba, image->data + offset);
    }
    image->mipmaps.emplace_back(size, size, image->pitch, 0, image->data_size);
    return image;
}

std::shared_ptr<SceneObjectSkyBox> PreviewSky(bool night) {
    auto sky = std::make_shared<SceneObjectSkyBox>();
    const auto backdrop = night ? FlatImage({8, 12, 22, 255}, 2) : FlatImage({96, 123, 151, 255}, 2);
    const auto ambient = FlatImage({103, 103, 103, 255});
    const auto reflection = FlatImage({64, 64, 64, 255}, 2);
    for (uint32_t face = 0; face < 6; ++face) {
        sky->GetTexture(face).SetTextureImage(backdrop);
        sky->GetTexture(6 + face).SetTextureImage(ambient);
        sky->GetTexture(12 + face).SetTextureImage(reflection);
    }
    return sky;
}

void PrepareMesh(SceneObjectMesh& mesh) {
    // The sample exports position/normal only. Supply the unused UVs and a
    // valid tangent basis for the Viewer's fixed PBR vertex layout.
    if (mesh.GetVertexPropertiesCount() != 2) return;
    const auto& normals = mesh.GetVertexPropertyArray(1);
    if (normals.GetAttributeName() != "normal" || normals.GetDataType() != VertexDataType::kVertexDataTypeFloat3) return;
    const size_t count = normals.GetVertexCount();
    const auto* normal = static_cast<const float*>(normals.GetData());
    auto* tangents = new uint8_t[count * 3 * sizeof(float)];
    for (size_t i = 0; i < count; ++i) {
        const auto n = normal + 3 * i;
        const std::array<float, 3> tangent = std::abs(n[2]) < .9f
            ? std::array<float, 3>{-n[1], n[0], 0}
            : std::array<float, 3>{0, -n[2], n[1]};
        std::memcpy(tangents + i * sizeof(tangent), tangent.data(), sizeof(tangent));
    }
    mesh.AddVertexArray(SceneObjectVertexArray("texcoord", 0, VertexDataType::kVertexDataTypeFloat2,
                                               new uint8_t[count * 2 * sizeof(float)]{}, count * 2));
    mesh.AddVertexArray(SceneObjectVertexArray("tangent", 0, VertexDataType::kVertexDataTypeFloat3,
                                               tangents, count * 3));
}

void AddChunk(Scene& scene, const Scene& chunk, size_t building, const std::string& id,
              const std::optional<BuildingVisibility>& visibility,
              BuildingMaterials& materials, std::vector<Binding>& bindings,
              const BuildingMaterials::Lightmaps& lightmaps, const std::array<float, 4>& bakeScales,
              const BuildingMaterials::DoorWindowPatch& doorWindow,
              bool occludeDaylight, bool withoutAmbient, bool emitFixtures, bool materialOnly,
              bool includeProxy, uint32_t interiorMapFloors, size_t& mappedPortals,
              const BuildingStream::Placement& placement) {
    const auto chunkKey = std::to_string(building) + ":" + id;
    const auto prefix = chunkKey + ":";
    // Package-local names repeat between instances. The draw nodes use
    // namespaced keys and borrow the loaded meshes, not the physics nodes.
    for (const auto& [key, geometry] : chunk.Geometries) {
        if (const auto mesh = geometry->GetMesh().lock()) PrepareMesh(*mesh);
        scene.Geometries.emplace(prefix + key, geometry);
        if (scene.RenderStream) scene.RenderGeometryChunks.emplace(prefix + key, chunkKey);
    }
    for (const auto& [key, material] : chunk.Materials) {
        materials.PrepareChunkMaterial(*material);
        if (materialOnly) material->SetEmissionScale(1.f);
        else if (key == "mat_fixture_diffuser") material->SetEmissionScale(emitFixtures ? .7f : 0.f);
        scene.Materials.emplace(prefix + key, material);
    }

    for (const auto& [key, weak] : chunk.GeometryNodes) {
        const auto node = weak.lock();
        if (!node) continue;
        const bool proxy = node->GetName().starts_with("node_proxy_");
        if (proxy && !includeProxy) continue;
        const bool interiorMapNode = node->GetName().starts_with("node_interior_map_");
        const auto portalMaterial = interiorMapNode ? chunk.Materials.find(node->GetMaterialRef(0))
                                                    : chunk.Materials.end();
        const std::string mapMaterial = portalMaterial != chunk.Materials.end()
            ? portalMaterial->second->GetName() : node->GetMaterialRef(0);
        const auto* interiorMap = interiorMapNode ? materials.FindInteriorMap(mapMaterial) : nullptr;
        if (interiorMapNode &&
            (portalMaterial == chunk.Materials.end() || !interiorMap ||
             !materials.PrepareInteriorMap(*portalMaterial->second, interiorMapFloors))) {
            continue;
        }
        const auto name = prefix + node->GetName();
        auto draw = std::make_shared<SceneGeometryNode>(name);
        draw->SetVisibility(node->Visible());
        draw->SetIfCastShadow(!proxy && !interiorMapNode && node->CastShadow());
        draw->SetIfMotionBlur(false);
        draw->SetPhysicsEnabled(false);
        const auto* cells = visibility ? visibility->BatchCells(id, node->GetName()) : nullptr;
        const bool interior = (id != "shell" || proxy || interiorMapNode) &&
                              (proxy || interiorMapNode || !cells ||
                               std::ranges::find(*cells, 0) == cells->end());
        draw->SetEnvironmentLightScale(withoutAmbient ? 0.f : occludeDaylight && interior ? .14f : 1.f, 1.f);
        draw->AddSceneObjectRef(prefix + node->GetSceneObjectRef());
        const auto mesh = chunk.GetGeometry(node->GetSceneObjectRef())->GetMesh().lock();
        if (interior && lightmaps[0] && mesh->GetVertexPropertiesCount() >= 4 &&
            mesh->GetVertexPropertyArray(2).GetDataType() == VertexDataType::kVertexDataTypeFloat4) {
            draw->SetBakedLighting(lightmaps, bakeScales);
            if (doorWindow.texture && bakeScales[0] > 0.f && (id == "floor0" || id == "detail0")) {
                draw->SetDoorWindowMap(doorWindow.texture);
            }
        }
        size_t materialCount = 0;
        for (size_t group = 0; group < mesh->GetIndexGroupCount(); ++group) {
            materialCount = std::max(materialCount, size_t(mesh->GetIndexArray(group).GetMaterialIndex()) + 1);
        }
        for (size_t i = 0; i < materialCount; ++i) {
            const auto key = node->GetMaterialRef(i);
            draw->AddMaterialRef(chunk.Materials.contains(key) ? prefix + key : key);
        }
        if (interiorMapNode) {
            ++mappedPortals;
            draw->SetInteriorMap(
                {static_cast<float>(placement.origin[0]),
                 static_cast<float>(placement.origin[1]),
                 static_cast<float>(placement.origin[2])},
                std::cos(placement.yawRadians), std::sin(placement.yawRadians),
                interiorMap->boxMin, interiorMap->boxMax, interiorMap->halfTexelInset);
        }
        scene.GeometryNodes.emplace(prefix + key, draw);
        scene.LUT_Name_GeometryNode.emplace(name, draw);
        bindings.push_back({node, draw, building, cells, id});
        scene.SceneGraph->AppendChild(std::move(draw));
    }
}

void AddInteriorLights(Scene& scene, const Scene& chunk, size_t building, const std::string& id,
                       const std::optional<BuildingVisibility>& visibility,
                       std::vector<LightBinding>& bindings, bool ignoreCells = false) {
    for (const auto& [key, weak] : chunk.LightNodes) {
        const auto node = weak.lock();
        if (!node) continue;
        const auto source = chunk.GetLight(node->GetSceneObjectRef());
        const auto name = node->GetName();
        if (!source || !name.starts_with("lamp_")) continue;
        const auto unique = std::to_string(building) + ":" + id + ":" + std::string(name);
        auto draw = std::make_shared<SceneLightNode>(unique);
        draw->SetRuntimeTransform(*node->GetCalculatedTransform());
        draw->AddSceneObjectRef(unique);
        draw->SetIfCastShadow(false);
        scene.Lights.emplace(unique, source);
        scene.LightNodes.emplace(unique, draw);
        const std::string_view fixture = std::string_view(name).substr(5);
        const auto cell = fixture.substr(0, fixture.find("__"));
        Vector3f p{0, 0, 0};
        TransformCoord(p, *draw->GetCalculatedTransform());
        const auto type = source->GetType();
        bindings.push_back({draw, building,
                            ignoreCells || !visibility ? std::nullopt : visibility->FindCell(cell),
                            {p[0], p[1], p[2]},
                            type == SceneObjectType::kSceneObjectTypeLightSpot ? LightType::Spot :
                            type == SceneObjectType::kSceneObjectTypeLightArea ? LightType::Area : LightType::Omni});
        scene.SceneGraph->AppendChild(std::move(draw));
    }
}
}  // namespace

struct CityBuildingPreview::State {
    using Point = BuildingStream::Point;
    SceneManager& scenes;
    PreviewPhysics physics;
    std::array<std::optional<BuildingVisibility>, 2> visibility;
    std::array<std::unique_ptr<BuildingStream>, 2> buildings;
    std::array<BuildingMaterials, 2> materials;
    std::array<BuildingMaterials::Lightmaps, 2> lightmaps;
    std::array<BuildingMaterials::DoorWindowPatch, 2> doorWindows;
    std::array<BuildingVisibility::Mask, 2> masks;
    std::array<BuildingVisibility::View, 2> views{};
    std::array<std::map<int, std::pair<int, bool>>, 2> tracedDetailCandidates;
    std::array<std::vector<std::string>, 2> visible;
    std::shared_ptr<SceneCameraNode> camera;
    std::vector<Binding> bindings;
    std::vector<LightBinding> lightBindings;
    std::vector<const LightBinding*> visibleLamps;
    Clock::time_point lastTick = Clock::now();
    double pendingStructuralAttachMs = 0;
    double pendingViewerFrameGapMs = 0;
    Point foot{0, -2.0, 0};
    std::optional<Point> pendingMove;
    double yaw = 0, pitch = 0;
    double previousYaw = 0, previousPitch = 0, previousAspect = -1;
    Point previousFoot{};
    const bool traceVisibility = std::getenv("GEFS_TRACE_CITY_VISIBILITY") != nullptr;
    const bool incrementalGeometry = std::getenv("GEFS_DISABLE_CITY_INCREMENTAL") == nullptr;
    const bool traceTiming = std::getenv("GEFS_TRACE_CITY_TIMING") != nullptr;
    const bool prefetchDetail = incrementalGeometry && std::getenv("GEFS_CITY_DETAIL_PREFETCH");
    const bool traceDetail = std::getenv("GEFS_TRACE_CITY_DETAIL_PREFETCH") != nullptr;
    const LightingView lightingView = PreviewLightingView();
    const bool lightInteriors = std::getenv("GEFS_DISABLE_CITY_INTERIOR_LIGHTS") == nullptr;
    const bool emitFixtures = lightingView == LightingView::Normal &&
                              lightInteriors && std::getenv("GEFS_DISABLE_CITY_FIXTURE_EMISSION") == nullptr;
    const bool occludeDaylight = std::getenv("GEFS_CITY_UNOCCLUDED_DAYLIGHT") == nullptr;
    const bool shadowInteriors = std::getenv("GEFS_DISABLE_CITY_INTERIOR_SHADOWS") == nullptr;
    const bool interiorMapping = std::getenv("GEFS_CITY_INTERIOR_MAPPING") != nullptr;
    const bool traceInteriorMapLoad = std::getenv("GEFS_TRACE_CITY_INTERIOR_MAP_LOAD") != nullptr;
    const bool requestAreaShadow = std::getenv("GEFS_CITY_AREA_SHADOW_PILOT") != nullptr;
    bool areaShadowEnabled = false;
    const bool night = std::getenv("GEFS_CITY_NIGHT") != nullptr;
    const std::shared_ptr<SceneObjectSkyBox> sky = PreviewSky(night);
    const bool windowSky = std::getenv("GEFS_DISABLE_CITY_WINDOW_SKY") == nullptr;
    const bool bouncedLight = std::getenv("GEFS_DISABLE_CITY_BOUNCE") == nullptr;
    const bool directSun = std::getenv("GEFS_DISABLE_CITY_SUN") == nullptr &&
                           !night;
    const float sunTilt = PreviewSunAngle("GEFS_CITY_SUN_TILT_DEG", kBakedSunTilt, 0.f, 89.f);
    const float sunAzimuth = PreviewSunAngle("GEFS_CITY_SUN_AZIMUTH_DEG", kBakedSunAzimuth, -180.f, 180.f);
    BuildingStream* timedBuilding = nullptr;
    std::string timedDoor;
    Clock::time_point doorRequest;
    size_t tracedVisible = 0, tracedTotal = 0;
    size_t tracedLamps = size_t(-1), tracedActiveLamps = size_t(-1);
    std::array<int, 2> tracedLevels{-2, -2};
    std::array<int, 2> tracedProxy{-1, -1};
    std::array<int, 2> tracedInteriorMap{-1, -1};
    std::array<size_t, 2> tracedInteriorMapLoaded{size_t(-1), size_t(-1)};
    std::array<size_t, 2> tracedInteriorMapReads{size_t(-1), size_t(-1)};
    bool tracedAreaShadow = false;
    std::array<double, 2> tracedDoorOpenness{-1., -1.};
    bool initialized = false;

    State(SceneManager& manager, const std::filesystem::path& first,
          const std::filesystem::path& second)
        : scenes(manager), physics(manager),
          materials{BuildingMaterials(first.parent_path()), BuildingMaterials(second.parent_path())} {
        for (size_t i = 0; i < materials.size(); ++i) {
            lightmaps[i] = materials[i].LoadLightmaps();
            if (lightmaps[i][0] && !std::getenv("GEFS_DISABLE_CITY_DOOR_WINDOW")) {
                doorWindows[i] = materials[i].LoadDoorWindowPatch(lightmaps[i][0]->GetTextureImage()->Width);
            }
        }
        buildings[0] = std::make_unique<BuildingStream>(first, physics);
        foot[0] = buildings[0]->PreferredStreetEntryX();
        // Each preview package extends its sidewalk two metres past either lot line.
        const auto spacing = static_cast<float>(buildings[0]->Width() + 4);
        buildings[1] = std::make_unique<BuildingStream>(second, physics, std::chrono::milliseconds{},
                                                       BuildingStream::Placement{{spacing, 0, 0}, 0});
        if (std::getenv("GEFS_DISABLE_CITY_VISIBILITY")) return;
        const std::array manifests{first, second};
        for (size_t i = 0; i < manifests.size(); ++i) {
            auto path = manifests[i];
            path.replace_extension(".visibility");
            if (!std::filesystem::exists(path)) continue;
            try {
                visibility[i].emplace(path);
            } catch (const std::runtime_error& error) {
                std::cerr << "CITY_VIEWER " << path << ": " << error.what() << "; drawing all resident batches\n";
            }
        }
    }

    bool Stream(const Point& at) {
        bool ready = true;
        for (auto& building : buildings) {
            if (!building->Update(at, BuildingStream::EntryVisibility::KeepWhileOpen)) ready = false;
            pendingStructuralAttachMs += building->LastUpdateAttachMs();
        }
        return ready;
    }

    void UpdateView() {
        if (!camera) return;
        const Vector3f eye{static_cast<float>(foot[0]), static_cast<float>(foot[1]),
                           static_cast<float>(foot[2] + 1.57)};
        Matrix4X4f position;
        MatrixTranslation(position, eye);
        camera->SetRuntimeTransform(position);
        camera->SetTarget(eye + Vector3f{static_cast<float>(std::sin(yaw) * std::cos(pitch)),
                                         static_cast<float>(std::cos(yaw) * std::cos(pitch)),
                                         static_cast<float>(std::sin(pitch))});
    }

    void UpdateVisibility(double aspect) {
        const Point eye{foot[0], foot[1], foot[2] + 1.57};
        const Point forward{std::sin(yaw) * std::cos(pitch), std::cos(yaw) * std::cos(pitch), std::sin(pitch)};
        const Point right{std::cos(yaw), -std::sin(yaw), 0};
        const Point up{-std::sin(yaw) * std::sin(pitch), -std::cos(yaw) * std::sin(pitch), std::cos(pitch)};
        const double vertical = std::tan(kVerticalFov / 2);
        for (size_t i = 0; i < buildings.size(); ++i) {
            if (!visibility[i]) continue;
            const auto start = traceVisibility ? Clock::now() : Clock::time_point{};
            const auto& building = *buildings[i];
            const auto origin = building.WorldToLocal(eye);
            const auto direction = [&](const Point& vector) {
                const auto end = building.WorldToLocal({eye[0] + vector[0], eye[1] + vector[1], eye[2] + vector[2]});
                return Point{end[0] - origin[0], end[1] - origin[1], end[2] - origin[2]};
            };
            const BuildingVisibility::View view{origin, direction(forward), direction(right), direction(up),
                                                vertical * aspect, vertical};
            views[i] = view;
            auto next = visibility[i]->VisibleCells(view, [&](const auto& door) { return building.DoorOpenness(door); });
            if (traceVisibility && next != masks[i]) {
                const auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
                std::cout << "CITY_VISIBILITY building=" << i << " cells=" << std::ranges::count(next, true)
                          << '/' << next.size() << " query_us=" << us << '\n';
            }
            masks[i] = std::move(next);
        }
        previousFoot = foot;
        previousYaw = yaw;
        previousPitch = pitch;
        previousAspect = aspect;
    }

    int DetailPriority(size_t i, int level) const {
        const auto& building = *buildings[i];
        if (!visibility[i] || building.Level() < 0 || level <= 0 ||
            !building.Resident("floor" + std::to_string(level))) return 0;
        return visibility[i]->DetailPriority("detail" + std::to_string(level), views[i], masks[i],
                                             [&](const auto& door) { return building.DoorOpenness(door); });
    }

    void RefreshDetailPriority() {
        if (!prefetchDetail) return;
        for (size_t i = 0; i < buildings.size(); ++i) {
            if (const auto level = buildings[i]->PrefetchedLevel()) {
                buildings[i]->SetDetailPrefetchPriority(DetailPriority(i, *level) > 0);
            }
        }
    }

    void ScheduleDetail() {
        if (!prefetchDetail && !traceDetail) return;
        bool busy = false;
        struct Candidate { size_t building; int level, priority; };
        std::vector<Candidate> candidates;
        for (size_t i = 0; i < buildings.size(); ++i) {
            auto& building = *buildings[i];
            busy |= building.PrefetchedLevel().has_value();
            std::map<int, std::pair<int, bool>> observed;
            for (int level = building.Level() - 1; level <= building.Level() + 1; ++level) {
                const int priority = DetailPriority(i, level);
                if (!priority) continue;
                const bool resident = building.Resident("detail" + std::to_string(level));
                if (traceDetail) {
                    observed.emplace(level, std::pair{priority, resident});
                    const auto previous = tracedDetailCandidates[i].find(level);
                    if (previous == tracedDetailCandidates[i].end() || previous->second != observed.at(level)) {
                        std::cout << "CITY_DETAIL candidate building=" << i << " chunk=detail" << level
                                  << " priority=" << priority << " resident=" << resident
                                  << " level=" << building.Level() << '\n';
                    }
                }
                if (level != building.Level() && !resident) candidates.push_back({i, level, priority});
            }
            if (traceDetail) tracedDetailCandidates[i] = std::move(observed);
        }
        if (!prefetchDetail || busy) return;
        std::ranges::stable_sort(candidates, std::greater{}, &Candidate::priority);
        for (const auto& [i, level, priority] : candidates) {
            constexpr size_t fileLimit = 1024 * 1024, meshLimit = 512 * 1024;
            if (buildings[i]->PrefetchDetail(level, *visibility[i], fileLimit, meshLimit)) break;
        }
    }

    void SyncDraw() {
        visibleLamps.clear();
        for (const auto& lamp : lightBindings) {
            const auto& mask = masks[lamp.building];
            lamp.draw->SetEnabled(false);
            lamp.draw->SetShadowOverride(false);
            if (!lamp.cell || mask.empty() || mask[*lamp.cell]) visibleLamps.push_back(&lamp);
        }
        const auto distance = [&](const LightBinding* lamp) {
            const auto d = lamp->position[0] - foot[0], e = lamp->position[1] - foot[1];
            const auto h = lamp->position[2] - foot[2] - 1.57;
            return d * d + e * e + h * h;
        };
        if (visibleLamps.size() >= MAX_LIGHTS || shadowInteriors) {
            std::ranges::sort(visibleLamps, [&](const auto* a, const auto* b) {
                return distance(a) < distance(b);
            });
        }
        const auto activeLamps = std::min(visibleLamps.size(), size_t{MAX_LIGHTS - 1});
        size_t shadowed = 0;
        bool areaShadow = false;
        for (size_t i = 0; i < activeLamps; ++i) {
            const auto& lamp = *visibleLamps[i];
            lamp.draw->SetEnabled(true);
            if (shadowInteriors && lamp.type == LightType::Spot && shadowed < 4 && distance(&lamp) < 64.) {
                lamp.draw->SetShadowOverride(true);
                ++shadowed;
            }
            if (areaShadowEnabled && lamp.type == LightType::Area && !areaShadow && distance(&lamp) < 64.) {
                lamp.draw->SetShadowOverride(true);
                areaShadow = true;
            }
        }
        if (traceTiming && (tracedLamps != lightBindings.size() || tracedActiveLamps != activeLamps ||
                            tracedAreaShadow != areaShadow)) {
            tracedLamps = lightBindings.size();
            tracedActiveLamps = activeLamps;
            std::cout << "CITY_VIEWER lamps=" << tracedLamps << " active=" << tracedActiveLamps;
            tracedAreaShadow = areaShadow;
            std::cout << " shadows=" << shadowed << " area_shadow=" << areaShadow;
            std::cout << '\n';
        }
        size_t drawn = 0;
        std::array<float, 2> doorScale{};
        for (size_t i = 0; i < buildings.size(); ++i) {
            if (!doorWindows[i].texture) continue;
            const auto open = buildings[i]->DoorOpenness("shopfront_0").value_or(0.);
            doorScale[i] = float(open) * doorWindows[i].range;
            if (traceTiming && tracedDoorOpenness[i] != open) {
                tracedDoorOpenness[i] = open;
                std::cout << "CITY_DOOR_WINDOW building=" << i << " openness=" << open << std::endl;
            }
        }
        for (const auto& [source, draw, building, cells, chunk] : bindings) {
            if (const auto node = source.lock()) {
                draw->SetRuntimeTransform(node->GetRenderTransform());
                if (draw->DoorWindowMap()) draw->SetDoorWindowScale(doorScale[building]);
                const auto& mask = masks[building];
                const bool show = node->Visible() && (!cells || mask.empty() ||
                    std::ranges::any_of(*cells, [&](size_t cell) { return mask[cell]; }));
                draw->SetVisibility(show);
                drawn += show;
                if (show && traceDetail) buildings[building]->MarkDetailDrawn(chunk);
            }
        }
        if (traceVisibility && (drawn != tracedVisible || bindings.size() != tracedTotal)) {
            tracedVisible = drawn;
            tracedTotal = bindings.size();
            std::cout << "CITY_VISIBILITY draw_batches=" << drawn << '/' << bindings.size() << std::endl;
        }
    }

    void Publish() {
        const auto started = traceTiming ? Clock::now() : Clock::time_point{};
        auto next = std::make_shared<Scene>();
        next->SkyBox = sky;
        if (incrementalGeometry) next->RenderStream = sky;
        for (const auto& maps : lightmaps) {
            if (maps[0]) next->RenderPreloadTextures.insert(next->RenderPreloadTextures.end(), maps.begin(), maps.end());
        }
        for (const auto& window : doorWindows) {
            if (window.texture) next->RenderPreloadTextures.push_back(window.texture);
        }
        next->Terrain.reset();
        next->SceneGraph = std::make_shared<BaseSceneNode>("City Buildings");
        auto lens = std::make_shared<SceneObjectPerspectiveCamera>(kVerticalFov);
        std::string nearClip = "near";
        lens->SetParam(nearClip, .035f);
        camera = std::make_shared<SceneCameraNode>("city_camera");
        camera->AddSceneObjectRef("city_camera");
        next->Cameras.emplace("city_camera", std::move(lens));
        next->CameraNodes.emplace("city_camera", camera);
        next->SceneGraph->AppendChild(std::shared_ptr<SceneCameraNode>(camera));
        UpdateView();

        auto sun = std::make_shared<SceneObjectInfiniteLight>();
        std::string intensity = "intensity";
        sun->SetParam(intensity, 3.0f);
        auto light = std::make_shared<SceneLightNode>("city_sun");
        light->AddSceneObjectRef("city_sun");
        const bool showDirect = lightingView == LightingView::Normal || lightingView == LightingView::Direct;
        const bool showBounce = lightingView == LightingView::Normal || lightingView == LightingView::Bounce;
        light->SetEnabled(showDirect && directSun);
        light->SetShadowOverride(true);
        const auto blockWidth = float(buildings[0]->Width() + buildings[1]->Width() + 4.);
        light->SetDirectionalShadowRegion({{blockWidth * .5f, 7.8f, 6.f},
                                          std::max(blockWidth * .6f, 18.f), .78f});
        Matrix4X4f daylight, angle;
        MatrixRotationX(daylight, sunTilt);
        MatrixRotationZ(angle, sunAzimuth);
        light->SetRuntimeTransform(daylight * angle);
        next->Lights.emplace("city_sun", std::move(sun));
        next->LightNodes.emplace("city_sun", light);
        next->SceneGraph->AppendChild(std::move(light));

        bindings.clear();
        lightBindings.clear();
        std::array<bool, 2> showProxy{};
        std::array<uint32_t, 2> showInteriorMapFloors{};
        std::array<size_t, 2> publishedInteriorMapPortals{};
        for (size_t i = 0; i < buildings.size(); ++i) {
            const auto& building = *buildings[i];
            showProxy[i] = building.Level() < 0 && !building.Resident("floor0") &&
                           !building.Resident("floor1");
            uint32_t residentFloors = 0;
            for (int floor = 0; floor < building.Floors() && floor < 32; ++floor) {
                if (building.Resident("floor" + std::to_string(floor))) {
                    residentFloors |= uint32_t{1} << floor;
                }
            }
            showInteriorMapFloors[i] = interiorMapping
                ? InteriorMapVisibleFloorMask(InteriorMapAllFloorMask(building.Floors()), residentFloors)
                : 0;
        }
        constexpr float atlasRange = 4.f;
        const bool matchingSun = sunTilt == kBakedSunTilt && sunAzimuth == kBakedSunAzimuth;
        const std::array bakeScales{showDirect && !night && windowSky ? atlasRange : 0.f,
                                    showBounce && !night && bouncedLight && windowSky ? atlasRange : 0.f,
                                    showBounce && bouncedLight && lightInteriors ? atlasRange : 0.f,
                                    showBounce && bouncedLight && directSun && matchingSun ? atlasRange : 0.f};
        for (size_t i = 0; i < buildings.size(); ++i) {
            for (const auto& id : visible[i]) {
                const auto& chunk = *buildings[i]->GetChunkScene(id);
                AddChunk(*next, chunk, i, id, visibility[i], materials[i], bindings,
                         lightmaps[i], bakeScales, doorWindows[i], occludeDaylight,
                         night || lightingView != LightingView::Normal, emitFixtures,
                         lightingView == LightingView::Material, showProxy[i],
                         showInteriorMapFloors[i], publishedInteriorMapPortals[i],
                         buildings[i]->GetPlacement());
                if (showDirect && lightInteriors && id.starts_with("floor")) {
                    AddInteriorLights(*next, chunk, i, id, visibility[i], lightBindings);
                } else if (showDirect && lightInteriors && showProxy[i] && id == "shell") {
                    AddInteriorLights(*next, chunk, i, id, visibility[i], lightBindings, true);
                }
            }
        }
        if (traceInteriorMapLoad) {
            for (size_t i = 0; i < buildings.size(); ++i) {
                const size_t loaded = materials[i].LoadedInteriorMapCount();
                const size_t reads = materials[i].InteriorMapReadCount();
                if (tracedInteriorMapLoaded[i] == loaded && tracedInteriorMapReads[i] == reads) continue;
                tracedInteriorMapLoaded[i] = loaded;
                tracedInteriorMapReads[i] = reads;
                std::cout << "CITY_VIEWER_INTERIOR_MAP_LOAD building=" << i
                          << " loaded=" << loaded << " reads=" << reads << std::endl;
            }
        }
        if (traceTiming) {
            for (size_t i = 0; i < buildings.size(); ++i) {
                const int state = showProxy[i] ? 1 : 0;
                if (tracedProxy[i] == state) continue;
                tracedProxy[i] = state;
                const auto& building = *buildings[i];
                std::cout << "CITY_VIEWER proxy=" << state << " building=" << i
                          << " level=" << building.Level()
                          << " floor0=" << building.Resident("floor0")
                          << " floor1=" << building.Resident("floor1")
                          << " chunks=" << visible[i].size() << std::endl;
            }
            for (size_t i = 0; i < buildings.size(); ++i) {
                const uint32_t floorMask = showInteriorMapFloors[i];
                const size_t portals = publishedInteriorMapPortals[i];
                const int state = portals > 0 ? 1 : 0;
                const int traceKey = static_cast<int>((floorMask << 1) | static_cast<uint32_t>(state));
                if (tracedInteriorMap[i] == traceKey) continue;
                tracedInteriorMap[i] = traceKey;
                const auto& building = *buildings[i];
                std::cout << "CITY_VIEWER interior_map=" << state << " building=" << i
                          << " level=" << building.Level()
                          << " floor0=" << building.Resident("floor0")
                          << " floor1=" << building.Resident("floor1")
                          << " chunks=" << visible[i].size()
                          << " floors=" << floorMask << " portals=" << portals << std::endl;
            }
        }
        SyncDraw();
        const double renderSceneBuildMs = traceTiming
            ? std::chrono::duration<double, std::milli>(Clock::now() - started).count()
            : 0;
        if (traceTiming) {
            next->TransitionMetrics = SceneTransitionMetrics{
                pendingStructuralAttachMs, renderSceneBuildMs, pendingViewerFrameGapMs};
        }
        scenes.PublishScene(std::move(next));
        if (traceTiming) {
            std::cout << "CITY_VIEWER publish_ms="
                      << std::chrono::duration<double, std::milli>(Clock::now() - started).count()
                      << '\n';
        }
        pendingStructuralAttachMs = 0;
        pendingViewerFrameGapMs = 0;
        std::cout << "CITY_VIEWER chunks=" << visible[0].size() << '+' << visible[1].size()
                  << " nodes=" << bindings.size()
                  << " levels=" << buildings[0]->Level() << '+' << buildings[1]->Level() << std::endl;
    }

    void Tick(double aspect, bool supportsAreaLightShadows) {
        areaShadowEnabled = requestAreaShadow && shadowInteriors && supportsAreaLightShadows;
        const auto now = Clock::now();
        const double seconds = std::min(.1, std::chrono::duration<double>(now - lastTick).count());
        const double frameGapMs = std::chrono::duration<double, std::milli>(now - lastTick).count();
        pendingViewerFrameGapMs = frameGapMs;
        if (traceTiming && initialized && seconds > 0) {
            std::cout << "CITY_FRAME gap_ms=" << frameGapMs << '\n';
        }
        lastTick = now;
        if (!initialized) initialized = Stream(foot);
        if (!initialized) return;

        bool changed = false, doorMoved = false;
        for (size_t i = 0; i < buildings.size(); ++i) {
            auto& building = *buildings[i];
            for (const auto& id : building.ResidentDoors()) {
                if (building.DoorTargetOpen(id) == false && building.DoorOpenness(id) > 0 &&
                    building.DoorwayOccupied(id, foot, kDoorwayClearance, kHeight)) {
                    building.ToggleDoor(id, foot);
                }
            }
            doorMoved |= building.TickDoors(seconds);
        }
        if (timedBuilding && timedBuilding->DoorOpenness(timedDoor).value_or(0) > 0) {
            std::cout << "CITY_VIEWER first_door_motion=" << timedDoor << " delay_ms="
                      << std::chrono::duration<double, std::milli>(Clock::now() - doorRequest).count()
                      << std::endl;
            timedBuilding = nullptr;
        }
        const auto viewChanged = [&] {
            return foot != previousFoot || yaw != previousYaw || pitch != previousPitch ||
                   aspect != previousAspect;
        };
        if (prefetchDetail) {
            if (doorMoved || viewChanged()) UpdateVisibility(aspect);
            RefreshDetailPriority();
        }
        if (const auto next = std::exchange(pendingMove, std::nullopt)) TryMove(*next);
        else Stream(foot);
        for (size_t i = 0; i < buildings.size(); ++i) {
            auto& building = *buildings[i];
            if (traceTiming && tracedLevels[i] != building.Level()) {
                tracedLevels[i] = building.Level();
                std::cout << "CITY_VIEWER level=" << tracedLevels[i] << " building=" << i
                          << " foot=" << foot[0] << ',' << foot[1] << ',' << foot[2] << std::endl;
            }
            auto chunks = building.ResidentChunks();
            if (chunks != visible[i]) {
                visible[i] = std::move(chunks);
                changed = true;
            }
        }
        if ((!prefetchDetail && doorMoved) || viewChanged() || changed) UpdateVisibility(aspect);
        if (changed) Publish();
        else SyncDraw();
        ScheduleDetail();
    }

    void Move(int forward, int right) {
        if (!initialized) return;
        constexpr double step = .13;
        pendingMove = Point{foot[0] + step * (forward * std::sin(yaw) + right * std::cos(yaw)),
                            foot[1] + step * (forward * std::cos(yaw) - right * std::sin(yaw)), foot[2]};
    }

    void TryMove(Point next) {
        const auto admit = [&] {
            if (Stream(next)) return true;
            pendingMove = next;
            return false;
        };
        auto height = physics.Ground(next);
        if (!height) {
            if (!physics.Clear(foot, next) || !admit()) return;
            height = physics.Ground(next);
            if (!height) {
                Stream(foot);
                return;
            }
        }
        next[2] = *height;
        const auto clear = [&](const Point& target) {
            const auto corner = target[2] >= foot[2] ? Point{foot[0], foot[1], target[2]}
                                                     : Point{target[0], target[1], foot[2]};
            return physics.Clear(foot, corner) && physics.Clear(corner, target);
        };
        if (!clear(next)) {
            // The capsule can touch a riser before the center support ray crosses it.
            const double dx = next[0] - foot[0], dy = next[1] - foot[1];
            const double distance = std::hypot(dx, dy);
            if (distance == 0) return;
            Point tread{next[0] + kRadius * dx / distance, next[1] + kRadius * dy / distance, foot[2]};
            const auto treadHeight = physics.Ground(tread);
            if (!treadHeight || std::abs(*treadHeight - foot[2]) < .025) {
                Stream(foot);
                return;
            }
            tread[2] = *treadHeight;
            if (!clear(tread)) {
                Stream(foot);
                return;
            }
            next = tread;
        }
        if (!admit()) return;
        foot = next;
        UpdateView();
        if (traceTiming) {
            std::cout << "CITY_VIEWER foot=" << foot[0] << ',' << foot[1] << ',' << foot[2] << std::endl;
        }
    }

    void Interact() {
        BuildingStream* selected = nullptr;
        std::string door;
        double closest = 2.4;
        for (auto& building : buildings) {
            for (const auto& id : building->ResidentDoors()) {
                const auto center = building->DoorwayCenter(id);
                if (!center) continue;
                const double dx = (*center)[0] - foot[0], dy = (*center)[1] - foot[1];
                const double distance = std::hypot(dx, dy);
                const bool occupied = building->DoorwayOccupied(id, foot, kDoorwayClearance, kHeight);
                if (std::abs((*center)[2] - foot[2] - 1) > 1 || distance >= closest ||
                    (!occupied && dx * std::sin(yaw) + dy * std::cos(yaw) < .5 * distance)) continue;
                selected = building.get();
                door = id;
                closest = distance;
            }
        }
        if (!selected) return;
        if (selected->DoorTargetOpen(door) == true &&
            selected->DoorwayOccupied(door, foot, kDoorwayClearance, kHeight)) {
            std::cout << "CITY_VIEWER doorway occupied: " << door << std::endl;
            return;
        }
        const auto request = Clock::now();
        selected->ToggleDoor(door, foot);
        if (traceTiming) {
            timedBuilding = nullptr;
            if (selected->DoorTargetOpen(door) == true && selected->DoorOpenness(door) == 0) {
                timedBuilding = selected;
                timedDoor = door;
                doorRequest = request;
            }
        }
        std::cout << "CITY_VIEWER door=" << door
                  << " opening=" << selected->DoorTargetOpen(door).value_or(false)
                  << " y=" << foot[1] << std::endl;
    }
};

CityBuildingPreview::CityBuildingPreview(SceneManager& scenes, const std::filesystem::path& first,
                                         const std::filesystem::path& second)
    : m_State(std::make_unique<State>(scenes, first, second)) {
    std::cout << "City buildings: arrow keys move, right drag looks, U toggles the nearby door.\n";
}

CityBuildingPreview::~CityBuildingPreview() = default;

void CityBuildingPreview::Tick(double aspect, bool supportsAreaLightShadows) {
    m_State->Tick(aspect, supportsAreaLightShadows);
}
void CityBuildingPreview::Move(int forward, int right) { m_State->Move(forward, right); }
void CityBuildingPreview::Look(float dx, float dy) {
    m_State->yaw += dx * .004;
    m_State->pitch = std::clamp(m_State->pitch - dy * .004, -1.4, 1.4);
    m_State->UpdateView();
}
void CityBuildingPreview::Interact() { m_State->Interact(); }
