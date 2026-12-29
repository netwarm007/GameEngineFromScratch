#include "BuildingStream.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <thread>

#include "Bullet/BulletPhysicsManager.hpp"
#include "BuildingVisibility.hpp"
#include "OGEX.hpp"

using namespace My;

namespace {
bool TraceTiming() {
    static const bool enabled = std::getenv("GEFS_TRACE_CITY_TIMING") != nullptr;
    return enabled;
}

bool TraceDetail() {
    static const bool enabled = std::getenv("GEFS_TRACE_CITY_DETAIL_PREFETCH") != nullptr;
    return enabled;
}

size_t DetailBytes(const Scene& scene, const BuildingVisibility& graph,
                   const std::string& id, size_t limit) {
    size_t total = 0;
    const auto add = [&](size_t bytes) {
        if (bytes > limit - total) return false;
        const size_t padded = (bytes + 3) & ~size_t{3};
        if (padded < bytes || padded > limit - total) return false;
        total += padded;
        return true;
    };
    for (const auto& [key, weak] : scene.GeometryNodes) {
        const auto node = weak.lock();
        const auto* cells = node ? graph.BatchCells(id, node->GetName()) : nullptr;
        const auto geometry = node ? scene.GetGeometry(node->GetSceneObjectRef()) : nullptr;
        const auto mesh = geometry ? geometry->GetMesh().lock() : nullptr;
        if (!cells || cells->empty() || std::ranges::find(*cells, 0) != cells->end() ||
            !mesh || mesh->GetSkin()) return 0;
        for (size_t i = 0; i < mesh->GetVertexPropertiesCount(); ++i) {
            if (!add(mesh->GetVertexPropertyArray(i).GetDataSize())) return 0;
        }
        // The preview adds UVs and tangents to position/normal-only sample meshes.
        if (mesh->GetVertexPropertiesCount() == 2) {
            const auto& normals = mesh->GetVertexPropertyArray(1);
            if (normals.GetAttributeName() == "normal" &&
                normals.GetDataType() == VertexDataType::kVertexDataTypeFloat3) {
                constexpr size_t stride = 5 * sizeof(float);
                if (normals.GetVertexCount() > (limit - total) / stride ||
                    !add(normals.GetVertexCount() * stride)) return 0;
            }
        }
        for (size_t i = 0; i < mesh->GetIndexGroupCount(); ++i) {
            if (!add(mesh->GetIndexArray(i).GetDataSize())) return 0;
        }
    }
    return total;
}

double Milliseconds(std::chrono::steady_clock::duration elapsed) {
    return std::chrono::duration<double, std::milli>(elapsed).count();
}

std::string Id(const char* type, int level) {
    return type + std::to_string(level);
}

std::unique_ptr<Scene> Load(const std::filesystem::path& path,
                            std::chrono::milliseconds delay) {
    std::this_thread::sleep_for(delay);
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open chunk " + path.string());
    const std::string data{std::istreambuf_iterator<char>(file), {}};
    OgexParser parser;
    auto scene = parser.Parse(data);
    if (!scene || scene->GeometryNodes.empty()) {
        throw std::runtime_error("Invalid OpenGEX chunk " + path.string());
    }
    return scene;
}
}  // namespace

BuildingStream::BuildingStream(const std::filesystem::path& manifest,
                               BulletPhysicsManager& physics,
                               std::chrono::milliseconds loadDelay)
    : BuildingStream(manifest, physics, loadDelay, Placement{}) {}

BuildingStream::BuildingStream(const std::filesystem::path& manifest,
                               BulletPhysicsManager& physics,
                               std::chrono::milliseconds loadDelay, Placement placement)
    : m_Physics(physics), m_LoadDelay(loadDelay), m_Placement(placement) {
    if (!std::isfinite(placement.origin[0]) || !std::isfinite(placement.origin[1]) ||
        !std::isfinite(placement.origin[2]) || !std::isfinite(placement.yawRadians)) {
        throw std::invalid_argument("Invalid building placement");
    }
    Matrix4X4f rotate, translate;
    MatrixRotationZ(rotate, placement.yawRadians);
    MatrixTranslation(translate, placement.origin);
    m_LocalToWorld = rotate * translate;

    std::ifstream input(manifest);
    std::string tag;
    int version;
    const auto invalid = [&] {
        return std::runtime_error("Invalid building manifest " + manifest.string());
    };
    if (!(input >> tag >> version) || tag != "GEFS_BUILDING" ||
        (version != 1 && version != 2 && version != 3 && version != 4 && version != 5) ||
        !(input >> tag >> m_Width >> m_Depth >> m_Height >> m_Floors) ||
        tag != "building" || !(m_Width > 0 && m_Depth > 0 && m_Height > 0) ||
        m_Floors < (version == 5 ? 1 : 2) || m_Floors > 6 ||
        !(input >> tag) || tag != "core") {
        throw invalid();
    }
    if (version == 5) {
        std::string core;
        if (m_Floors != 1 || !(input >> core) || core != "none") throw invalid();
        m_StaticOpenEntries = true;
    } else if (!(input >> m_Left >> m_Right >> m_Start >> m_End) ||
               !(0 < m_Left && m_Left < m_Right && m_Right < m_Width &&
                 0 < m_Start && m_Start < m_End && m_End < m_Depth)) {
        throw invalid();
    }
    if (!(input >> tag) || tag != "entries") throw invalid();
    int entryCount = 3;
    if (version >= 2 && (!(input >> entryCount) || entryCount < 1 || entryCount > 16)) {
        throw invalid();
    }
    std::vector<double> entries(entryCount);
    m_EntrySpans.resize(entryCount);
    double previousEntry = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        if (!(input >> entries[i]) || !(previousEntry < entries[i] && entries[i] < m_Width)) {
            throw invalid();
        }
        m_EntrySpans[i] = {entries[i] - .65, entries[i] + .65};
        previousEntry = entries[i];
    }
    m_FirstStreetEntryX = entries.front();
    m_PreferredStreetEntryX = entries.front();
    bool haveSpans = false;
    bool havePrimaryEntry = false;
    std::set<std::pair<std::string, std::string>> doorNodes;
    while (input >> tag) {
        if (tag == "door" || (tag == "door_z" && version >= 4)) {
            if (version == 5) throw invalid();
            std::string id, chunk;
            int open, count;
            DoorLeaf leaf{};
            if (!(input >> id >> chunk >> open >> leaf.pivot[0] >> leaf.pivot[1] >>
                  leaf.pivot[2] >> leaf.slide >> leaf.turn) ||
                (tag == "door_z" && !(input >> leaf.slideZ)) || !(input >> count) ||
                (open != 0 && open != 1) || count < 1 || count > 16 ||
                !std::isfinite(leaf.pivot[0]) || !std::isfinite(leaf.pivot[1]) ||
                !std::isfinite(leaf.pivot[2]) || !std::isfinite(leaf.slide) ||
                !std::isfinite(leaf.turn) || !std::isfinite(leaf.slideZ) ||
                ((leaf.slide != 0) + (leaf.turn != 0) + (leaf.slideZ != 0) != 1)) {
                throw invalid();
            }
            for (int i = 0; i < count; ++i) {
                std::string node;
                if (!(input >> node) || !doorNodes.emplace(chunk, node).second) throw invalid();
                leaf.nodes.push_back(std::move(node));
            }
            auto [it, inserted] = m_Doors.try_emplace(id);
            auto& door = it->second;
            if (inserted) {
                door.chunk = chunk;
                door.authoredOpen = door.targetOpen = open != 0;
                door.openness = open;
            } else if (door.chunk != chunk || door.authoredOpen != (open != 0)) {
                throw invalid();
            }
            door.leaves.push_back(std::move(leaf));
            continue;
        }
        if (tag == "entry_spans") {
            if (haveSpans) throw invalid();
            double previousRight = 0;
            for (size_t i = 0; i < entries.size(); ++i) {
                auto& [left, right] = m_EntrySpans[i];
                if (!(input >> left >> right) ||
                    !(previousRight <= left && left < entries[i] && entries[i] < right &&
                      right <= m_Width)) {
                    throw invalid();
                }
                previousRight = right;
            }
            haveSpans = true;
            continue;
        }
        if (tag == "primary_entry") {
            int index;
            if (version < 3 || havePrimaryEntry || !(input >> index) ||
                index < 0 || index >= entryCount) throw invalid();
            m_PreferredStreetEntryX = entries[index];
            havePrimaryEntry = true;
            continue;
        }
        if (tag == "footprint_rect") {
            std::array<double, 4> rect;
            if (version < 3 || !(input >> rect[0] >> rect[1] >> rect[2] >> rect[3]) ||
                !(0 <= rect[0] && rect[0] < rect[2] && rect[2] <= m_Width &&
                  0 <= rect[1] && rect[1] < rect[3] && rect[3] <= m_Depth)) {
                throw invalid();
            }
            for (const auto& other : m_Footprint) {
                if (std::max(rect[0], other[0]) < std::min(rect[2], other[2]) &&
                    std::max(rect[1], other[1]) < std::min(rect[3], other[3])) throw invalid();
            }
            m_Footprint.push_back(rect);
            continue;
        }
        if (tag == "rear_parallel") {
            if (version == 5) throw invalid();
            RearEscape escape{};
            if (m_RearEscape || !(input >> escape.left >> escape.start >> escape.end) ||
                !(0 < escape.left && escape.left < escape.start &&
                  escape.start < escape.end && escape.end < m_Width)) {
                throw invalid();
            }
            m_RearEscape = escape;
            continue;
        }
        if (tag == "balcony") {
            Balcony balcony{};
            if (!(input >> balcony.level >> balcony.left >> balcony.right >> balcony.front) ||
                !(0 < balcony.level && balcony.level < m_Floors &&
                  0 < balcony.left && balcony.left < balcony.right &&
                  balcony.right < m_Width && std::isfinite(balcony.front) &&
                  balcony.front < 0)) {
                throw invalid();
            }
            m_Balconies.push_back(balcony);
            continue;
        }
        std::string id;
        std::filesystem::path file;
        int collision;
        if (tag != "chunk" || !(input >> id >> file >> collision) ||
            file != file.filename() || file.extension() != ".ogex" ||
            (collision != 0 && collision != 1) ||
            !m_Packages.emplace(id, Package{manifest.parent_path() / file,
                                            collision != 0}).second) {
            throw invalid();
        }
    }
    const auto collides = [&](const std::string& id) {
        const auto it = m_Packages.find(id);
        return it != m_Packages.end() && it->second.collision;
    };
    for (const auto& [id, door] : m_Doors) {
        if (!collides(door.chunk)) throw invalid();
    }
    if (!collides("shell") || (version >= 2 && !haveSpans) || (version >= 3 && !havePrimaryEntry))
        throw invalid();
    if (m_StaticOpenEntries) {
        if (m_Footprint.empty()) throw invalid();
        std::vector<std::array<double, 2>> frontage;
        for (const auto& rect : m_Footprint) {
            if (rect[1] == 0) frontage.push_back({rect[0], rect[2]});
        }
        std::ranges::sort(frontage);
        for (const auto& [left, right] : m_EntrySpans) {
            double covered = left;
            for (const auto& interval : frontage) {
                if (interval[0] > covered + 1e-8) break;
                covered = std::max(covered, interval[1]);
            }
            if (covered + 1e-8 < right) throw invalid();
        }
    }
    for (int i = 0; i < m_Floors; ++i) {
        if (!collides(Id("floor", i)) || collides(Id("detail", i)) ||
            (i + 1 < m_Floors && !collides(Id("stair", i)))) {
            throw invalid();
        }
    }
    m_EntryChunks = RequiredChunks(0, -1);
    if (m_Packages.contains("detail0")) m_EntryChunks.insert("detail0");
}

BuildingStream::~BuildingStream() {
    while (!m_Resident.empty()) Release(m_Resident.begin()->first);
    if (m_Prefetch) FinishPrefetch(m_Prefetch->uploadedBytes ? "retired" : "discarded");
}

bool BuildingStream::PrefetchDetail(int level, const BuildingVisibility& graph,
                                    size_t fileLimit, size_t meshLimit) {
    if (m_Prefetch || m_Level < 0 || level <= 0 || level >= m_Floors ||
        std::abs(level - m_Level) != 1 || !m_Active.contains(Id("floor", level)) ||
        !fileLimit || !meshLimit) return false;
    const auto id = Id("detail", level);
    const auto package = m_Packages.find(id);
    if (package == m_Packages.end() || package->second.collision || m_NoPrefetch.contains(id) ||
        m_Resident.contains(id) || m_Pending.contains(id)) return false;
    std::error_code error;
    const auto bytes = std::filesystem::file_size(package->second.path, error);
    if (error || !bytes || bytes > fileLimit) return false;
    QueueChunks({id});
    m_Prefetch = DetailPrefetch{level, id, &graph, meshLimit};
    if (TraceDetail()) {
        std::cout << "CITY_DETAIL queued origin_x=" << m_Placement.origin[0]
                  << " chunk=" << id << " file_bytes=" << bytes << '\n';
    }
    return true;
}

std::optional<int> BuildingStream::PrefetchedLevel() const {
    return m_Prefetch ? std::optional{m_Prefetch->level} : std::nullopt;
}

void BuildingStream::SetDetailPrefetchPriority(bool allowUpload) {
    if (m_Prefetch) m_Prefetch->allowUpload = allowUpload;
}

void BuildingStream::MarkDetailDrawn(const std::string& id) {
    if (!m_Prefetch || m_Prefetch->id != id || !m_Prefetch->uploadedBytes || m_Prefetch->drawn) return;
    m_Prefetch->drawn = true;
    if (TraceDetail()) {
        std::cout << "CITY_DETAIL eligible origin_x=" << m_Placement.origin[0]
                  << " chunk=" << id << '\n';
    }
}

void BuildingStream::FinishPrefetch(const char* reason) {
    if (TraceDetail()) {
        const auto& job = *m_Prefetch;
        std::cout << "CITY_DETAIL " << reason << " origin_x=" << m_Placement.origin[0]
                  << " chunk=" << job.id << " eligible=" << job.drawn
                  << " never_drawn_bytes="
                  << (!job.drawn && !job.retained && std::string_view(reason) == "retired"
                      ? job.uploadedBytes : 0)
                  << '\n';
    }
    m_Prefetch.reset();
}

const Scene* BuildingStream::GetChunkScene(const std::string& id) const {
    const auto it = m_Resident.find(id);
    return it != m_Resident.end() ? it->second.get() : nullptr;
}

bool BuildingStream::ToggleDoor(const std::string& id, std::optional<Point> worldFoot) {
    const auto it = m_Doors.find(id);
    if (it == m_Doors.end() || !Resident(it->second.chunk)) return false;
    auto& door = it->second;
    door.targetOpen = !door.targetOpen;
    if (door.targetOpen && worldFoot && m_Level < 0 && NearStreetDoor(door, WorldToLocal(*worldFoot))) {
        door.previewEntry = true;
        QueueChunks(m_EntryChunks);
    }
    return true;
}

bool BuildingStream::IsStreetDoor(const Door& door) const {
    if (door.chunk != "shell" || !door.doorway) return false;
    const auto& [lo, hi] = *door.doorway;
    const double x = (lo[0] + hi[0]) / 2, y = (lo[1] + hi[1]) / 2;
    return std::abs(y) <= .5 && std::abs(lo[2]) <= .05 &&
           std::ranges::any_of(m_EntrySpans, [x](const auto& span) {
               return x >= span[0] && x <= span[1];
           });
}

bool BuildingStream::NearStreetDoor(const Door& door, const Point& foot) const {
    if (!IsStreetDoor(door) || std::abs(foot[2]) > .025) return false;
    const auto& [lo, hi] = *door.doorway;
    return std::hypot(foot[0] - (lo[0] + hi[0]) / 2, foot[1] - (lo[1] + hi[1]) / 2) <= 2.5;
}

std::vector<std::string> BuildingStream::ResidentDoors() const {
    std::vector<std::string> ids;
    for (const auto& [id, door] : m_Doors) {
        if (Resident(door.chunk)) ids.push_back(id);
    }
    return ids;
}

std::optional<double> BuildingStream::DoorOpenness(const std::string& id) const {
    const auto it = m_Doors.find(id);
    if (it == m_Doors.end()) return std::nullopt;
    return it->second.openness;
}

std::optional<bool> BuildingStream::DoorTargetOpen(const std::string& id) const {
    const auto it = m_Doors.find(id);
    if (it == m_Doors.end()) return std::nullopt;
    return it->second.targetOpen;
}

std::optional<BuildingStream::Point> BuildingStream::DoorwayCenter(const std::string& id) const {
    const auto it = m_Doors.find(id);
    if (it == m_Doors.end() || !it->second.doorway || !Resident(it->second.chunk)) return std::nullopt;
    const auto& [lo, hi] = *it->second.doorway;
    Vector3f center{static_cast<float>((lo[0] + hi[0]) / 2),
                    static_cast<float>((lo[1] + hi[1]) / 2),
                    static_cast<float>((lo[2] + hi[2]) / 2)};
    TransformCoord(center, m_LocalToWorld);
    return Point{center[0], center[1], center[2]};
}

bool BuildingStream::DoorwayOccupied(const std::string& id, const Point& worldFoot,
                                     double radius, double height) const {
    const auto it = m_Doors.find(id);
    if (it == m_Doors.end() || !it->second.doorway || !Resident(it->second.chunk)) return false;
    const auto& [lo, hi] = *it->second.doorway;
    const auto [x, y, z] = WorldToLocal(worldFoot);
    return x + radius >= lo[0] && x - radius <= hi[0] &&
           y + radius >= lo[1] && y - radius <= hi[1] &&
           z + height >= lo[2] && z <= hi[2];
}

std::vector<std::string> BuildingStream::ResidentChunks() const {
    std::vector<std::string> ids;
    for (const auto& [id, scene] : m_Resident) ids.push_back(id);
    return ids;
}

bool BuildingStream::TickDoors(double seconds) {
    if (!std::isfinite(seconds) || seconds < 0) {
        throw std::invalid_argument("Invalid door frame duration");
    }
    bool changed = false;
    for (auto& [id, door] : m_Doors) {
        const double target = door.targetOpen ? 1 : 0;
        if (door.openness == target) continue;
        if (door.previewEntry && door.targetOpen &&
            !std::ranges::all_of(m_EntryChunks, [this](const auto& chunk) { return Resident(chunk); })) continue;
        const double step = std::min(seconds, std::abs(target - door.openness));
        if (step == 0) continue;
        door.openness = step == std::abs(target - door.openness)
                            ? target : door.openness + std::copysign(step, target - door.openness);
        changed = true;
        const auto scene = m_Resident.find(door.chunk);
        if (scene != m_Resident.end()) ApplyDoorPose(door, *scene->second);
    }
    return changed;
}

Matrix4X4f BuildingStream::LeafTransform(const DoorLeaf& leaf, float delta) {
    Matrix4X4f toOrigin, rotate, restore;
    MatrixTranslation(toOrigin, -leaf.pivot[0], -leaf.pivot[1], -leaf.pivot[2]);
    MatrixRotationZ(rotate, delta * leaf.turn);
    MatrixTranslation(restore, leaf.pivot[0] + delta * leaf.slide, leaf.pivot[1],
                      leaf.pivot[2] + delta * leaf.slideZ);
    return toOrigin * rotate * restore;
}

BuildingStream::Bounds BuildingStream::FindDoorway(const Door& door, const Scene& scene) {
    constexpr double inf = std::numeric_limits<double>::infinity();
    Bounds bounds{{{inf, inf, inf}, {-inf, -inf, -inf}}};
    for (const auto& leaf : door.leaves) {
        const auto close = LeafTransform(leaf, door.authoredOpen ? -1.f : 0.f);
        for (const auto& name : leaf.nodes) {
            const auto node = scene.LUT_Name_GeometryNode.at(name).lock();
            const auto mesh = scene.GetGeometry(node->GetSceneObjectRef())->GetMesh().lock();
            if (!mesh) continue;
            for (size_t a = 0; a < mesh->GetVertexPropertiesCount(); ++a) {
                const auto& positions = mesh->GetVertexPropertyArray(a);
                if (positions.GetAttributeName() != "position" || !positions.GetData()) continue;
                const auto include = [&](const auto* data) {
                    for (size_t i = 0; i < positions.GetVertexCount() * 3; i += 3) {
                        Vector3f point{static_cast<float>(data[i]), static_cast<float>(data[i + 1]),
                                       static_cast<float>(data[i + 2])};
                        TransformCoord(point, close);
                        for (size_t axis = 0; axis < 3; ++axis) {
                            bounds[0][axis] = std::min(bounds[0][axis], static_cast<double>(point[axis]));
                            bounds[1][axis] = std::max(bounds[1][axis], static_cast<double>(point[axis]));
                        }
                    }
                };
                if (positions.GetDataType() == VertexDataType::kVertexDataTypeFloat3) {
                    include(static_cast<const float*>(positions.GetData()));
                } else if (positions.GetDataType() == VertexDataType::kVertexDataTypeDouble3) {
                    include(static_cast<const double*>(positions.GetData()));
                }
            }
        }
    }
    if (!std::isfinite(bounds[0][0])) throw std::runtime_error("Door has no position data");
    return bounds;
}

void BuildingStream::ApplyDoorPose(const Door& door, Scene& scene) {
    // Exported vertices are already in one endpoint pose. Apply only the
    // delta from that pose, so both existing static variants stay compatible.
    const float delta = static_cast<float>(door.openness - (door.authoredOpen ? 1 : 0));
    for (const auto& leaf : door.leaves) {
        const auto transform = LeafTransform(leaf, delta) * m_LocalToWorld;
        for (const auto& name : leaf.nodes) {
            const auto node = scene.LUT_Name_GeometryNode.at(name).lock();
            node->SetRuntimeTransform(transform);
            if (!m_Physics.UpdateRigidBodyTransform(*node)) {
                throw std::runtime_error("Door has no Bullet body: " + name);
            }
        }
    }
}

void BuildingStream::Attach(const std::string& id, std::unique_ptr<Scene> scene) {
    const bool collision = m_Packages.at(id).collision;
    for (const auto& [key, weak] : scene->GeometryNodes) {
        const auto node = weak.lock();
        const auto geometry = node ? scene->GetGeometry(node->GetSceneObjectRef()) : nullptr;
        const bool decorative = node && (node->GetName().starts_with("node_finish_") ||
                                         node->GetName().starts_with("node_proxy_") ||
                                         node->GetName().starts_with("node_interior_map_"));
        if (!geometry || (collision && !decorative && geometry->CollisionType() !=
                                           SceneObjectCollisionType::kSceneObjectCollisionTypeBvhMesh)) {
            throw std::runtime_error("Missing mesh collision in " + id + ": " + key);
        }
        node->SetRuntimeTransform(m_LocalToWorld);
    }
    for (const auto& [key, weak] : scene->LightNodes) {
        if (const auto node = weak.lock()) {
            node->SetRuntimeTransform(m_LocalToWorld);
        }
    }
    for (auto& [name, door] : m_Doors) {
        if (door.chunk != id) continue;
        for (const auto& leaf : door.leaves) {
            for (const auto& key : leaf.nodes) {
                const auto it = scene->LUT_Name_GeometryNode.find(key);
                if (it == scene->LUT_Name_GeometryNode.end() || it->second.expired()) {
                    throw std::runtime_error("Missing door mesh in " + id + ": " + key);
                }
                if (!door.doorway) door.doorway = FindDoorway(door, *scene);
            }
        }
    }
    if (collision) {
        for (const auto& [key, weak] : scene->GeometryNodes) {
            const auto node = weak.lock();
            if (node->GetName().starts_with("node_finish_") ||
                node->GetName().starts_with("node_proxy_") ||
                node->GetName().starts_with("node_interior_map_")) continue;
            m_Physics.CreateRigidBody(node, *scene->GetGeometry(node->GetSceneObjectRef()));
            if (!node->HasSimulationTransform()) {
                for (const auto& [unused, attached] : scene->GeometryNodes) {
                    if (const auto body = attached.lock()) m_Physics.DeleteRigidBody(*body);
                }
                throw std::runtime_error("Unable to attach collision in " + id + ": " + key);
            }
        }
        for (const auto& [name, door] : m_Doors) {
            if (door.chunk == id && door.openness != (door.authoredOpen ? 1 : 0)) {
                ApplyDoorPose(door, *scene);
            }
        }
    }
    m_Resident.emplace(id, std::move(scene));
    ++m_Loads;
    m_Peak = std::max(m_Peak, m_Resident.size());
}

void BuildingStream::Release(const std::string& id) {
    const auto started = TraceTiming() ? Clock::now() : Clock::time_point{};
    // The ID can be a key owned by m_Resident.
    const auto traceId = TraceTiming() ? id : std::string{};
    const auto it = m_Resident.find(id);
    if (m_Packages.at(id).collision) {
        for (const auto& [key, weak] : it->second->GeometryNodes) {
            if (const auto node = weak.lock()) m_Physics.DeleteRigidBody(*node);
        }
    }
    m_Resident.erase(it);
    ++m_Releases;
    if (TraceTiming()) {
        std::cout << "CITY_CHUNK release origin_x=" << m_Placement.origin[0]
                  << " chunk=" << traceId << " cpu_release_ms=" << Milliseconds(Clock::now() - started)
                  << '\n';
    }
}

BuildingStream::Point BuildingStream::WorldToLocal(const Point& point) const {
    const double dx = point[0] - m_Placement.origin[0];
    const double dy = point[1] - m_Placement.origin[1];
    const double c = m_LocalToWorld[0][0], s = m_LocalToWorld[0][1];
    return {dx * c + dy * s, -dx * s + dy * c, point[2] - m_Placement.origin[2]};
}

BuildingStream::Ids BuildingStream::RequiredChunks(int level, int stair) const {
    Ids basic{"shell"};
    if (level >= 0) {
        basic.insert(Id("floor", level));
        // The underside of the next storey's slab is this storey's ceiling.
        if (level + 1 < m_Floors) basic.insert(Id("floor", level + 1));
        // Include both connecting flights and the underside above the ascending flight.
        for (int flight = std::max(0, level - 1); flight <= level + 1 && flight + 1 < m_Floors; ++flight) {
            basic.insert(Id("stair", flight));
        }
        if (stair >= 0) {
            basic.insert(Id("floor", stair));
            basic.insert(Id("floor", stair + 1));
        }
    }
    return basic;
}

void BuildingStream::QueueChunks(const Ids& chunks) {
    for (const auto& id : chunks) {
        if (!m_Resident.contains(id) && !m_Pending.contains(id)) {
            const auto queued = TraceTiming() ? Clock::now() : Clock::time_point{};
            m_Pending.emplace(id, std::async(std::launch::async,
                [path = m_Packages.at(id).path, delay = m_LoadDelay, queued] {
                    if (!TraceTiming()) return LoadedChunk{Load(path, delay), {}, {}, {}};
                    const auto started = Clock::now();
                    auto scene = Load(path, delay);
                    return LoadedChunk{std::move(scene), queued, started, Clock::now()};
                }));
        }
    }
}

bool BuildingStream::Update(const Point& worldFoot, EntryVisibility visibility) {
    m_LastUpdateAttachMs = 0;
    const auto [x, y, z] = WorldToLocal(worldFoot);
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) return false;
    constexpr double tolerance = .025;
    const bool onBalcony = y < 0 && std::ranges::any_of(m_Balconies, [&](const Balcony& b) {
        return x >= b.left && x <= b.right && y >= b.front &&
               std::abs(z - b.level * m_Height) <= tolerance;
    });
    constexpr double escapeProjection = 3.10;
    const bool onEscape = m_RearEscape && y > m_Depth && y <= m_Depth + escapeProjection &&
                          x >= m_RearEscape->left && x <= m_RearEscape->end;
    const bool onEscapeFlight = onEscape && x >= m_RearEscape->start - .42;
    const bool inFootprint = m_Footprint.empty()
        ? (x >= 0 && x <= m_Width && y >= 0 && y <= m_Depth)
        : std::ranges::any_of(m_Footprint, [x, y](const auto& rect) {
              return x >= rect[0] && x <= rect[2] && y >= rect[1] && y <= rect[3];
          });
    const bool inside = onEscape || onBalcony || inFootprint;
    int level = -1;
    int stair = -1;
    if (inside) {
        const bool coreWidth = x >= m_Left && x <= m_Right;
        const bool atCore = coreWidth && y >= m_Start - .4 && y <= m_End + .4;
        const auto storey = z / m_Height;
        if (storey < -tolerance || storey > m_Floors - 1 + tolerance) return false;
        const int nearest = static_cast<int>(std::round(storey));
        if (std::abs(z - nearest * m_Height) <= tolerance) {
            level = nearest;
            if (onEscapeFlight) {
                if (y < m_Depth + escapeProjection / 2 && level > 0) stair = level - 1;
                if (y >= m_Depth + escapeProjection / 2 && level + 1 < m_Floors) stair = level;
            } else if (coreWidth && level > 0 && y >= m_End - .5 && y <= m_End + .55) {
                stair = level - 1;
            }
            if (atCore && y <= m_Start + .5 && level + 1 < m_Floors) stair = level;
        } else if (atCore || onEscapeFlight) {
            stair = static_cast<int>(std::floor(storey));
            if (stair < 0 || stair + 1 >= m_Floors) return false;
            level = m_Level == stair + 1 ? stair + 1 : stair;
        } else {
            return false;
        }
    }
    if ((m_Level < 0) != (level < 0)) {
        const bool atDoor = y >= -.5 && y <= .5 && std::abs(z) <= .025 &&
                            std::ranges::any_of(m_EntrySpans, [x](const auto& span) {
                                return x >= span[0] && x <= span[1];
                            });
        const bool atRearDischarge = m_RearEscape && x >= m_RearEscape->left &&
                                     x < m_RearEscape->start && std::abs(z) <= tolerance &&
                                     std::abs(y - m_Depth - escapeProjection) < .20;
        if (!atDoor && !atRearDischarge) return false;
    } else if (level != m_Level && (stair < 0 || std::abs(level - m_Level) != 1)) {
        return false;
    }

    auto basic = RequiredChunks(level, stair);
    bool previewEntry = false;
    for (auto& [id, door] : m_Doors) {
        if (!door.previewEntry) continue;
        if (level < 0 && !NearStreetDoor(door, {x, y, z})) {
            if (door.openness == 0) door.targetOpen = false;
            door.previewEntry = false;
        } else if (door.targetOpen || door.openness > 0) {
            previewEntry = true;
        } else {
            door.previewEntry = false;
        }
    }
    const bool retainOpenEntry = visibility == EntryVisibility::KeepWhileOpen;
    const bool exposed = retainOpenEntry && level < 0 && m_EntryExposed &&
                         std::ranges::any_of(m_Doors, [this](const auto& entry) {
                             return entry.second.openness > 0 && IsStreetDoor(entry.second);
                         });
    const bool nearOpenEntry = m_StaticOpenEntries && level < 0 && std::abs(z) <= tolerance &&
                               y >= -2.5 && y <= 0 &&
                               std::ranges::any_of(m_EntrySpans, [x, y](const auto& span) {
                                   const auto dx = x - std::clamp(x, span[0], span[1]);
                                   return std::hypot(dx, y) <= 2.5;
                               });
    if ((previewEntry && level <= 0) || exposed || nearOpenEntry)
        basic.insert(m_EntryChunks.begin(), m_EntryChunks.end());
    auto wanted = basic;
    if (level >= 0) {
        if (auto detail = Id("detail", level); m_Packages.contains(detail)) {
            wanted.insert(std::move(detail));
        }
    }
    QueueChunks(wanted);
    using namespace std::chrono_literals;
    const auto parsed = [](const auto& future) {
        return future.wait_for(0ms) == std::future_status::ready;
    };
    const bool ready = std::ranges::all_of(basic, [&](const auto& id) {
        return m_Resident.contains(id) || parsed(m_Pending.at(id));
    });
    if (m_Prefetch && !wanted.contains(m_Prefetch->id)) {
        const auto support = Id("floor", m_Prefetch->level);
        m_Prefetch->abandoned |= level < 0 || !(ready ? basic : m_Active).contains(support);
    }
    for (auto it = m_Pending.begin(); it != m_Pending.end();) {
        const bool needed = wanted.contains(it->first);
        const bool speculative = m_Prefetch && m_Prefetch->id == it->first;
        const bool preloading = speculative && !needed && !m_Prefetch->abandoned;
        // Keep the floor, stairs and their overhead surfaces out of the scene
        // until the complete required set is available.
        if (!parsed(it->second) || (needed && !ready) ||
            (preloading && (!ready || !m_Prefetch->allowUpload))) {
            ++it;
            continue;
        }
        LoadedChunk loaded{};
        try {
            loaded = it->second.get();
        } catch (...) {
            if (!speculative || needed) throw;
            m_NoPrefetch.insert(it->first);
            FinishPrefetch("rejected");
            it = m_Pending.erase(it);
            continue;
        }
        const auto started = TraceTiming() ? Clock::now() : Clock::time_point{};
        const auto bytes = preloading ? DetailBytes(*loaded.scene, *m_Prefetch->graph,
                                                   it->first, m_Prefetch->meshLimit) : 0;
        double attachMs = 0;
        if (needed || bytes) {
            const auto attachStarted = Clock::now();
            Attach(it->first, std::move(loaded.scene));
            attachMs = Milliseconds(Clock::now() - attachStarted);
            m_LastUpdateAttachMs += attachMs;
        }
        if (bytes) {
            m_Prefetch->uploadedBytes = bytes;
            if (TraceDetail()) {
                std::cout << "CITY_DETAIL published origin_x=" << m_Placement.origin[0]
                          << " chunk=" << it->first << " mesh_bytes=" << bytes << '\n';
            }
        } else if (speculative && !needed) {
            if (preloading) m_NoPrefetch.insert(it->first);
            FinishPrefetch(preloading ? "rejected" : "discarded");
        }
        if (TraceTiming()) {
            std::cout << "CITY_CHUNK " << (needed || bytes ? "attach" : "discard")
                      << " origin_x=" << m_Placement.origin[0] << " chunk=" << it->first
                      << " queue_ms=" << Milliseconds(loaded.started - loaded.queued)
                      << " load_ms=" << Milliseconds(loaded.finished - loaded.started)
                      << " ready_ms=" << Milliseconds(started - loaded.finished)
                      << " attach_ms=" << attachMs
                      << '\n';
        }
        it = m_Pending.erase(it);
    }
    if (ready) {
        m_Level = level;
        m_Active = wanted;
        if (m_Prefetch && wanted.contains(m_Prefetch->id) && Resident(m_Prefetch->id)) {
            if (m_Prefetch->uploadedBytes) m_PromotedDetail = *m_Prefetch;
            FinishPrefetch("promoted");
        }
        // Never unload through an open or partly closed street door.
        m_EntryExposed = retainOpenEntry && (level == 0 || exposed || (level < 0 && previewEntry));
        if (level >= 0 && previewEntry) {
            for (auto& [id, door] : m_Doors) door.previewEntry = false;
        }
    }
    if (m_Prefetch && m_Prefetch->abandoned && !wanted.contains(m_Prefetch->id) &&
        !m_Active.contains(m_Prefetch->id) && Resident(m_Prefetch->id)) {
        Release(m_Prefetch->id);
        FinishPrefetch("retired");
    }
    // On descent, keep a previously budgeted detail in the same optional
    // slot. It's still draw-masked and never becomes a structural dependency.
    if (ready && m_PromotedDetail && !wanted.contains(m_PromotedDetail->id)) {
        auto detail = std::move(*m_PromotedDetail);
        m_PromotedDetail.reset();
        if (!m_Prefetch && level >= 0 && detail.level == level + 1 &&
            basic.contains(Id("floor", detail.level)) && Resident(detail.id)) {
            detail.retained = true;
            detail.abandoned = false;
            if (TraceDetail()) {
                std::cout << "CITY_DETAIL retained origin_x=" << m_Placement.origin[0]
                          << " chunk=" << detail.id << " mesh_bytes=" << detail.uploadedBytes << '\n';
            }
            m_Prefetch.emplace(std::move(detail));
        }
    }
    for (auto it = m_Resident.begin(); it != m_Resident.end();) {
        const bool speculative = m_Prefetch && m_Prefetch->id == it->first;
        if (!wanted.contains(it->first) && !m_Active.contains(it->first) &&
            !(speculative && !m_Prefetch->abandoned)) {
            const auto obsolete = it++;
            Release(obsolete->first);
            if (speculative) FinishPrefetch("retired");
        } else {
            ++it;
        }
    }
    // Preparing an entry must not stall movement along the sidewalk.
    return ready || (level < 0 && m_Level < 0 && Resident("shell"));
}
