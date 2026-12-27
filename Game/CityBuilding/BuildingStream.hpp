#pragma once

#include <array>
#include <chrono>
#include <filesystem>
#include <future>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "Scene.hpp"

namespace My {
class BulletPhysicsManager;
class BuildingVisibility;

class BuildingStream {
   public:
    using Point = std::array<double, 3>;
    using Bounds = std::array<Point, 2>;
    enum class EntryVisibility { PositionOnly, KeepWhileOpen };
    struct Placement {
        Vector3f origin{0, 0, 0};
        float yawRadians = 0;
    };

    BuildingStream(const std::filesystem::path& manifest,
                   BulletPhysicsManager& physics,
                   std::chrono::milliseconds loadDelay = {});
    BuildingStream(const std::filesystem::path& manifest,
                   BulletPhysicsManager& physics,
                   std::chrono::milliseconds loadDelay, Placement placement);
    ~BuildingStream();

    // On false, keep the last accepted world-space position.
    bool Update(const Point& worldFoot, EntryVisibility visibility = EntryVisibility::PositionOnly);
    // With an exterior player position, a street door waits for its interior before opening.
    bool ToggleDoor(const std::string& id, std::optional<Point> worldFoot = std::nullopt);
    bool TickDoors(double seconds);
    Point WorldToLocal(const Point& point) const;
    std::vector<std::string> ResidentDoors() const;
    std::optional<double> DoorOpenness(const std::string& id) const;
    std::optional<bool> DoorTargetOpen(const std::string& id) const;
    std::optional<Point> DoorwayCenter(const std::string& id) const;
    bool DoorwayOccupied(const std::string& id, const Point& worldFoot,
                         double radius, double height) const;
    std::vector<std::string> ResidentChunks() const;
    // The visibility graph must outlive this stream's speculative request.
    bool PrefetchDetail(int level, const BuildingVisibility& graph, size_t fileLimit, size_t meshLimit);
    std::optional<int> PrefetchedLevel() const;
    void SetDetailPrefetchPriority(bool allowUpload);
    void MarkDetailDrawn(const std::string& id);
    int Level() const { return m_Level; }
    int Floors() const { return m_Floors; }
    const Placement& GetPlacement() const { return m_Placement; }
    double Width() const { return m_Width; }
    double FirstStreetEntryX() const { return m_FirstStreetEntryX; }
    double PreferredStreetEntryX() const { return m_PreferredStreetEntryX; }
    // The returned scene remains valid only until the next Update().
    const Scene* GetChunkScene(const std::string& id) const;
    bool Resident(const std::string& id) const { return GetChunkScene(id) != nullptr; }
    size_t ResidentCount() const { return m_Resident.size(); }
    size_t PeakResidentCount() const { return m_Peak; }
    size_t LoadCount() const { return m_Loads; }
    size_t ReleaseCount() const { return m_Releases; }
    double LastUpdateAttachMs() const { return m_LastUpdateAttachMs; }

   private:
    struct Package {
        std::filesystem::path path;
        bool collision = false;
    };
    using Clock = std::chrono::steady_clock;
    struct LoadedChunk {
        std::unique_ptr<Scene> scene;
        Clock::time_point queued, started, finished;
    };
    struct DetailPrefetch {
        int level;
        std::string id;
        const BuildingVisibility* graph;
        size_t meshLimit;
        size_t uploadedBytes = 0;
        bool allowUpload = true;
        bool drawn = false;
        bool abandoned = false;
        bool retained = false;
    };
    struct Balcony {
        int level;
        double left, right, front;
    };
    struct RearEscape {
        double left, start, end;
    };
    struct DoorLeaf {
        Vector3f pivot;
        float slide{}, turn{}, slideZ{};
        std::vector<std::string> nodes;
    };
    struct Door {
        std::string chunk;
        bool authoredOpen = false;
        bool targetOpen = false;
        bool previewEntry = false;
        double openness = 0;
        std::vector<DoorLeaf> leaves;
        std::optional<Bounds> doorway;
    };

    using Ids = std::set<std::string>;
    Ids RequiredChunks(int level, int stair) const;
    void QueueChunks(const Ids& chunks);
    bool IsStreetDoor(const Door& door) const;
    bool NearStreetDoor(const Door& door, const Point& localFoot) const;
    void Attach(const std::string& id, std::unique_ptr<Scene> scene);
    void Release(const std::string& id);
    void FinishPrefetch(const char* reason);
    void ApplyDoorPose(const Door& door, Scene& scene);
    static Matrix4X4f LeafTransform(const DoorLeaf& leaf, float delta);
    static Bounds FindDoorway(const Door& door, const Scene& scene);

    BulletPhysicsManager& m_Physics;
    std::chrono::milliseconds m_LoadDelay;
    const Placement m_Placement;
    Matrix4X4f m_LocalToWorld;
    double m_Width{}, m_Depth{}, m_Height{};
    double m_Left{}, m_Right{}, m_Start{}, m_End{};
    double m_FirstStreetEntryX{};
    double m_PreferredStreetEntryX{};
    std::vector<std::array<double, 2>> m_EntrySpans;
    std::vector<std::array<double, 4>> m_Footprint;
    std::vector<Balcony> m_Balconies;
    std::optional<RearEscape> m_RearEscape;
    int m_Floors{};
    int m_Level = -1;
    bool m_StaticOpenEntries = false;
    bool m_EntryExposed = false;
    Ids m_Active;
    Ids m_EntryChunks;
    std::map<std::string, Package> m_Packages;
    std::map<std::string, Door> m_Doors;
    std::map<std::string, std::unique_ptr<Scene>> m_Resident;
    std::map<std::string, std::future<LoadedChunk>> m_Pending;
    std::optional<DetailPrefetch> m_Prefetch;
    std::optional<DetailPrefetch> m_PromotedDetail;
    Ids m_NoPrefetch;
    size_t m_Peak{}, m_Loads{}, m_Releases{};
    double m_LastUpdateAttachMs{};
};
}  // namespace My
