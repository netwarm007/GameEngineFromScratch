#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "VegetationCatalog.hpp"

namespace My {

enum class VegetationChunkState : uint8_t {
    kMissing = 0,
    kRequested,
    kReady,
    kFallback,
};

struct VegetationChunkStatus {
    std::string chunkId;
    VegetationChunkState state = VegetationChunkState::kMissing;
    std::uint64_t requestGeneration = 0;
};

class VegetationStreamingState {
   public:
    std::uint64_t Request(const std::string& chunkId);
    bool Cancel(const std::string& chunkId);
    bool Publish(const std::string& chunkId,
                 std::uint64_t requestGeneration);
    bool PublishFallback(const std::string& chunkId,
                         std::uint64_t requestGeneration);
    bool Deactivate(const std::string& chunkId);

    VegetationChunkStatus Get(const std::string& chunkId) const;
    std::vector<std::string> ReadyChunks() const;
    std::unordered_set<std::string> MissingChunks() const;

   private:
    std::unordered_map<std::string, VegetationChunkStatus> m_Chunks;
    std::uint64_t m_NextGeneration = 1;
};

struct VegetationChunkLoadResult {
    std::string chunkId;
    std::uint64_t requestGeneration = 0;
    bool loaded = false;
    std::string error;
    std::vector<VegetationPlacement> placements;
};

class Scene;
class VegetationStreamingWorker;

bool PublishVegetationChunkToScene(
    Scene& scene,
    const VegetationChunkLoadResult& result,
    const VegetationStreamingWorker& streaming,
    std::string& error);

bool RemoveVegetationChunkFromScene(Scene& scene,
                                    const std::string& chunkId,
                                    std::string& error);

class VegetationStreamingWorker {
   public:
    using Loader = std::function<bool(
        const std::string&,
        std::vector<VegetationPlacement>&,
        std::string&)>;

    explicit VegetationStreamingWorker(Loader loader);
    ~VegetationStreamingWorker();

    VegetationStreamingWorker(const VegetationStreamingWorker&) = delete;
    VegetationStreamingWorker& operator=(const VegetationStreamingWorker&) =
        delete;

    // State and completion methods are called by one owner thread. The loader
    // callback alone runs on the background worker.
    std::uint64_t Request(const std::string& chunkId);
    bool Cancel(const std::string& chunkId);
    bool Deactivate(const std::string& chunkId);

    VegetationChunkStatus Get(const std::string& chunkId) const;
    std::vector<VegetationChunkLoadResult> TakeCompleted();
    std::vector<VegetationChunkLoadResult> WaitForCompleted(
        std::chrono::milliseconds timeout);

   private:
    struct WorkItem {
        std::string chunkId;
        std::uint64_t requestGeneration = 0;
    };

    void Run();

    Loader m_Loader;
    VegetationStreamingState m_State;
    std::mutex m_Mutex;
    std::condition_variable m_WorkAvailable;
    std::condition_variable m_CompletionAvailable;
    std::deque<WorkItem> m_WorkQueue;
    std::vector<VegetationChunkLoadResult> m_Completed;
    std::unordered_map<std::string, std::uint64_t> m_PendingGenerations;
    bool m_Stopping = false;
    std::thread m_Worker;
};

}  // namespace My
