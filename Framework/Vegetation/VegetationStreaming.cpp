#include "VegetationStreaming.hpp"

#include <cstddef>
#include <exception>
#include <stdexcept>
#include <utility>

#include "Scene.hpp"

namespace My {

bool PublishVegetationChunkToScene(
    Scene& scene,
    const VegetationChunkLoadResult& result,
    const VegetationStreamingWorker& streaming,
    std::string& error) {
    if (result.chunkId.empty() || !result.requestGeneration) {
        error = "vegetation chunk result has an invalid identity";
        return false;
    }
    const auto status = streaming.Get(result.chunkId);
    const auto expectedState = result.loaded ? VegetationChunkState::kReady
                                             : VegetationChunkState::kFallback;
    if (status.requestGeneration != result.requestGeneration ||
        status.state != expectedState) {
        error = "vegetation chunk result is stale or no longer active";
        return false;
    }
    if (!result.loaded) {
        error = result.error.empty()
                    ? "vegetation chunk load failed without an error"
                    : result.error;
        return false;
    }
    for (std::size_t index = 0; index < result.placements.size(); ++index) {
        if (result.placements[index].chunkId != result.chunkId) {
            error = "vegetation placement chunk mismatch at result offset " +
                    std::to_string(index);
            return false;
        }
    }

    std::vector<VegetationPlacement> placements;
    const auto& current = scene.GetVegetationPlacements();
    if (result.placements.size() > placements.max_size() - current.size()) {
        error = "vegetation chunk exceeds scene placement capacity";
        return false;
    }
    placements.reserve(current.size() + result.placements.size());
    for (const auto& placement : current) {
        if (placement.chunkId != result.chunkId) {
            placements.push_back(placement);
        }
    }
    placements.insert(placements.end(), result.placements.begin(),
                     result.placements.end());
    return scene.ReplaceVegetationPlacements(std::move(placements), error);
}

bool RemoveVegetationChunkFromScene(Scene& scene,
                                    const std::string& chunkId,
                                    std::string& error) {
    if (chunkId.empty()) {
        error = "vegetation chunk ID is empty";
        return false;
    }
    std::vector<VegetationPlacement> placements;
    const auto& current = scene.GetVegetationPlacements();
    placements.reserve(current.size());
    for (const auto& placement : current) {
        if (placement.chunkId != chunkId) {
            placements.push_back(placement);
        }
    }
    return scene.ReplaceVegetationPlacements(std::move(placements), error);
}

std::uint64_t VegetationStreamingState::Request(
    const std::string& chunkId) {
    if (chunkId.empty()) {
        return 0;
    }
    auto& status = m_Chunks[chunkId];
    if (status.state == VegetationChunkState::kReady ||
        status.state == VegetationChunkState::kRequested) {
        return status.requestGeneration;
    }
    status.chunkId = chunkId;
    status.requestGeneration = m_NextGeneration++;
    status.state = VegetationChunkState::kRequested;
    return status.requestGeneration;
}

bool VegetationStreamingState::Cancel(const std::string& chunkId) {
    auto it = m_Chunks.find(chunkId);
    if (it == m_Chunks.end() ||
        it->second.state != VegetationChunkState::kRequested) {
        return false;
    }
    it->second.state = VegetationChunkState::kMissing;
    ++it->second.requestGeneration;
    return true;
}

bool VegetationStreamingState::Publish(
    const std::string& chunkId,
    std::uint64_t requestGeneration) {
    auto it = m_Chunks.find(chunkId);
    if (it == m_Chunks.end() ||
        it->second.state != VegetationChunkState::kRequested ||
        it->second.requestGeneration != requestGeneration) {
        return false;
    }
    it->second.state = VegetationChunkState::kReady;
    return true;
}

bool VegetationStreamingState::PublishFallback(
    const std::string& chunkId,
    std::uint64_t requestGeneration) {
    auto it = m_Chunks.find(chunkId);
    if (it == m_Chunks.end() ||
        it->second.state != VegetationChunkState::kRequested ||
        it->second.requestGeneration != requestGeneration) {
        return false;
    }
    it->second.state = VegetationChunkState::kFallback;
    return true;
}

bool VegetationStreamingState::Deactivate(const std::string& chunkId) {
    auto it = m_Chunks.find(chunkId);
    if (it == m_Chunks.end()) {
        return false;
    }
    it->second.state = VegetationChunkState::kMissing;
    ++it->second.requestGeneration;
    return true;
}

VegetationChunkStatus VegetationStreamingState::Get(
    const std::string& chunkId) const {
    const auto it = m_Chunks.find(chunkId);
    if (it == m_Chunks.end()) {
        return VegetationChunkStatus{
            chunkId, VegetationChunkState::kMissing, 0};
    }
    return it->second;
}

std::vector<std::string> VegetationStreamingState::ReadyChunks() const {
    std::vector<std::string> ready;
    for (const auto& [chunkId, status] : m_Chunks) {
        if (status.state == VegetationChunkState::kReady ||
            status.state == VegetationChunkState::kFallback) {
            ready.push_back(chunkId);
        }
    }
    return ready;
}

std::unordered_set<std::string>
VegetationStreamingState::MissingChunks() const {
    std::unordered_set<std::string> missing;
    for (const auto& [chunkId, status] : m_Chunks) {
        if (status.state == VegetationChunkState::kMissing) {
            missing.insert(chunkId);
        }
    }
    return missing;
}

VegetationStreamingWorker::VegetationStreamingWorker(Loader loader)
    : m_Loader(std::move(loader)) {
    if (!m_Loader) {
        throw std::invalid_argument("Vegetation chunk loader is required");
    }
    m_Worker = std::thread(&VegetationStreamingWorker::Run, this);
}

VegetationStreamingWorker::~VegetationStreamingWorker() {
    {
        std::lock_guard lock(m_Mutex);
        m_Stopping = true;
    }
    m_WorkAvailable.notify_one();
    if (m_Worker.joinable()) {
        m_Worker.join();
    }
}

std::uint64_t VegetationStreamingWorker::Request(
    const std::string& chunkId) {
    if (chunkId.empty()) {
        return 0;
    }
    const auto previous = m_State.Get(chunkId);
    const auto generation = m_State.Request(chunkId);
    if (previous.state == VegetationChunkState::kReady) {
        return generation;
    }

    {
        std::lock_guard lock(m_Mutex);
        const auto pending = m_PendingGenerations.find(chunkId);
        if (pending != m_PendingGenerations.end() &&
            pending->second == generation) {
            return generation;
        }
        m_PendingGenerations[chunkId] = generation;
        m_WorkQueue.push_back(WorkItem{chunkId, generation});
    }
    m_WorkAvailable.notify_one();
    return generation;
}

bool VegetationStreamingWorker::Cancel(const std::string& chunkId) {
    return m_State.Cancel(chunkId);
}

bool VegetationStreamingWorker::Deactivate(const std::string& chunkId) {
    return m_State.Deactivate(chunkId);
}

VegetationChunkStatus VegetationStreamingWorker::Get(
    const std::string& chunkId) const {
    return m_State.Get(chunkId);
}

std::vector<VegetationChunkLoadResult>
VegetationStreamingWorker::TakeCompleted() {
    std::vector<VegetationChunkLoadResult> completed;
    {
        std::lock_guard lock(m_Mutex);
        completed.swap(m_Completed);
    }

    std::vector<VegetationChunkLoadResult> accepted;
    accepted.reserve(completed.size());
    for (auto& result : completed) {
        {
            std::lock_guard lock(m_Mutex);
            const auto pending = m_PendingGenerations.find(result.chunkId);
            if (pending != m_PendingGenerations.end() &&
                pending->second == result.requestGeneration) {
                m_PendingGenerations.erase(pending);
            }
        }
        const bool published =
            result.loaded
                ? m_State.Publish(result.chunkId, result.requestGeneration)
                : m_State.PublishFallback(result.chunkId,
                                          result.requestGeneration);
        if (published) {
            accepted.push_back(std::move(result));
        }
    }
    return accepted;
}

std::vector<VegetationChunkLoadResult>
VegetationStreamingWorker::WaitForCompleted(
    std::chrono::milliseconds timeout) {
    {
        std::unique_lock lock(m_Mutex);
        m_CompletionAvailable.wait_for(
            lock, timeout,
            [this] { return !m_Completed.empty() || m_Stopping; });
    }
    return TakeCompleted();
}

void VegetationStreamingWorker::Run() {
    for (;;) {
        WorkItem work;
        {
            std::unique_lock lock(m_Mutex);
            m_WorkAvailable.wait(lock, [this] {
                return m_Stopping || !m_WorkQueue.empty();
            });
            if (m_Stopping) {
                return;
            }
            work = std::move(m_WorkQueue.front());
            m_WorkQueue.pop_front();
        }

        VegetationChunkLoadResult result;
        result.chunkId = std::move(work.chunkId);
        result.requestGeneration = work.requestGeneration;
        try {
            result.loaded = m_Loader(result.chunkId, result.placements,
                                     result.error);
            if (!result.loaded) {
                result.placements.clear();
                if (result.error.empty()) {
                    result.error =
                        "Vegetation chunk loader failed without an error";
                }
            } else {
                result.error.clear();
            }
        } catch (const std::exception& exception) {
            result.loaded = false;
            result.placements.clear();
            result.error = exception.what();
            if (result.error.empty()) {
                result.error =
                    "Vegetation chunk loader raised an exception";
            }
        }

        {
            std::lock_guard lock(m_Mutex);
            m_Completed.push_back(std::move(result));
        }
        m_CompletionAvailable.notify_all();
    }
}

}  // namespace My
