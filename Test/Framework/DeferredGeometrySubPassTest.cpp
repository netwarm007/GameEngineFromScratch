#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "DeferredGeometrySubPass.hpp"
#include "GraphicsManager.hpp"
#include "IPipelineStateManager.hpp"
#include "ISceneManager.hpp"
#include "Scene.hpp"

using namespace My;

namespace {
int failures = 0;

void Expect(bool condition, const char* what) {
    if (!condition) {
        std::cerr << "FAILED: " << what << '\n';
        ++failures;
    }
}

class FakeScenes : public ISceneManager {
   public:
    int Initialize() override { return 0; }
    void Finalize() override {}
    void Tick() override {}
    int LoadScene(const char*) override { return 0; }
    uint64_t GetSceneRevision() const override { return 1; }
    const std::shared_ptr<Scene> GetSceneForRendering() const override {
        return {};
    }
    const std::shared_ptr<Scene> GetSceneForPhysicalSimulation() const override {
        return {};
    }
    void ResetScene() override {}
    std::weak_ptr<BaseSceneNode> GetRootNode() const override { return {}; }
    std::weak_ptr<SceneGeometryNode> GetSceneGeometryNode(
        const std::string&) const override {
        return {};
    }
    std::weak_ptr<SceneObjectGeometry> GetSceneGeometryObject(
        const std::string&) const override {
        return {};
    }
};

class RecordingPipelines : public IPipelineStateManager {
   public:
    int Initialize() override { return 0; }
    void Finalize() override {}
    bool RegisterPipelineState(PipelineState&) override { return true; }
    void UnregisterPipelineState(PipelineState&) override {}
    void Clear() override {}
    const std::shared_ptr<PipelineState> GetPipelineState(
        std::string name) const override {
        requests.push_back(name);
        return pipeline;
    }

    std::shared_ptr<PipelineState> pipeline =
        std::make_shared<PipelineState>();
    mutable std::vector<std::string> requests;
};

class RecordingGraphics : public GraphicsManager {
   public:
    using GraphicsManager::GraphicsManager;
    void SetPipelineState(const std::shared_ptr<PipelineState>& pipeline,
                          const Frame&) override {
        bound.push_back(pipeline);
    }
    void DrawBatch(const Frame&) override { ++batches; }
    void SetShadowMaps(const Frame&) override { ++shadowMaps; }

    std::vector<std::shared_ptr<PipelineState>> bound;
    int batches = 0;
    int shadowMaps = 0;
};
}  // namespace

int main() {
    FakeScenes scenes;
    RecordingPipelines pipelines;
    RecordingGraphics graphics(scenes, pipelines);
    Frame frame;

    DeferredGeometrySubPass pass(&graphics, &pipelines);
    pass.Draw(frame);

    Expect(pipelines.requests.size() == 1 &&
               pipelines.requests[0] == "DEFERRED_GBUFFER",
           "deferred geometry requests the G-buffer pipeline");
    Expect(graphics.bound.size() == 1 && graphics.bound[0] == pipelines.pipeline,
           "the resolved pipeline is bound once");
    Expect(graphics.shadowMaps == 1, "shadow map state is bound once");
    Expect(graphics.batches == 1, "the scene batch is drawn once");

    if (failures) return 1;
    std::cout << "deferred geometry sub-pass tests passed\n";
    return 0;
}
