#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "DeferredGeometryPass.hpp"
#include "DeferredGeometrySubPass.hpp"
#include "DeferredLightingPass.hpp"
#include "DeferredLightingSubPass.hpp"
#include "ForwardGeometryPass.hpp"
#include "GraphicsManager.hpp"
#include "IPipelineStateManager.hpp"
#include "ISceneManager.hpp"
#include "Scene.hpp"

// K-33: the deferred pass set (stage 1 sub-pass wiring, stage 4 pass
// composition and G-buffer publication). GPU-free by design.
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

    {
        RecordingPipelines resolvePipelines;
        RecordingGraphics resolveGraphics(scenes, resolvePipelines);
        Frame resolveFrame;

        DeferredLightingSubPass subPass(&resolveGraphics, &resolvePipelines);
        subPass.Draw(resolveFrame);

        Expect(resolvePipelines.requests.size() == 1 &&
                   resolvePipelines.requests[0] == "DEFERRED_LIGHTING",
               "deferred lighting requests the resolve pipeline");
        Expect(resolveGraphics.batches == 1 && resolveGraphics.shadowMaps == 1,
               "the resolve replays the batch with shadow state bound");
    }

    // Each deferred pass owns its half of the target contract: the geometry pass
    // fills both attachments and clears depth, the resolve pass goes back to the
    // final color target and keeps the depth it lights against. Forward (with the
    // switch off) must be unaffected.
    {
        Frame passFrame;
        passFrame.clearRT = false;
        passFrame.clearDepth = false;
        passFrame.bGBuffer = true;

        DeferredGeometryPass geometry(&graphics, &pipelines);
        geometry.BeginPass(passFrame);
        Expect(passFrame.renderToTexture && passFrame.bGBuffer,
               "the geometry pass targets the G-buffer");
        Expect(passFrame.clearRT && passFrame.clearDepth,
               "the geometry pass clears color and depth");

        DeferredLightingPass lighting(&graphics, &pipelines);
        lighting.BeginPass(passFrame);
        Expect(!passFrame.bGBuffer && passFrame.renderToTexture,
               "the lighting pass targets the final color texture");
        Expect(passFrame.clearRT && !passFrame.clearDepth,
               "the lighting pass clears color only");

        ForwardGeometryPass forward(&graphics, &pipelines);
        forward.EnableRenderToTexture();
        forward.BeginPass(passFrame);
        Expect(!passFrame.bGBuffer && passFrame.renderToTexture &&
                   passFrame.clearRT && passFrame.clearDepth,
               "forward keeps a single target and a full clear");
    }

    // The resolve pass opts the per-draw material slots 4/5 over to the G-buffer
    // for its duration only; the G-buffer pass must not sample its own
    // attachments, so the flags are mutually exclusive.
    {
        Frame bindFrame;
        Texture2D g0;
        g0.handler = 1;
        Texture2D g1;
        g1.handler = 2;
        bindFrame.gbufferTextures = {g0, g1};

        DeferredGeometryPass geometryPass(&graphics, &pipelines);
        geometryPass.BeginPass(bindFrame);
        Expect(!bindFrame.resolveGBuffer,
               "the G-buffer pass does not sample its own attachments");

        DeferredLightingPass lightingPass(&graphics, &pipelines);
        lightingPass.BeginPass(bindFrame);
        Expect(bindFrame.resolveGBuffer && !bindFrame.bGBuffer,
               "the lighting pass resolves the G-buffer into the color target");
    }

    if (failures) return 1;
    std::cout << "deferred pass set tests passed\n";
    return 0;
}
