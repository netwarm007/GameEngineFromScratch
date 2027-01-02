/*
 * K-39 P1 compute foundation, headless contract checks.
 *
 * Covers the shared stage vocabulary (group-count conversion, validation) and
 * the ordering the dispatch pass drives through IGraphicsManager. The BRDF
 * integrator is asserted here too, because keeping it byte-for-byte on the
 * legacy single-slot path is part of the P1 completion evidence.
 */
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "BRDFIntegrator.hpp"
#include "BaseDispatchPass.hpp"
#include "ComputeStructure.hpp"
#include "GraphicsManager.hpp"
#include "IPipelineStateManager.hpp"

using namespace My;

namespace {
int failures = 0;

void Expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAILED: " << message << '\n';
        ++failures;
    }
}

class TestPipelines : public IPipelineStateManager {
   public:
    int Initialize() override { return 0; }
    void Finalize() override {}
    bool RegisterPipelineState(PipelineState&) override { return true; }
    void UnregisterPipelineState(PipelineState&) override {}
    void Clear() override {}
    const std::shared_ptr<PipelineState> GetPipelineState(
        std::string name) const override {
        requests.push_back(name);
        pipeline->pipelineStateName = name;
        return pipeline;
    }

    std::shared_ptr<PipelineState> pipeline = std::make_shared<PipelineState>();
    mutable std::vector<std::string> requests;
};

// Records the compute contract in call order so the sequence itself is the
// thing under test.
class RecordingGraphics : public GraphicsManager {
   public:
    using GraphicsManager::GraphicsManager;

    void Tag(Texture2D& texture, const std::string& name) { tags[&texture] = name; }
    void Tag(ComputeBuffer& buffer, const std::string& name) { bufferTags[&buffer] = name; }

    void SetPipelineState(const std::shared_ptr<PipelineState>& pipeline,
                          const Frame&) override {
        events.push_back("pipeline:" + pipeline->pipelineStateName);
    }
    void GenerateTextureForWrite(Texture2D& texture) override {
        events.push_back("generate:" + std::to_string(texture.width) + "x" +
                         std::to_string(texture.height) + ":" +
                         std::to_string(static_cast<int>(texture.pixel_format)));
        texture.buff = 1;
    }
    void BindTextureForWrite(Texture2D& texture, const uint32_t slot) override {
        events.push_back("legacybind:" + std::to_string(slot) + ":" + tags[&texture]);
        ++legacyBinds;
    }
    void BindTextureForAccess(Texture2D& texture, const uint32_t slot,
                              const ComputeAccess access) override {
        events.push_back(std::string("bind:") + tags[&texture] + ":" +
                         std::to_string(slot) + ":" +
                         (access == ComputeAccess::ReadWrite ? "rw" : "w"));
        ++binds;
    }
    void BindBufferForAccess(ComputeBuffer& buffer, const uint32_t slot,
                             const ComputeAccess access) override {
        events.push_back(std::string("bindbuf:") + bufferTags[&buffer] + ":" +
                         std::to_string(slot) + ":" +
                         (access == ComputeAccess::ReadWrite ? "rw" : "w"));
        ++bufferBinds;
    }
    void BarrierCompute() override {
        events.push_back("barrier");
        ++barriers;
    }
    void Dispatch(const uint32_t width, const uint32_t height,
                  const uint32_t depth) override {
        events.push_back("dispatch:" + std::to_string(width) + "x" +
                         std::to_string(height) + "x" + std::to_string(depth));
        ++dispatches;
    }
    void BeginCompute() override { events.push_back("begin"); }
    void EndCompute() override { events.push_back("end"); }

    bool staged = true;
    bool SupportsComputeStages() const override { return staged; }

    std::vector<std::string> events;
    std::map<Texture2D*, std::string> tags;
    std::map<ComputeBuffer*, std::string> bufferTags;
    int binds = 0;
    int bufferBinds = 0;
    int barriers = 0;
    int dispatches = 0;
    int legacyBinds = 0;
};

// Exposes the protected driver so the sequence can be exercised directly.
class StagedPass : public BaseDispatchPass {
   public:
    using BaseDispatchPass::BaseDispatchPass;
    void Dispatch(Frame&) override {}
    void RunStages(Frame& frame, const std::vector<ComputeStage>& stages) {
        DispatchStages(frame, stages);
    }
};

Texture2D MakeStorage(uint32_t width, uint32_t height, PIXEL_FORMAT format) {
    Texture2D texture;
    texture.width = width;
    texture.height = height;
    texture.pixel_format = format;
    texture.buff = 1;
    return texture;
}
}  // namespace

void TestGroupCount() {
    ComputeStage stage;
    stage.extent = {{7, 3, 1}};
    stage.threadGroupSize = {{4, 4, 1}};
    auto groups = ComputeGroupCount(stage);
    Expect(groups[0] == 2 && groups[1] == 1 && groups[2] == 1,
           "a 7x3 extent with 4x4 groups needs 2x1 groups");

    stage.extent = {{8, 8, 1}};
    groups = ComputeGroupCount(stage);
    Expect(groups[0] == 2 && groups[1] == 2,
           "an aligned extent rounds to the exact group count");

    stage.extent = {{1, 1, 1}};
    stage.threadGroupSize = {{32, 32, 1}};
    groups = ComputeGroupCount(stage);
    Expect(groups[0] == 1 && groups[1] == 1 && groups[2] == 1,
           "a one-thread extent never dispatches zero groups");
}

void TestValidation() {
    auto target = MakeStorage(7, 3, PIXEL_FORMAT::RGBA32);
    ComputeStage stage;
    stage.pipelineStateName = "A";
    stage.extent = {{7, 3, 1}};
    stage.bindings.push_back({&target, nullptr, 0, ComputeAccess::WriteOnly});

    Expect(ValidateComputeStages({stage}).empty(), "a single stage is valid");
    Expect(!ValidateComputeStages({}).empty(), "an empty pass is rejected");

    stage.pipelineStateName.clear();
    Expect(!ValidateComputeStages({stage}).empty(), "a stage without a pipeline is rejected");
    stage.pipelineStateName = "A";

    stage.extent = {{0, 3, 1}};
    Expect(!ValidateComputeStages({stage}).empty(), "a zero extent is rejected");
    stage.extent = {{7, 3, 1}};

    stage.threadGroupSize = {{33, 33, 1}};
    Expect(!ValidateComputeStages({stage}).empty(),
           "a thread group over 1024 threads is rejected");
    stage.threadGroupSize = {{1, 1, 1}};

    stage.bindings[0].slot = kMaxComputeStorageSlots;
    Expect(!ValidateComputeStages({stage}).empty(), "an out-of-range slot is rejected");
    stage.bindings[0].slot = 0;

    stage.bindings[0].texture = nullptr;
    Expect(!ValidateComputeStages({stage}).empty(), "a binding without a texture is rejected");
    stage.bindings[0].texture = &target;

    auto untyped = MakeStorage(7, 3, PIXEL_FORMAT::RGBA8);
    stage.bindings[0].texture = &untyped;
    Expect(!ValidateComputeStages({stage}).empty(),
           "a non-float storage texture is rejected");
    stage.bindings[0].texture = &target;

    auto unallocated = MakeStorage(0, 0, PIXEL_FORMAT::RGBA32);
    unallocated.buff = 0;
    stage.bindings[0].texture = &unallocated;
    Expect(!ValidateComputeStages({stage}).empty(),
           "an unallocated storage texture is rejected");
    stage.bindings[0].texture = &target;

    stage.extent = {{8, 3, 1}};
    Expect(!ValidateComputeStages({stage}).empty(),
           "an extent wider than the storage texture is rejected");
    stage.extent = {{7, 3, 1}};

    stage.bindings.push_back({&target, nullptr, 0, ComputeAccess::ReadWrite});
    Expect(!ValidateComputeStages({stage}).empty(),
           "a stage cannot bind the same slot twice");
    stage.bindings.pop_back();

    // Slot element types are fixed for the whole pass: the descriptor table is
    // shared while each stage brings its own root signature.
    auto wide = MakeStorage(7, 3, PIXEL_FORMAT::RG32);
    ComputeStage second;
    second.pipelineStateName = "B";
    second.extent = {{7, 3, 1}};
    second.bindings.push_back({&wide, nullptr, 0, ComputeAccess::ReadWrite});
    second.bindings.push_back({&target, nullptr, 1, ComputeAccess::WriteOnly});
    Expect(!ValidateComputeStages({stage, second}).empty(),
           "a slot cannot change element type between stages");
    second.bindings[0].texture = &target;
    auto other = MakeStorage(7, 3, PIXEL_FORMAT::RGBA32);
    second.bindings[1].texture = &other;
    Expect(ValidateComputeStages({stage, second}).empty(),
           "a second stage may read slot 0 and write slot 1");

    // Review item (K-39 P1.3): one resource on two slots would build two UAVs
    // for the same resource, so the contract refuses it instead of leaving the
    // "last writer wins" outcome undefined.
    ComputeStage aliased;
    aliased.pipelineStateName = "C";
    aliased.extent = {{7, 3, 1}};
    aliased.bindings.push_back({&target, nullptr, 0, ComputeAccess::WriteOnly});
    aliased.bindings.push_back({&target, nullptr, 1, ComputeAccess::WriteOnly});
    Expect(!ValidateComputeStages({aliased}).empty(),
           "the same texture may not sit on two slots");

    // Review item: the group-limit branch had no case until now.
    ComputeStage huge;
    huge.pipelineStateName = "D";
    huge.extent = {{kMaxComputeGroupsYZ + 1, 1, 1}};
    huge.bindings.push_back({&target, nullptr, 0, ComputeAccess::WriteOnly});
    Expect(!ValidateComputeStages({huge}).empty(),
           "a grid beyond the group limit is rejected");
    auto wideTarget = MakeStorage(kMaxComputeGroupsYZ + 8u, kMaxComputeGroupsYZ + 8u,
                                  PIXEL_FORMAT::RGBA32);
    ComputeStage atLimit;
    atLimit.pipelineStateName = "D2";
    atLimit.extent = {{kMaxComputeGroupsYZ, kMaxComputeGroupsYZ, 1}};
    atLimit.bindings.push_back({&wideTarget, nullptr, 0, ComputeAccess::WriteOnly});
    Expect(ValidateComputeStages({atLimit}).empty(),
           "a grid at the group limit is still accepted");

    ComputeBuffer params;
    params.stride = 16;
    params.count = 4;
    params.size = 64;
    params.handle = 1;
    ComputeStage buffered;
    buffered.pipelineStateName = "E";
    buffered.extent = {{7, 3, 1}};
    buffered.bindings.push_back({nullptr, &params, 0, ComputeAccess::WriteOnly});
    Expect(ValidateComputeStages({buffered}).empty(), "a valid buffer binding is accepted");
    params.stride = 6;
    Expect(!ValidateComputeStages({buffered}).empty(),
           "a stride that is not 4-byte aligned is rejected");
    params.stride = 16;
    params.size = 65;
    Expect(!ValidateComputeStages({buffered}).empty(),
           "a buffer size inconsistent with stride and count is rejected");
    params.size = 16 * 4;
    // Review item (K-39 P1.3, PM #166): the stride*count product must not wrap.
    // These fields are all uint32, so a 32-bit multiply folds 4 * 0x40000001 back
    // to 4; the descriptor would then look self-consistent while declaring over a
    // billion elements, and the UAV binding would write past the allocation.
    ComputeBuffer wrapped;
    wrapped.handle = 3;
    wrapped.stride = 4;
    wrapped.count = 0x40000001u;
    wrapped.size = 4;
    ComputeStage wrapping;
    wrapping.pipelineStateName = "E2";
    wrapping.extent = {{7, 3, 1}};
    wrapping.bindings.push_back({nullptr, &wrapped, 4, ComputeAccess::WriteOnly});
    Expect(!ValidateComputeStages({wrapping}).empty(),
           "a stride/count product that wraps in 32 bits is rejected");
    // The same descriptor with the honest 64-bit product is fine.
    wrapped.count = 1;
    Expect(ValidateComputeStages({wrapping}).empty(),
           "a small buffer that cannot overflow is accepted");
    // The pass-wide slot table also refuses one buffer on two slots, so this
    // coexistence case must use a second buffer: slot 3 holds a different
    // resource than slot 0, next to a texture on slot 2.
    ComputeBuffer aux;
    aux.stride = 16;
    aux.count = 2;
    aux.size = 32;
    aux.handle = 2;
    ComputeStage mixed;
    mixed.pipelineStateName = "F";
    mixed.extent = {{7, 3, 1}};
    mixed.bindings.push_back({&target, nullptr, 2, ComputeAccess::WriteOnly});
    mixed.bindings.push_back({nullptr, &aux, 3, ComputeAccess::WriteOnly});
    Expect(ValidateComputeStages({buffered, mixed}).empty(),
           "buffer and texture slots may coexist across stages");
    ComputeStage aliased2;
    aliased2.pipelineStateName = "F2";
    aliased2.extent = {{7, 3, 1}};
    aliased2.bindings.push_back({nullptr, &params, 1, ComputeAccess::WriteOnly});
    Expect(!ValidateComputeStages({buffered, aliased2}).empty(),
           "the same buffer may not sit on two slots across stages");
    // Review requirement two (PM #166): for a buffer the identity is its device
    // handle, not the wrapper object, because TrackComputeResource de-duplicates
    // by resource. The same handle inside a second ComputeBuffer must still be
    // refused, while a genuinely different handle must stay legal.
    ComputeBuffer twin;
    twin.stride = 16;
    twin.count = 4;
    twin.size = 64;
    twin.handle = 1;  // same handle as `params`, different object
    ComputeStage aliased3;
    aliased3.pipelineStateName = "F3";
    aliased3.extent = {{7, 3, 1}};
    aliased3.bindings.push_back({nullptr, &twin, 1, ComputeAccess::WriteOnly});
    Expect(!ValidateComputeStages({buffered, aliased3}).empty(),
           "the same handle behind two buffer objects is still an alias");
    twin.handle = 9;  // a genuinely different resource now
    Expect(ValidateComputeStages({buffered, aliased3}).empty(),
           "distinct handles are distinct resources");
    ComputeStage swappedKind;
    swappedKind.pipelineStateName = "G";
    swappedKind.extent = {{7, 3, 1}};
    swappedKind.bindings.push_back({&target, nullptr, 0, ComputeAccess::WriteOnly});
    Expect(!ValidateComputeStages({buffered, swappedKind}).empty(),
           "a slot may not change from buffer to texture between stages");
}

void TestBufferSequence() {
    RecordingGraphics graphics;
    TestPipelines pipelines;
    StagedPass pass(&graphics, &pipelines);

    auto target = MakeStorage(8, 8, PIXEL_FORMAT::RGBA32);
    ComputeBuffer params;
    params.stride = 16;
    params.count = 8;
    params.size = 128;
    params.handle = 7;
    graphics.Tag(target, "target");
    graphics.Tag(params, "params");

    ComputeStage stage;
    stage.pipelineStateName = "STEP";
    stage.extent = {{8, 8, 1}};
    stage.bindings.push_back({nullptr, &params, 0, ComputeAccess::WriteOnly});
    stage.bindings.push_back({&target, nullptr, 1, ComputeAccess::ReadWrite});

    Frame frame;
    pass.RunStages(frame, {stage});
    const std::vector<std::string> expected{
        "pipeline:STEP", "bindbuf:params:0:w", "bind:target:1:rw",
        "dispatch:8x8x1", "barrier"};
    Expect(graphics.events == expected,
           "buffer and texture bindings run in declared slot order");
    Expect(graphics.bufferBinds == 1 && graphics.binds == 1,
           "each resource kind reaches its own backend call");
}

void TestStageSequence() {
    RecordingGraphics graphics;
    TestPipelines pipelines;
    StagedPass pass(&graphics, &pipelines);

    auto source = MakeStorage(7, 3, PIXEL_FORMAT::RGBA32);
    auto destination = MakeStorage(7, 3, PIXEL_FORMAT::RGBA32);
    graphics.Tag(source, "source");
    graphics.Tag(destination, "destination");

    ComputeStage fill;
    fill.pipelineStateName = "FILL";
    fill.extent = {{7, 3, 1}};
    fill.threadGroupSize = {{4, 4, 1}};
    fill.bindings.push_back({&source, nullptr, 0, ComputeAccess::WriteOnly});

    ComputeStage fold;
    fold.pipelineStateName = "FOLD";
    fold.extent = {{7, 3, 1}};
    fold.threadGroupSize = {{4, 4, 1}};
    fold.bindings.push_back({&source, nullptr, 0, ComputeAccess::ReadWrite});
    fold.bindings.push_back({&destination, nullptr, 1, ComputeAccess::WriteOnly});

    Frame frame;
    pass.RunStages(frame, {fill, fold});

    const std::vector<std::string> expected{
        "pipeline:FILL", "bind:source:0:w", "dispatch:2x1x1", "barrier",
        "pipeline:FOLD", "bind:source:0:rw", "bind:destination:1:w",
        "dispatch:2x1x1", "barrier"};
    Expect(graphics.events == expected,
           "stages run their pipeline, bindings, dispatch and barrier in order");
    Expect(graphics.dispatches == 2 && graphics.binds == 3 && graphics.barriers == 2,
           "each stage dispatches once behind its own bindings");
    Expect(pipelines.requests == std::vector<std::string>{"FILL", "FOLD"},
           "each stage resolves its own pipeline by name");
}

void TestUnsupportedBackend() {
    RecordingGraphics graphics;
    graphics.staged = false;
    TestPipelines pipelines;
    StagedPass pass(&graphics, &pipelines);

    auto target = MakeStorage(4, 4, PIXEL_FORMAT::RGBA32);
    ComputeStage stage;
    stage.pipelineStateName = "FILL";
    stage.extent = {{4, 4, 1}};
    stage.bindings.push_back({&target, nullptr, 0, ComputeAccess::WriteOnly});

    Frame frame;
    bool threw = false;
    try {
        pass.RunStages(frame, {stage});
    } catch (const std::logic_error&) {
        threw = true;
    }
    Expect(threw && graphics.events.empty() && pipelines.requests.empty(),
           "a backend without stage support is reported instead of half-run");

    threw = false;
    try {
        pass.RunStages(frame, {});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    Expect(threw, "an unusable stage list is rejected before the backend is asked");
}

void TestBrdfPassIsUnchanged() {
    RecordingGraphics graphics;
    graphics.staged = false;
    TestPipelines pipelines;
    BRDFIntegrator integrator(&graphics, &pipelines);

    Frame frame;
    integrator.Dispatch(frame);

    const std::vector<std::string> expected{
        "pipeline:PBR BRDF CS",
        "generate:512x512:" + std::to_string(static_cast<int>(PIXEL_FORMAT::RG32)),
        "legacybind:0:",
        "dispatch:512x512x1"};
    Expect(graphics.events == expected,
           "the BRDF integrator still uses the single-slot write-only path");
    Expect(graphics.barriers == 0, "the BRDF pass asks for no stage barrier");
    Expect(frame.brdfLUT.width == 512 && frame.brdfLUT.height == 512 &&
               frame.brdfLUT.pixel_format == PIXEL_FORMAT::RG32,
           "the BRDF LUT keeps its 512x512 RG32 contract");
}

void TestBaseManagerReportsNoStages() {
    GraphicsManager graphics;
    Expect(!graphics.SupportsComputeStages(),
           "the reference manager reports no stage support instead of guessing");
}

int main() {
    TestGroupCount();
    TestValidation();
    TestBufferSequence();
    TestStageSequence();
    TestUnsupportedBackend();
    TestBrdfPassIsUnchanged();
    TestBaseManagerReportsNoStages();
    if (failures) {
        std::cerr << failures << " compute-stage checks failed\n";
        return 1;
    }
    std::cout << "compute stage contract verified\n";
    return 0;
}
