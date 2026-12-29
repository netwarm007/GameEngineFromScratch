#include "D3d12GraphicsManager.hpp"
#include "MaterialSolidTextures.hpp"
#include "SceneSkinning.hpp"

#include <objbase.h>

#include <cstring>
#include <stdexcept>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <memory_resource>
#include <optional>
#include <utility>
#include <vector>

#include "AssetLoader.hpp"
#include "SceneResourceLoader.hpp"
#include "D3d12Utility.hpp"
#include "IApplication.hpp"
#include "IPhysicsManager.hpp"
#include "EngineAllocation.hpp"
#include "GpuSubAllocator.hpp"
#include "MemorySystem.hpp"

#include "D3d12RHI.hpp"
#include "D3d12ShadowUtils.hpp"

#include "imgui_impl_dx12.h"
#include "imgui_impl_win32.h"

#include "cbuffer.h"

#ifdef DEBUG
#define my_assert(x) assert(x)
#else
#define my_assert(x) if(!(x)) {std::cerr << "Assert failed " << __FILE__ << ":" << __LINE__ << " " << #x << "\n"; exit(-1); }
#endif

using namespace My;
using namespace std;

namespace {
constexpr uint32_t kDescriptorsPerDraw = 20;
constexpr uint32_t kMaxDrawDescriptors =
    GfxConfiguration::kMaxDrawBatchCount *
    (2 * GfxConfiguration::kMaxShadowMapCount +
     GfxConfiguration::kMaxCubeShadowMapCount + 2) * kDescriptorsPerDraw;

bool TraceSceneGeometry() {
    return std::getenv("GEFS_TRACE_SCENE_GEOMETRY") != nullptr;
}
}

D3d12GraphicsManager::D3d12GraphicsManager(
    D3d12RHI& rhi, std::function<MemorySystem*()> memoryProvider)
    : m_rhi(rhi), m_MemoryProvider(std::move(memoryProvider)) {}

D3d12GraphicsManager::D3d12GraphicsManager(
    D3d12RHI& rhi, ISceneManager& scenes, IPipelineStateManager& pipelines,
    std::function<MemorySystem*()> memoryProvider)
    : GraphicsManager(scenes, pipelines),
      m_rhi(rhi),
      m_MemoryProvider(std::move(memoryProvider)) {}

D3d12GraphicsManager::~D3d12GraphicsManager() {
    for (auto& buf : m_VertexBuffers) {
        SafeRelease(&buf.buffer);
    }

    for (auto& buf : m_IndexBuffers) {
        SafeRelease(&buf.buffer);
    }

    for (auto& buf : m_PerFrameConstantBuffers) {
        SafeRelease(&buf.buffer);
    }

    for (auto& buf : m_PerBatchConstantBuffers) {
        SafeRelease(&buf.buffer);
    }
}

int D3d12GraphicsManager::Initialize() {
    if (IsInitialized() || !ImGui::GetCurrentContext() ||
        ImGui::GetIO().BackendRendererUserData) {
        cerr << "D3D12 graphics initialization requires an unbound ImGui context\n";
        return -1;
    }
    int result = GraphicsManager::Initialize();
    if (result != 0) return result;

    auto& rhi = m_rhi;
    auto pDev = rhi.GetDevice();

    D3D12_DESCRIPTOR_HEAP_DESC cbvSrvUavHeapDesc{};
    cbvSrvUavHeapDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    cbvSrvUavHeapDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    cbvSrvUavHeapDesc.NumDescriptors = 4096;

    if (FAILED(pDev->CreateDescriptorHeap(
            &cbvSrvUavHeapDesc, IID_PPV_ARGS(&m_pCbvSrvUavHeapImGui)))) {
        cerr << "D3D12 ImGui descriptor heap creation failed\n";
        Finalize();
        return -1;
    }
    m_pCbvSrvUavHeapImGui->SetName(L"ImGui CbvSrvUav Heap");

    // ImGui allocates its own texture descriptors (e.g. the font atlas) from
    // the same slot pool used by CreateImGuiSrv
    ImGui_ImplDX12_InitInfo imguiInitInfo;
    imguiInitInfo.Device = pDev;
    imguiInitInfo.CommandQueue = rhi.GetGraphicsCommandQueue();
    imguiInitInfo.NumFramesInFlight = GfxConfiguration::kMaxInFlightFrameCount;
    imguiInitInfo.RTVFormat = ::DXGI_FORMAT_R8G8B8A8_UNORM;
    imguiInitInfo.DSVFormat = ::DXGI_FORMAT_UNKNOWN;
    imguiInitInfo.UserData = this;
    imguiInitInfo.SrvDescriptorHeap = m_pCbvSrvUavHeapImGui;
    imguiInitInfo.SrvDescriptorAllocFn =
        [](ImGui_ImplDX12_InitInfo* info, D3D12_CPU_DESCRIPTOR_HANDLE* out_cpu,
           D3D12_GPU_DESCRIPTOR_HANDLE* out_gpu) {
            auto* self = static_cast<D3d12GraphicsManager*>(info->UserData);
            auto& rhi = self->m_rhi;
            uint32_t slot;
            if (!self->m_freeImGuiSlots.empty()) {
                slot = self->m_freeImGuiSlots.back();
                self->m_freeImGuiSlots.pop_back();
            } else {
                my_assert(self->m_nextImGuiSlot < 4096);
                slot = self->m_nextImGuiSlot++;
            }
            *out_cpu = rhi.GetCpuDescriptorHandle(self->m_pCbvSrvUavHeapImGui, slot);
            *out_gpu = rhi.GetGpuDescriptorHandle(self->m_pCbvSrvUavHeapImGui, slot);
        };
    imguiInitInfo.SrvDescriptorFreeFn =
        [](ImGui_ImplDX12_InitInfo* info, D3D12_CPU_DESCRIPTOR_HANDLE cpu,
           D3D12_GPU_DESCRIPTOR_HANDLE) {
            auto* self = static_cast<D3d12GraphicsManager*>(info->UserData);
            auto& rhi = self->m_rhi;
            const auto base = rhi.GetCpuDescriptorHandle(self->m_pCbvSrvUavHeapImGui, 0);
            const auto stride = info->Device->GetDescriptorHandleIncrementSize(
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            self->m_freeImGuiSlots.push_back(
                static_cast<uint32_t>((cpu.ptr - base.ptr) / stride));
        };
    m_ImGuiInitialized = ImGui_ImplDX12_Init(&imguiInitInfo);
    if (!m_ImGuiInitialized) {
        cerr << "D3D12 ImGui renderer initialization failed\n";
        Finalize();
        return -1;
    }

    // 创建常量缓冲区
    for (uint32_t i = 0; i < GfxConfiguration::kMaxInFlightFrameCount; i++) {
        m_PerFrameConstantBuffers[i].size = sizeof(PerFrameConstants);
        m_PerFrameConstantBuffers[i].buffer = rhi.CreateUniformBuffers(m_PerFrameConstantBuffers[i].size, L"Per Frame Constant Buffer");
        m_PerBatchConstantBuffers[i].size = sizeof(PerBatchConstants) * GfxConfiguration::kMaxDrawBatchCount;
        m_PerBatchConstantBuffers[i].buffer = rhi.CreateUniformBuffers(m_PerBatchConstantBuffers[i].size, L"Per Batch Constant Buffer");
        m_LightBuffers[i].size = sizeof(LightInfo);
        m_LightBuffers[i].buffer = rhi.CreateUniformBuffers(sizeof(LightInfo), L"Light Buffer");
        m_AreaLightBezierBuffers[i].size =
            MAX_AREA_LIGHT_BEZIER_SEGMENTS * sizeof(AreaLightBezierSegment);
        m_AreaLightBezierBuffers[i].buffer = rhi.CreateUniformBuffers(
            m_AreaLightBezierBuffers[i].size, L"Area Light Bezier Buffer");
        m_ShadowBuffers[i].size = kSizeShadowMapConstantBuffer * MAX_LIGHTS;
        m_ShadowBuffers[i].buffer = rhi.CreateUniformBuffers(m_ShadowBuffers[i].size, L"Shadow Constants");
        m_pDrawHeaps[i] = rhi.CreateDescriptorHeap(kMaxDrawDescriptors, L"Draw Descriptor Heap");
    }

    D3D12_DESCRIPTOR_HEAP_DESC shadowDsvDesc{};
    shadowDsvDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
    shadowDsvDesc.NumDescriptors = 1;
    my_assert(SUCCEEDED(pDev->CreateDescriptorHeap(&shadowDsvDesc, IID_PPV_ARGS(&m_pShadowDsvHeap))));

    // 创建资源描述子池
    m_pCbvSrvUavHeap = rhi.CreateDescriptorHeap(2, L"CbvSrvUav Heap");
    m_pComputeHeap = rhi.CreateDescriptorHeap(1, L"Compute UAV Heap");

    // 创建采样器
    m_pSamplerHeap = rhi.CreateTextureSampler(8);

    if (!std::getenv("GEFS_DISABLE_LTC_AREA_LIGHTS")) {
        AssetLoader loader;
        SceneResourceLoader resources(loader);
        const char* paths[] = {"Textures/LTC/ltc_1.dds", "Textures/LTC/ltc_2.dds"};
        for (size_t i = 0; i < m_ltcTables.size(); ++i) {
            const auto image = resources.LoadTextureImage(paths[i]);
            if (!image || image->Width != 64 || image->Height != 64 ||
                !image->is_float || image->pixel_format != PIXEL_FORMAT::RGBA16) {
                cerr << "D3D12 LTC table unavailable: " << paths[i]
                     << "; using point-light fallback for area lights\n";
                break;
            }
            m_ltcTables[i] = UploadTexture(*image);
        }
    }

    return result;
}

void D3d12GraphicsManager::Finalize() {
    if (!IsInitialized()) return;
    m_rhi.WaitForIdle();
    for (auto& table : m_ltcTables) {
        if (table.buff) reinterpret_cast<ID3D12Resource*>(table.buff)->Release();
        table = {};
    }
    m_DrawPasses.clear();
    GraphicsManager::Finalize();
    if (m_ImGuiInitialized) {
        ImGui_ImplDX12_Shutdown();
        m_ImGuiInitialized = false;
    }

    SafeRelease(&m_pCbvSrvUavHeapImGui);
    m_imguiSlots.clear();
    m_freeImGuiSlots.clear();
    m_nextImGuiSlot = 2;
    SafeRelease(&m_pCbvSrvUavHeap);
    SafeRelease(&m_pComputeHeap);
    SafeRelease(&m_pMipmapPipeline);
    SafeRelease(&m_pMipmapRoot);
    SafeRelease(&m_pSamplerHeap);
    SafeRelease(&m_pShadowDsvHeap);
    for (auto& heap : m_pDrawHeaps) SafeRelease(&heap);
    for (auto& buffer : m_LightBuffers) SafeRelease(&buffer.buffer);
    for (auto& buffer : m_AreaLightBezierBuffers) SafeRelease(&buffer.buffer);
    for (auto& buffer : m_ShadowBuffers) SafeRelease(&buffer.buffer);
    for (auto& buffer : m_PerFrameConstantBuffers) SafeRelease(&buffer.buffer);
    for (auto& buffer : m_PerBatchConstantBuffers) SafeRelease(&buffer.buffer);
}

void D3d12GraphicsManager::Tick() {
    m_nFrameIndex = m_rhi.GetCurrentFrameIndex();
    GraphicsManager::Tick();
}

void D3d12GraphicsManager::ResizeCanvas(int32_t width, int32_t height) {
    if (width > 0 && height > 0 && (m_canvasWidth != width || m_canvasHeight != height)) {
        m_pendingWidth = width;
        m_pendingHeight = height;
    }
}

void D3d12GraphicsManager::CreateVertexBuffer(
    const SceneObjectVertexArray& v_property_array, D3d12RHI::GeometryUploads* uploads,
    ID3D12Resource* packed, size_t offset) {
    const void* pData = v_property_array.GetData();
    auto element_size = v_property_array.GetVertexCount();
    auto stride = v_property_array.GetDataSize() / element_size;

    auto& rhi = m_rhi;
    m_VertexBuffers.emplace_back(rhi.CreateVertexBuffer(pData, element_size, (int32_t)stride, uploads, packed, offset));
}

void D3d12GraphicsManager::CreateIndexBuffer(
    const SceneObjectIndexArray& index_array, D3d12RHI::GeometryUploads* uploads,
    ID3D12Resource* packed, size_t offset) {
    const void* pData = index_array.GetData();
    auto element_size = index_array.GetIndexCount();
    int32_t index_size =
        static_cast<int32_t>(index_array.GetDataSize() / element_size);

    auto& rhi = m_rhi;
    m_IndexBuffers.emplace_back(rhi.CreateIndexBuffer(pData, element_size, index_size, uploads, packed, offset));
}

// this is the function that loads and prepares the pso
HRESULT D3d12GraphicsManager::CreatePSO(D3d12PipelineState& pipelineState, bool transparent, bool extendedUV) {
    HRESULT hr = S_OK;

    auto& rhi = m_rhi;

    if (pipelineState.pipelineType == PIPELINE_TYPE::GRAPHIC) {
        D3D12_SHADER_BYTECODE vertexShaderByteCode;
        vertexShaderByteCode.pShaderBytecode =
            pipelineState.vertexShaderByteCode.pShaderBytecode;
        vertexShaderByteCode.BytecodeLength =
            pipelineState.vertexShaderByteCode.BytecodeLength;

        D3D12_SHADER_BYTECODE pixelShaderByteCode;
        pixelShaderByteCode.pShaderBytecode =
            pipelineState.pixelShaderByteCode.pShaderBytecode;
        pixelShaderByteCode.BytecodeLength =
            pipelineState.pixelShaderByteCode.BytecodeLength;

        // create rasterizer descriptor
        D3D12_RASTERIZER_DESC rsd{D3D12_FILL_MODE_SOLID,
                                  D3D12_CULL_MODE_BACK,
                                  TRUE,
                                  D3D12_DEFAULT_DEPTH_BIAS,
                                  D3D12_DEFAULT_DEPTH_BIAS_CLAMP,
                                  TRUE,
                                  FALSE,
                                  FALSE,
                                  0,
                                  D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF};

        switch (pipelineState.cullFaceMode) {
            case CULL_FACE_MODE::FRONT:
                rsd.CullMode = D3D12_CULL_MODE_FRONT;
                break;
            case CULL_FACE_MODE::BACK:
                rsd.CullMode = D3D12_CULL_MODE_BACK;
                break;
            case CULL_FACE_MODE::NONE:
                rsd.CullMode = D3D12_CULL_MODE_NONE;
                break;
            default:
                my_assert(0);
        }
        if (pipelineState.geometryShaderName == "shadowmap_omni.geom") {
            // The point-shadow projection flips Y, reversing triangle winding.
            rsd.FrontCounterClockwise = FALSE;
        }

        const D3D12_RENDER_TARGET_BLEND_DESC defaultRenderTargetBlend{
            FALSE,
            FALSE,
            D3D12_BLEND_ONE,
            D3D12_BLEND_ZERO,
            D3D12_BLEND_OP_ADD,
            D3D12_BLEND_ONE,
            D3D12_BLEND_ZERO,
            D3D12_BLEND_OP_ADD,
            D3D12_LOGIC_OP_NOOP,
            D3D12_COLOR_WRITE_ENABLE_ALL};

        const D3D12_BLEND_DESC bld{FALSE,
                                   FALSE,
                                   {
                                       defaultRenderTargetBlend,
                                       defaultRenderTargetBlend,
                                       defaultRenderTargetBlend,
                                       defaultRenderTargetBlend,
                                       defaultRenderTargetBlend,
                                       defaultRenderTargetBlend,
                                       defaultRenderTargetBlend,
                                   }};

        static const D3D12_DEPTH_STENCILOP_DESC defaultStencilOp{
            D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP,
            D3D12_COMPARISON_FUNC_ALWAYS};

        D3D12_DEPTH_STENCIL_DESC dsd{TRUE,
                                     D3D12_DEPTH_WRITE_MASK_ALL,
                                     D3D12_COMPARISON_FUNC_LESS,
                                     FALSE,
                                     D3D12_DEFAULT_STENCIL_READ_MASK,
                                     D3D12_DEFAULT_STENCIL_WRITE_MASK,
                                     defaultStencilOp,
                                     defaultStencilOp};

        if (pipelineState.bDepthWrite) {
            dsd.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        } else {
            dsd.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        }

        if (pipelineState.depthTestMode == DEPTH_TEST_MODE::NONE) {
            dsd.DepthEnable = FALSE;
        } else {
            dsd.DepthEnable = TRUE;
            switch (pipelineState.depthTestMode) {
                case DEPTH_TEST_MODE::ALWAYS:
                    dsd.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
                    break;
                case DEPTH_TEST_MODE::EQUAL:
                    dsd.DepthFunc = D3D12_COMPARISON_FUNC_EQUAL;
                    break;
                case DEPTH_TEST_MODE::LARGE:
                    dsd.DepthFunc = D3D12_COMPARISON_FUNC_GREATER;
                    break;
                case DEPTH_TEST_MODE::LARGE_EQUAL:
                    dsd.DepthFunc = D3D12_COMPARISON_FUNC_GREATER_EQUAL;
                    break;
                case DEPTH_TEST_MODE::LESS:
                    dsd.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
                    break;
                case DEPTH_TEST_MODE::LESS_EQUAL:
                    dsd.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
                    break;
                case DEPTH_TEST_MODE::NEVER:
                    dsd.DepthFunc = D3D12_COMPARISON_FUNC_NEVER;
                    break;
                default:
                    my_assert(0);
            }
        }

        // create the root signature
        if (!transparent && !extendedUV) pipelineState.rootSignature = rhi.CreateRootSignature(pixelShaderByteCode);

        // create the input layout object
        static const D3D12_INPUT_ELEMENT_DESC ied_full[]{
            {"POSITION", 0, ::DXGI_FORMAT_R32G32B32_FLOAT, 0, 0,
             D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"NORMAL", 0, ::DXGI_FORMAT_R32G32B32_FLOAT, 1, 0,
             D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 0, ::DXGI_FORMAT_R32G32_FLOAT, 2, 0,
             D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TANGENT", 0, ::DXGI_FORMAT_R32G32B32_FLOAT, 3, 0,
             D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 4, ::DXGI_FORMAT_R32G32B32A32_FLOAT, 4, 0,
             D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA, 1},
            {"TEXCOORD", 5, ::DXGI_FORMAT_R32G32B32A32_FLOAT, 4, 16,
             D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA, 1},
            {"TEXCOORD", 6, ::DXGI_FORMAT_R32G32B32A32_FLOAT, 4, 32,
             D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA, 1},
            {"TEXCOORD", 7, ::DXGI_FORMAT_R32G32B32A32_FLOAT, 4, 48,
             D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA, 1}};

        static const D3D12_INPUT_ELEMENT_DESC ied_simple[]{
            {"POSITION", 0, ::DXGI_FORMAT_R32G32B32_FLOAT, 0, 0,
             D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 0, ::DXGI_FORMAT_R32G32_FLOAT, 2, 0,
             D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0}};
        std::array<D3D12_INPUT_ELEMENT_DESC, 4> lightmapInput{};
        if (extendedUV) {
            std::ranges::copy(ied_full, lightmapInput.begin());
            lightmapInput[2].Format = ::DXGI_FORMAT_R32G32B32A32_FLOAT;
        }

        static const D3D12_INPUT_ELEMENT_DESC ied_cube[]{
            {"POSITION", 0, ::DXGI_FORMAT_R32G32B32_FLOAT, 0, 0,
             D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 0, ::DXGI_FORMAT_R32G32_FLOAT, 3, 0,
             D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0}};

        static const D3D12_INPUT_ELEMENT_DESC ied_pos_only[]{
            {"POSITION", 0, ::DXGI_FORMAT_R32G32B32_FLOAT, 0, 0,
             D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 4, ::DXGI_FORMAT_R32G32B32A32_FLOAT, 4, 0,
             D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA, 1},
            {"TEXCOORD", 5, ::DXGI_FORMAT_R32G32B32A32_FLOAT, 4, 16,
             D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA, 1},
            {"TEXCOORD", 6, ::DXGI_FORMAT_R32G32B32A32_FLOAT, 4, 32,
             D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA, 1},
            {"TEXCOORD", 7, ::DXGI_FORMAT_R32G32B32A32_FLOAT, 4, 48,
             D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA, 1}};

        // describe and create the graphics pipeline state object (PSO)
        D3D12_GRAPHICS_PIPELINE_STATE_DESC psod{};
        psod.pRootSignature = pipelineState.rootSignature;
        psod.VS = vertexShaderByteCode;
        psod.PS = pixelShaderByteCode;
        psod.GS = pipelineState.geometryShaderByteCode;
        // Alpha-to-coverage (roadmap step 2): cutout leaves write their
        // alpha into the MSAA coverage mask; opaque alpha = 1 keeps full
        // coverage, so only the PBR pipeline opts in.
        D3D12_BLEND_DESC blendDesc = bld;
        blendDesc.AlphaToCoverageEnable =
            (pipelineState.pipelineStateName == "PBR" &&
             pipelineState.sampleCount > 1)
                ? TRUE
                : FALSE;
        psod.BlendState = blendDesc;
        psod.SampleMask = UINT_MAX;
        psod.RasterizerState = rsd;
        psod.DepthStencilState = dsd;
        switch (pipelineState.a2vType) {
            case A2V_TYPES::A2V_TYPES_FULL:
                psod.InputLayout = {extendedUV ? lightmapInput.data() : ied_full, _countof(ied_full)};
                break;
            case A2V_TYPES::A2V_TYPES_SIMPLE:
                psod.InputLayout = {ied_simple, _countof(ied_simple)};
                break;
            case A2V_TYPES::A2V_TYPES_CUBE:
                psod.InputLayout = {ied_cube, _countof(ied_cube)};
                break;
            case A2V_TYPES::A2V_TYPES_POS_ONLY:
                psod.InputLayout = {ied_pos_only, _countof(ied_pos_only)};
                break;
            default:
                my_assert(0);
        }

        psod.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        if (pipelineState.flag == PIPELINE_FLAG::SHADOW) {
            psod.NumRenderTargets = 0;
            psod.RTVFormats[0] = ::DXGI_FORMAT_UNKNOWN;
            psod.SampleDesc.Count = 1;
            psod.SampleDesc.Quality = 0;
        } else {
            psod.NumRenderTargets = 1;
            psod.RTVFormats[0] = ::DXGI_FORMAT_R8G8B8A8_UNORM;
            psod.SampleDesc.Count = m_pApp->GetConfiguration().msaaSamples;
            psod.SampleDesc.Quality = psod.SampleDesc.Count > 1
                ? DXGI_STANDARD_MULTISAMPLE_QUALITY_PATTERN : 0;
        }
        psod.DSVFormat = ::DXGI_FORMAT_D32_FLOAT;

        if (transparent) {
            auto& target = psod.BlendState.RenderTarget[0];
            target.BlendEnable = TRUE;
            target.SrcBlend = D3D12_BLEND_SRC_ALPHA;
            target.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
            psod.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
            pipelineState.transparentPipelineState.Attach(rhi.CreateGraphicsPipeline(psod));
        } else if (extendedUV) {
            pipelineState.lightmapPipelineState.Attach(rhi.CreateGraphicsPipeline(psod));
        } else {
            pipelineState.pipelineState = rhi.CreateGraphicsPipeline(psod);
        }
    } else {
        my_assert(pipelineState.pipelineType == PIPELINE_TYPE::COMPUTE);

        D3D12_SHADER_BYTECODE computeShaderByteCode;
        computeShaderByteCode.pShaderBytecode =
            pipelineState.computeShaderByteCode.pShaderBytecode;
        computeShaderByteCode.BytecodeLength =
            pipelineState.computeShaderByteCode.BytecodeLength;

        // create the root signature
        pipelineState.rootSignature =
            rhi.CreateRootSignature(computeShaderByteCode);

        D3D12_CACHED_PIPELINE_STATE cachedPSO;
        cachedPSO.pCachedBlob = nullptr;
        cachedPSO.CachedBlobSizeInBytes = 0;
        D3D12_COMPUTE_PIPELINE_STATE_DESC psod;
        psod.pRootSignature = pipelineState.rootSignature;
        psod.CS = computeShaderByteCode;
        psod.NodeMask = 0;
        psod.CachedPSO.pCachedBlob = nullptr;
        psod.CachedPSO.CachedBlobSizeInBytes = 0;
        psod.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;

        pipelineState.pipelineState = rhi.CreateComputePipeline(psod);
    }

    pipelineState.pipelineState->SetName(
        s2ws(pipelineState.pipelineStateName).c_str());

    return hr;
}

void D3d12GraphicsManager::initializeGeometries(const Scene& scene) {
    m_renderStream = scene.RenderStream;
    m_streamSky = scene.SkyBox;
    BuildGeometry(scene, false);
}

bool D3d12GraphicsManager::UpdateSceneResources(const Scene& scene) {
    if (!m_renderStream || scene.RenderStream != m_renderStream ||
        scene.SkyBox != m_streamSky.lock()) return false;
    BuildGeometry(scene, true);
    return true;
}

void D3d12GraphicsManager::BuildGeometry(const Scene& scene, bool incremental) {
    const bool trace = TraceSceneGeometry();
    static const bool traceTiming = std::getenv("GEFS_TRACE_CITY_TIMING") != nullptr;
    static const bool allowPacking = std::getenv("GEFS_DISABLE_CITY_PACKED") == nullptr;
    const bool pack = allowPacking && m_renderStream && !scene.RenderGeometryChunks.empty();
    const bool profile = traceTiming && m_renderStream && !scene.RenderGeometryChunks.empty();
    const auto start = trace || profile ? chrono::steady_clock::now() : chrono::steady_clock::time_point{};
    const auto elapsed = [](auto from) {
        return chrono::duration<double, milli>(chrono::steady_clock::now() - from).count();
    };
    decltype(m_VertexBuffers) oldVertices;
    decltype(m_IndexBuffers) oldIndices;
    StreamMeshes nextMeshes;
    decltype(m_packedChunks) nextPacked;
    std::unordered_set<std::string> usedTextures;
    for (const auto& texture : scene.RenderPreloadTextures) {
        if (!texture) continue;
        CreateTexture(*texture);
        usedTextures.insert(texture->GetName());
    }
    size_t uploadedVertices = 0, uploadedIndices = 0, reusedMeshes = 0;
    size_t committedAllocations = 0;
    uint64_t uploadedBytes = 0;
    std::map<std::string, uint64_t> uploadedChunks;
    D3d12RHI::GeometryUploads::Timing uploadTiming;
    D3d12RHI::GeometryUploads uploadBatch(profile ? &uploadTiming : nullptr);
    double materialsMs = 0, idleMs = 0, meshReleaseMs = 0, textureReleaseMs = 0;
    auto* uploads = incremental || pack ? &uploadBatch : nullptr;

    struct ChunkPlan {
        size_t bytes = 0, meshCount = 0;
        bool reuse = true;
        std::optional<GpuSubAllocator> layout;
    };
    auto* scratch = std::pmr::get_default_resource();
#ifdef USE_ENGINE_ALLOCATORS
    if (pack) {
        if (auto* memory = m_MemoryProvider ? m_MemoryProvider() : nullptr) scratch = &memory->FrameResource();
    }
#endif
    std::pmr::unordered_map<std::string, ChunkPlan> plans(scratch);
    constexpr size_t sliceAlignment = 4;
    const auto alignSlice = [](size_t bytes) { return (bytes + sliceAlignment - 1) & ~(sliceAlignment - 1); };
    if (pack) {
        for (const auto& [key, weak] : scene.GeometryNodes) {
            const auto node = weak.lock();
            if (!node) continue;
            const auto chunk = scene.RenderGeometryChunks.find(node->GetSceneObjectRef());
            if (chunk == scene.RenderGeometryChunks.end()) continue;
            const auto geometry = scene.GetGeometry(node->GetSceneObjectRef());
            const auto mesh = geometry ? geometry->GetMesh().lock() : nullptr;
            if (!mesh || mesh->GetSkin()) continue;
            auto& plan = plans[chunk->second];
            ++plan.meshCount;
            const auto previous = m_streamMeshes.find(node->GetName());
            plan.reuse &= previous != m_streamMeshes.end() &&
                          previous->second.packedChunk == chunk->second &&
                          previous->second.mesh.lock() == mesh;
            for (size_t i = 0; i < mesh->GetVertexPropertiesCount(); ++i) {
                plan.bytes += alignSlice(mesh->GetVertexPropertyArray(i).GetDataSize());
            }
            for (size_t i = 0; i < mesh->GetIndexGroupCount(); ++i) {
                plan.bytes += alignSlice(mesh->GetIndexArray(i).GetDataSize());
            }
        }
        for (auto& [id, plan] : plans) {
            const auto previous = m_packedChunks.find(id);
            plan.reuse &= incremental && previous != m_packedChunks.end() &&
                          previous->second.meshCount == plan.meshCount;
            auto& chunk = nextPacked[id];
            chunk.meshCount = plan.meshCount;
            if (plan.reuse) {
                chunk.buffer = previous->second.buffer;
            } else {
                plan.layout.emplace(plan.bytes, sliceAlignment);
                chunk.buffer.Attach(m_rhi.AllocateGeometryBuffer(plan.bytes, uploads));
                if (!chunk.buffer) throw std::runtime_error("D3D12 packed geometry buffer allocation failed: " + id);
                ++committedAllocations;
            }
        }
    }

    if (incremental) {
        oldVertices.swap(m_VertexBuffers);
        oldIndices.swap(m_IndexBuffers);
        m_VertexBuffers.reserve(oldVertices.size());
        m_IndexBuffers.reserve(oldIndices.size());
        for (auto& frame : m_Frames) frame.batchContexts.clear();
        if (scene.SkyBox) {
            m_VertexBuffers.push_back(std::exchange(oldVertices[m_dbcSkyBox.property_offset], {}));
            m_IndexBuffers.push_back(std::exchange(oldIndices[m_dbcSkyBox.index_offset], {}));
            m_dbcSkyBox.property_offset = m_dbcSkyBox.index_offset = 0;
        }
    }

    uint32_t batch_index = 0;
    for (const auto& _it : scene.GeometryNodes) {
        const auto& pGeometryNode = _it.second.lock();

        if (pGeometryNode) {
            const auto& pGeometry =
                scene.GetGeometry(pGeometryNode->GetSceneObjectRef());
            my_assert(pGeometry);
            for (size_t meshLod = 0;; ++meshLod) {
            const auto pMesh = pGeometry->GetMeshLOD(meshLod).lock();
            if (!pMesh) break;

            // Set the number of vertex properties.
            const auto vertexPropertiesCount =
                pMesh->GetVertexPropertiesCount();

            const auto propertyOffset = m_VertexBuffers.size();
            const auto indexOffset = m_IndexBuffers.size();
            const auto& nodeName = pGeometryNode->GetName();
            const auto previous = m_streamMeshes.find(nodeName);
            const auto group = pack && !pMesh->GetSkin() ?
                scene.RenderGeometryChunks.find(pGeometryNode->GetSceneObjectRef()) : scene.RenderGeometryChunks.end();
            auto* plan = group == scene.RenderGeometryChunks.end() ? nullptr : &plans.at(group->second);
            auto* packed = plan ? nextPacked.at(group->second).buffer.Get() : nullptr;
            const bool reuse = plan ? plan->reuse : incremental && !pMesh->GetSkin() &&
                previous != m_streamMeshes.end() && previous->second.packedChunk.empty() &&
                previous->second.mesh.lock() == pMesh;
            if (meshLod == 0 && m_renderStream && !pMesh->GetSkin()) {
                nextMeshes.emplace(nodeName, StreamMesh{pMesh, propertyOffset, indexOffset,
                                                        plan ? group->second : std::string{}});
            }
            const auto slice = [&](size_t bytes) {
                if (!plan) return size_t{0};
                GpuAllocation range;
                if (!plan->layout->Allocate(bytes, sliceAlignment, range)) {
                    throw std::runtime_error("D3D12 packed geometry buffer range allocation failed: " + group->second);
                }
                return static_cast<size_t>(range.offset);
            };
            if (reuse) ++reusedMeshes;
            uint64_t meshBytes = 0;
            std::shared_ptr<DynamicSkinBuffers> skinBuffers;
            if (pMesh->GetSkin()) {
                skinBuffers = std::make_shared<DynamicSkinBuffers>();
                skinBuffers->buffers.resize(vertexPropertiesCount);
                skinBuffers->sizes.resize(vertexPropertiesCount);
                for (uint32_t i = 0; i < vertexPropertiesCount; ++i) {
                    const auto& array = pMesh->GetVertexPropertyArray(i);
                    const auto& name = array.GetAttributeName();
                    if (name != "position" && name != "normal" && name != "tangent") continue;
                    const auto size = array.GetDataSize();
                    D3D12_HEAP_PROPERTIES heap{};
                    heap.Type = D3D12_HEAP_TYPE_UPLOAD;
                    heap.CreationNodeMask = heap.VisibleNodeMask = 1;
                    D3D12_RESOURCE_DESC desc{};
                    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
                    desc.Width = size * GfxConfiguration::kMaxInFlightFrameCount;
                    desc.Height = 1;
                    desc.DepthOrArraySize = 1;
                    desc.MipLevels = 1;
                    desc.SampleDesc.Count = 1;
                    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
                    if (FAILED(m_rhi.GetDevice()->CreateCommittedResource(
                            &heap, D3D12_HEAP_FLAG_NONE, &desc,
                            D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                            IID_PPV_ARGS(skinBuffers->buffers[i].GetAddressOf())))) {
                        throw std::runtime_error("D3D12 skin vertex buffer allocation failed");
                    }
                    skinBuffers->sizes[i] = size;
                }
            }
            for (uint32_t i = 0; i < vertexPropertiesCount; i++) {
                if (reuse) {
                    m_VertexBuffers.push_back(std::exchange(oldVertices[previous->second.vertexStart + i], {}));
                } else {
                    const auto& array = pMesh->GetVertexPropertyArray(i);
                    CreateVertexBuffer(array, uploads, packed, slice(array.GetDataSize()));
                    if (!packed) ++committedAllocations;
                    ++uploadedVertices;
                    if (trace) meshBytes += m_VertexBuffers.back().descriptor.SizeInBytes;
                }
            }

            for (size_t group = 0; group < pMesh->GetIndexGroupCount(); ++group) {
                if (batch_index >= GfxConfiguration::kMaxDrawBatchCount) {
                    throw std::runtime_error(
                        "D3D12 draw batch capacity exceeded");
                }
                auto dbc = MakeEngineShared<D3dDrawBatchContext>();
                dbc->skinBuffers = skinBuffers;
                dbc->property_offset = propertyOffset;
                const SceneObjectIndexArray& index_array = pMesh->GetIndexArray(group);
                dbc->index_offset = indexOffset + group;
                if (reuse) {
                    m_IndexBuffers.push_back(std::exchange(oldIndices[previous->second.indexStart + group], {}));
                } else {
                    CreateIndexBuffer(index_array, uploads, packed, slice(index_array.GetDataSize()));
                    if (!packed) ++committedAllocations;
                    ++uploadedIndices;
                    if (trace) meshBytes += m_IndexBuffers.back().descriptor.SizeInBytes;
                }

                const auto material_index = index_array.GetMaterialIndex();
                const auto material_key =
                    pGeometryNode->GetMaterialRef(material_index);
                const auto& material = scene.GetMaterial(material_key);

                dbc->batchIndex = batch_index++;
                dbc->meshLOD = static_cast<uint32_t>(meshLod);
                dbc->index_count = (UINT)index_array.GetIndexCount();
                dbc->property_count = vertexPropertiesCount;
                dbc->extendedUV = vertexPropertiesCount >= 4 &&
                    pMesh->GetVertexPropertyArray(2).GetDataType() == VertexDataType::kVertexDataTypeFloat4;

                if (material) {
                    dbc->emissionScale = material->EmissionScale();
                    dbc->alphaBlended = material->AlphaBlended();
                    if (dbc->alphaBlended && vertexPropertiesCount) {
                        const auto& position = pMesh->GetVertexPropertyArray(0);
                        if (position.GetDataType() == VertexDataType::kVertexDataTypeFloat3 &&
                            position.GetVertexCount() && position.GetData()) {
                            const auto* xyz = static_cast<const float*>(position.GetData());
                            Vector3f low{xyz[0], xyz[1], xyz[2]}, high = low;
                            for (size_t i = 3; i < position.GetVertexCount() * 3; ++i) {
                                low[i % 3] = (std::min)(low[i % 3], xyz[i]);
                                high[i % 3] = (std::max)(high[i % 3], xyz[i]);
                            }
                            dbc->center = (low + high) * .5f;
                        }
                    }
                    auto loadTexture = [&](const auto& texture, Texture2D& target) {
                        if (!texture) return;
                        if (incremental) usedTextures.insert(texture->GetName());
                        if (profile && !m_materialTextures.contains(texture->GetName())) {
                            const auto materialStart = chrono::steady_clock::now();
                            CreateTexture(*texture);
                            materialsMs += elapsed(materialStart);
                        } else {
                            CreateTexture(*texture);
                        }
                        auto it = m_materialTextures.find(texture->GetName());
                        if (it != m_materialTextures.end()) target = it->second;
                    };
                    const auto pixels = GetMaterialSolidPixels(*material);
                    auto resolveTexture = [&](const auto& texture,
                                              const std::array<uint8_t, 4>& solid,
                                              const char* slot, Texture2D& target) {
                        if (texture) {
                            loadTexture(texture, target);
                            return;
                        }
                        const auto cacheKey = material_key + "#solid#" + slot;
                        if (incremental) usedTextures.insert(cacheKey);
                        const auto cached = m_materialTextures.find(cacheKey);
                        if (cached != m_materialTextures.end()) {
                            target = cached->second;
                            return;
                        }
                        auto image = MakeSolidImage(solid);
                        auto uploaded = UploadTexture(image);
                        m_Textures.push_back(uploaded);
                        m_materialTextures.emplace(cacheKey, uploaded);
                        target = uploaded;
                    };
                    resolveTexture(material->GetBaseColor().ValueMap, pixels.diffuse,
                                   "diffuse", dbc->material.diffuseMap);
                    resolveTexture(material->GetNormal().ValueMap, pixels.normal,
                                   "normal", dbc->material.normalMap);
                    resolveTexture(material->GetMetallic().ValueMap, pixels.metallic,
                                   "metallic", dbc->material.metallicMap);
                    resolveTexture(material->GetRoughness().ValueMap, pixels.roughness,
                                   "roughness", dbc->material.roughnessMap);
                    resolveTexture(material->GetAO().ValueMap, pixels.ao,
                                   "ao", dbc->material.aoMap);
                    resolveTexture(material->GetHeight().ValueMap, pixels.height,
                                   "height", dbc->material.heightMap);
                    loadTexture(material->GetInteriorMap().ValueMap,
                                dbc->material.interiorMap);
                    const auto& bake = pGeometryNode->BakedLightMaps();
                    if (dbc->extendedUV && bake[0] && bake[1] && bake[2] && bake[3]) {
                        loadTexture(bake[0], dbc->material.roughnessMap);
                        loadTexture(bake[1], dbc->material.aoMap);
                        loadTexture(bake[2], dbc->material.heightMap);
                        loadTexture(bake[3], dbc->material.bakedSunBounce);
                        dbc->hasBakedLight = dbc->material.roughnessMap.buff &&
                            dbc->material.aoMap.buff && dbc->material.heightMap.buff &&
                            dbc->material.bakedSunBounce.buff;
                        if (dbc->hasBakedLight) {
                            loadTexture(pGeometryNode->DoorWindowMap(), dbc->material.doorWindowDelta);
                        }
                    }
                }

                dbc->node = pGeometryNode;

                for (auto& frame : m_Frames) {
                    frame.batchContexts.push_back(dbc);
                }
            }
            if (trace && meshBytes) {
                uploadedBytes += meshBytes;
                const auto separator = nodeName.find(':');
                const auto chunkEnd = separator == std::string::npos ? separator : nodeName.find(':', separator + 1);
                if (chunkEnd != std::string::npos) uploadedChunks[nodeName.substr(0, chunkEnd)] += meshBytes;
            }
            }
        }
    }

    m_rhi.CommitGeometryUploads(uploadBatch);
    m_streamMeshes.swap(nextMeshes);
    if (incremental) {
        // Dropping references to shared buffers is safe; nextPacked owns them.
        std::erase_if(m_packedChunks, [&](const auto& entry) {
            const auto next = nextPacked.find(entry.first);
            return next != nextPacked.end() && next->second.buffer.Get() == entry.second.buffer.Get();
        });
        const auto retiredChunks = m_packedChunks.size();
        std::unordered_set<TextureHandler> retiredTextures;
        std::erase_if(m_materialTextures, [&](const auto& entry) {
            if (usedTextures.contains(entry.first)) return false;
            retiredTextures.insert(entry.second.buff);
            return true;
        });
        const auto hasBuffer = [](const auto& buffer) { return buffer.descriptor.BufferLocation != 0; };
        const auto retiredVertices = std::count_if(oldVertices.begin(), oldVertices.end(), hasBuffer);
        const auto retiredIndices = std::count_if(oldIndices.begin(), oldIndices.end(), hasBuffer);
        if (retiredVertices || retiredIndices || retiredChunks || !retiredTextures.empty()) {
            // Draws submitted before this snapshot can still reference removed resources.
            const auto retirementStart = profile ? chrono::steady_clock::now() : chrono::steady_clock::time_point{};
            m_rhi.WaitForIdle();
            if (profile) idleMs = elapsed(retirementStart);
            const auto releaseStart = profile ? chrono::steady_clock::now() : chrono::steady_clock::time_point{};
            for (auto& buffer : oldVertices) SafeRelease(&buffer.buffer);
            for (auto& buffer : oldIndices) SafeRelease(&buffer.buffer);
            m_packedChunks.clear();
            if (profile) meshReleaseMs = elapsed(releaseStart);
            const auto textureStart = profile ? chrono::steady_clock::now() : chrono::steady_clock::time_point{};
            std::erase_if(m_Textures, [&](auto& texture) {
                if (!retiredTextures.contains(texture.buff)) return false;
                ReleaseTexture(texture);
                return true;
            });
            if (profile) textureReleaseMs = elapsed(textureStart);
            if (trace) cout << "D3D12_SCENE_GEOMETRY released vertices=" << retiredVertices
                            << " indices=" << retiredIndices << " packed_chunks=" << retiredChunks
                            << " incremental=1" << endl;
        }
    }
    m_packedChunks.swap(nextPacked);
    const double prepareMs = trace || profile ? elapsed(start) : 0;
    if (profile) {
        m_Frames[m_nFrameIndex].cpuTimings.materialTextureUploadMs = materialsMs;
    }
    if (profile) {
        cout << "D3D12_CITY_TIMING prepare_ms=" << prepareMs
             << " alloc_ms=" << uploadTiming.allocationMs << " copy_setup_ms=" << uploadTiming.copySetupMs
             << " copy_wait_ms=" << uploadTiming.copyWaitMs << " material_ms=" << materialsMs
             << " retire_wait_ms=" << idleMs << " mesh_release_ms=" << meshReleaseMs
             << " texture_release_ms=" << textureReleaseMs << '\n';
    }
    if (trace) {
        cout << "D3D12_SCENE_GEOMETRY uploaded vertices=" << uploadedVertices
             << " indices=" << uploadedIndices << " bytes=" << uploadedBytes
             << " prepare_ms=" << prepareMs << " incremental=" << incremental
             << " reused_meshes=" << reusedMeshes << " packed=" << pack
             << " committed_allocs=" << committedAllocations;
        for (const auto& [chunk, bytes] : uploadedChunks) cout << ' ' << chunk << '=' << bytes;
        cout << endl;
    }
}

void D3d12GraphicsManager::initializeSkyBox(const Scene& scene) {
    auto& rhi = m_rhi;

    my_assert(scene.SkyBox);

    m_dbcSkyBox.property_offset = m_VertexBuffers.size();
    m_VertexBuffers.emplace_back(rhi.CreateVertexBuffer(SceneObjectSkyBox::skyboxVertices.data(),
                            SceneObjectSkyBox::skyboxVertices.size() / 3,
                            3 * sizeof(SceneObjectSkyBox::skyboxVertices[0])));
    m_dbcSkyBox.property_count = 1;
    m_dbcSkyBox.index_offset = m_IndexBuffers.size();
    m_IndexBuffers.emplace_back(rhi.CreateIndexBuffer(
        SceneObjectSkyBox::skyboxIndices.data(),
        SceneObjectSkyBox::skyboxIndices.size(),
        static_cast<int32_t>(sizeof(SceneObjectSkyBox::skyboxIndices[0]))));
    m_dbcSkyBox.index_count = SceneObjectSkyBox::skyboxIndices.size();
    BuildIdentityMatrix(m_dbcSkyBox.modelMatrix);

    auto image = scene.SkyBox->GetTexture(0).GetTextureImage();
    auto radiance = scene.SkyBox->GetTexture(12).GetTextureImage();
    my_assert(image && radiance && !image->mipmaps.empty() && !radiance->mipmaps.empty());
    const auto mipLevels = static_cast<uint16_t>(std::max<size_t>(2, radiance->mipmaps.size()));
    const auto format = rhi.getDxgiFormat(*image);
    auto* texture = rhi.CreateTextureCubeArray(format, image->Width, image->Height, 2, mipLevels);
    for (uint32_t i = 0; i < 18; ++i) {
        auto face = scene.SkyBox->GetTexture(i).GetTextureImage();
        my_assert(face && rhi.getDxgiFormat(*face) == format && !face->mipmaps.empty());
        const uint32_t slice = i < 12 ? i % 6 : i % 6 + 6;
        if (i < 12) {
            const uint32_t mip = i / 6;
            my_assert(face->Width == (std::max)(1u, image->Width >> mip) &&
                      face->Height == (std::max)(1u, image->Height >> mip));
            rhi.UploadTextureSubresource(texture, *face, 0, mip + slice * mipLevels);
        } else {
            my_assert(face->Width == image->Width && face->Height == image->Height);
            for (uint32_t mip = 0; mip < face->mipmaps.size() && mip < mipLevels; ++mip) {
                rhi.UploadTextureSubresource(texture, *face, mip, mip + slice * mipLevels);
            }
        }
    }
    auto& skybox = m_Frames[0].skybox;
    skybox.buff = reinterpret_cast<TextureHandler>(texture);
    skybox.handler = skybox.buff;
    skybox.format = format;
    skybox.pixel_format = image->pixel_format;
    skybox.width = image->Width;
    skybox.height = image->Height;
    skybox.mips = mipLevels;
    skybox.size = 2;
    m_Textures.push_back(skybox);
}

void D3d12GraphicsManager::EndScene() {
    auto& rhi = m_rhi;
    const auto vertexCount = m_VertexBuffers.size(), indexCount = m_IndexBuffers.size();

    rhi.WaitForIdle();
    rhi.ResetAllBuffers();
    for (auto& buffer : m_VertexBuffers) SafeRelease(&buffer.buffer);
    for (auto& buffer : m_IndexBuffers) SafeRelease(&buffer.buffer);
    m_VertexBuffers.clear();
    m_IndexBuffers.clear();
    m_streamMeshes.clear();
    m_packedChunks.clear();
    m_renderStream.reset();
    m_streamSky.reset();
    if (TraceSceneGeometry() && (vertexCount || indexCount)) {
        cout << "D3D12_SCENE_GEOMETRY released vertices=" << vertexCount
             << " indices=" << indexCount << endl;
    }

    std::unordered_set<TextureHandler> released;
    for (auto& texture : m_Textures) {
        if (texture.buff && released.insert(texture.buff).second) ReleaseTexture(texture);
    }
    for (auto& frame : m_Frames) {
        frame.batchContexts.clear();
    }
    m_Textures.clear();
    m_materialTextures.clear();
    m_RenderedShadowMaps.clear();
    for (auto& frame : m_Frames) {
        frame.brdfLUT = {};
        frame.skybox = {};
        frame.frameContext.shadowMap = {};
        frame.frameContext.globalShadowMap = {};
        frame.frameContext.cubeShadowMap = {};
    }
    GraphicsManager::EndScene();
}

void D3d12GraphicsManager::BeginFrame(Frame& frame) {
    GraphicsManager::BeginFrame(frame);
    ImGui_ImplDX12_NewFrame();

    auto& rhi = m_rhi;
    if (m_pendingWidth > 0 && m_pendingHeight > 0) {
        rhi.WaitForIdle();
        GraphicsManager::ResizeCanvas(m_pendingWidth, m_pendingHeight);
        m_pendingWidth = m_pendingHeight = 0;
    }
    rhi.BeginFrame();
    if (frame.instanceTransformData.empty() ||
        frame.instanceTransformRanges.size() != frame.batchContexts.size() ||
        frame.frameIndex < 0 ||
        frame.frameIndex >= GfxConfiguration::kMaxInFlightFrameCount) {
        throw std::logic_error("Invalid D3D12 instance transform frame data");
    }
    const auto transformFrameIndex = rhi.GetCurrentFrameIndex();
    if (transformFrameIndex != static_cast<uint32_t>(frame.frameIndex) ||
        transformFrameIndex >= m_InstanceTransformBuffers.size() ||
        frame.instanceTransformData.size() >
            (std::numeric_limits<uint64_t>::max)() /
                sizeof(frame.instanceTransformData.front())) {
        throw std::overflow_error("D3D12 instance transform stream is too large");
    }
    const auto transformByteCount =
        static_cast<uint64_t>(frame.instanceTransformData.size()) *
        sizeof(frame.instanceTransformData.front());
    auto& instanceBuffer = m_InstanceTransformBuffers[transformFrameIndex];
    if (!instanceBuffer ||
        m_InstanceTransformBufferSizes[transformFrameIndex] < transformByteCount) {
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_UPLOAD;
        heap.CreationNodeMask = heap.VisibleNodeMask = 1;
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = static_cast<UINT64>(transformByteCount);
        desc.Height = 1;
        desc.DepthOrArraySize = 1;
        desc.MipLevels = 1;
        desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (FAILED(rhi.GetDevice()->CreateCommittedResource(
                &heap, D3D12_HEAP_FLAG_NONE, &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                IID_PPV_ARGS(instanceBuffer.ReleaseAndGetAddressOf())))) {
            throw std::runtime_error(
                "D3D12 instance transform buffer allocation failed");
        }
        m_InstanceTransformBufferSizes[transformFrameIndex] = transformByteCount;
    }
    void* instanceData = nullptr;
    const D3D12_RANGE instanceReadRange{0, 0};
    if (FAILED(instanceBuffer->Map(0, &instanceReadRange, &instanceData))) {
        throw std::runtime_error("D3D12 instance transform buffer map failed");
    }
    std::memcpy(instanceData, frame.instanceTransformData.data(),
                transformByteCount);
    instanceBuffer->Unmap(0, nullptr);

    for (const auto& context : frame.batchContexts) {
        if (!context->skinnedVertices) continue;
        const auto& batch = dynamic_cast<const D3dDrawBatchContext&>(*context);
        const auto& attributes = context->skinnedVertices->attributes;
        for (size_t i = 0; i < batch.skinBuffers->buffers.size(); ++i) {
            auto* buffer = batch.skinBuffers->buffers[i].Get();
            if (!buffer) continue;
            void* mapped = nullptr;
            const D3D12_RANGE readRange{0, 0};
            if (FAILED(buffer->Map(0, &readRange, &mapped))) {
                throw std::runtime_error("D3D12 skin vertex buffer map failed");
            }
            const auto size = batch.skinBuffers->sizes[i];
            std::memcpy(static_cast<uint8_t*>(mapped) + size * rhi.GetCurrentFrameIndex(),
                        attributes[i].data(), size);
            buffer->Unmap(0, nullptr);
        }
    }
    m_nextDrawDescriptor = 0;

    my_assert(frame.frameIndex == m_nFrameIndex);
}

void D3d12GraphicsManager::EndFrame(Frame& frame) {
    auto& rhi = m_rhi;
    UpdateDebugViews();
    rhi.EndFrame(false);
    rhi.DrawGUI(m_pCbvSrvUavHeapImGui);
    GraphicsManager::EndFrame(frame);
}

void D3d12GraphicsManager::BeginPass(Frame& frame) {
    auto& rhi = m_rhi;
    if (!frame.renderToTexture) return;
    auto& color = frame.colorTextures[frame.enableMSAA ? 1 : 0];
    auto* colorResource = reinterpret_cast<ID3D12Resource*>(color.buff);
    auto* depthResource = reinterpret_cast<ID3D12Resource*>(frame.depthTexture.buff);
    TransitionTexture(colorResource, D3D12_RESOURCE_STATE_RENDER_TARGET);
    auto* cmd = rhi.GetGraphicsCommandList();
    const auto rtv = m_renderTextures.at(colorResource).viewHeap->GetCPUDescriptorHandleForHeapStart();
    const auto dsv = m_renderTextures.at(depthResource).viewHeap->GetCPUDescriptorHandleForHeapStart();
    cmd->OMSetRenderTargets(1, &rtv, FALSE, &dsv);
    D3D12_VIEWPORT viewport{0, 0, static_cast<float>(color.width), static_cast<float>(color.height), 0, 1};
    D3D12_RECT scissor{0, 0, static_cast<LONG>(color.width), static_cast<LONG>(color.height)};
    cmd->RSSetViewports(1, &viewport);
    cmd->RSSetScissorRects(1, &scissor);
    if (frame.clearRT) {
        const float clear[] = {frame.clearColor[0], frame.clearColor[1], frame.clearColor[2], 1.0f};
        cmd->ClearRenderTargetView(rtv, clear, 0, nullptr);
        cmd->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
    }
}

void D3d12GraphicsManager::EndPass(Frame& frame) {
    if (frame.renderToTexture && !frame.enableMSAA) {
        TransitionTexture(reinterpret_cast<ID3D12Resource*>(frame.colorTextures[0].buff),
                          D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    }
}

void D3d12GraphicsManager::DrawBatch(const Frame& frame) {
    DrawGeometry(frame, nullptr);
}

void D3d12GraphicsManager::DrawTransparentBatch(const Frame& frame,
                                               const std::shared_ptr<PipelineState>& pipeline) {
    if (auto* pbr = dynamic_cast<D3d12PipelineState*>(pipeline.get())) DrawGeometry(frame, pbr);
}

void D3d12GraphicsManager::DrawGlazingShadowBatch(const Frame& frame) {
    DrawGeometry(frame, nullptr, true);
}

void D3d12GraphicsManager::DrawGeometry(const Frame& frame, D3d12PipelineState* transparent,
                                       bool glazingShadow) {
    auto& rhi = m_rhi;

    // Scratch buffer reused across draws; per-frame arena when the engine
    // allocators are on, default heap otherwise.
    std::pmr::memory_resource* scratch = std::pmr::get_default_resource();
#ifdef USE_ENGINE_ALLOCATORS
    if (auto* memory = m_MemoryProvider ? m_MemoryProvider() : nullptr) {
        scratch = &memory->FrameResource();
    }
#endif
    std::pmr::vector<D3D12_VERTEX_BUFFER_VIEW> views(scratch);

    if (frame.instanceTransformRanges.size() != frame.batchContexts.size()) {
        throw std::logic_error("D3D12 instance transform ranges are missing");
    }
    const auto draw = [&](const D3dDrawBatchContext& dbc,
                          const InstanceTransformRange& instanceRange) {
        auto* cmd = rhi.GetGraphicsCommandList();
        views.clear();
        if (dbc.property_count > 4) {
            throw std::logic_error("D3D12 mesh has too many vertex streams");
        }
        views.resize(5);
        for (size_t i = 0; i < dbc.property_count; ++i) {
            auto view = m_VertexBuffers[dbc.property_offset + i].descriptor;
            if (dbc.skinBuffers && dbc.skinBuffers->buffers[i]) {
                view.BufferLocation = dbc.skinBuffers->buffers[i]->GetGPUVirtualAddress() +
                                      dbc.skinBuffers->sizes[i] * m_rhi.GetCurrentFrameIndex();
            }
            views[i] = view;
        }
        if (instanceRange.offset > frame.instanceTransformData.size() ||
            instanceRange.count >
                frame.instanceTransformData.size() - instanceRange.offset ||
            static_cast<uint64_t>(instanceRange.count) *
                    sizeof(frame.instanceTransformData.front()) >
                (std::numeric_limits<UINT>::max)()) {
            throw std::logic_error("Invalid D3D12 draw batch instance range");
        }
        const auto& instanceBuffer =
            m_InstanceTransformBuffers[frame.frameIndex];
        if (!instanceBuffer) {
            throw std::logic_error("D3D12 instance transform buffer is unavailable");
        }
        views[4].BufferLocation =
            instanceBuffer->GetGPUVirtualAddress() +
            static_cast<uint64_t>(instanceRange.offset) *
                sizeof(frame.instanceTransformData.front());
        views[4].SizeInBytes =
            static_cast<UINT>(instanceRange.count *
                              sizeof(frame.instanceTransformData.front()));
        views[4].StrideInBytes =
            static_cast<UINT>(sizeof(frame.instanceTransformData.front()));
        cmd->IASetVertexBuffers(0, static_cast<UINT>(views.size()), views.data());
        cmd->IASetIndexBuffer(&m_IndexBuffers[dbc.index_offset].descriptor);
        cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        BindDrawResources(frame, dbc);
        cmd->DrawIndexedInstanced(dbc.index_count, instanceRange.count, 0, 0, 0);
    };

    if (!transparent) {
        const auto* caster = m_currentShadowLight >= 0
            ? &frame.lightInfo.lights[m_currentShadowLight] : nullptr;
        const bool residentShadowCasters = caster &&
            (caster->directionalGlazing[0] > 0.f || caster->lightType == LightType::Area);
        const bool pbr = !caster && m_activePipeline &&
                         m_activePipeline->vertexShaderName == "pbr.vert";
        bool usingExtendedUV = false;
        for (size_t batchIndex = 0; batchIndex < frame.batchContexts.size();
             ++batchIndex) {
            const auto& batch = frame.batchContexts[batchIndex];
            if (!residentShadowCasters && !batch->node->Visible()) continue;
            if (batch->meshLOD != SelectDrawBatchMeshLOD(frame, *batch)) continue;
            const auto& instanceRange =
                frame.instanceTransformRanges[batchIndex];
            if (!instanceRange.count) continue;
            const auto& dbc = static_cast<const D3dDrawBatchContext&>(*batch);
            if (dbc.alphaBlended != glazingShadow) continue;
            if (pbr && dbc.extendedUV != usingExtendedUV) {
                if (!m_activePipeline->lightmapPipelineState) CreatePSO(*m_activePipeline, false, true);
                usingExtendedUV = dbc.extendedUV;
                rhi.SetPipelineState(usingExtendedUV ? m_activePipeline->lightmapPipelineState.Get()
                                                      : m_activePipeline->pipelineState);
            }
            draw(dbc, instanceRange);
        }
        if (usingExtendedUV) rhi.SetPipelineState(m_activePipeline->pipelineState);
        return;
    }

    struct Pane { float depth; const D3dDrawBatchContext* batch; size_t batchIndex; };
    std::pmr::vector<Pane> panes(scratch);
    for (size_t batchIndex = 0; batchIndex < frame.batchContexts.size();
         ++batchIndex) {
        const auto& batch = frame.batchContexts[batchIndex];
        const auto& dbc = static_cast<const D3dDrawBatchContext&>(*batch);
        if (!dbc.alphaBlended || !dbc.node->Visible()) continue;
        if (dbc.meshLOD != SelectDrawBatchMeshLOD(frame, dbc)) continue;
        if (!frame.instanceTransformRanges[batchIndex].count) continue;
        auto center = dbc.center;
        TransformCoord(center, dbc.modelMatrix);
        TransformCoord(center, frame.frameContext.viewMatrix);
        panes.push_back({center[2], &dbc, batchIndex});
    }
    if (panes.empty()) return;
    std::ranges::sort(panes, [](const Pane& a, const Pane& b) {
        return a.depth == b.depth ? a.batch->batchIndex < b.batch->batchIndex : a.depth < b.depth;
    });
    if (!transparent->transparentPipelineState) CreatePSO(*transparent, true);
    rhi.SetRootSignature(transparent->rootSignature);
    rhi.SetPipelineState(transparent->transparentPipelineState.Get());
    for (const auto& pane : panes)
        draw(*pane.batch, frame.instanceTransformRanges[pane.batchIndex]);
}

void D3d12GraphicsManager::SetPipelineState(
    const std::shared_ptr<PipelineState>& pipelineState, const Frame& frame) {
    auto& rhi = m_rhi;
    m_activePipeline = nullptr;

    if (pipelineState) {
        std::shared_ptr<D3d12PipelineState> pState =
            dynamic_pointer_cast<D3d12PipelineState>(pipelineState);
        m_activePipeline = pState.get();

        if (!pState->pipelineState) {
            CreatePSO(*pState);
        }

        if (pState->pipelineType == PIPELINE_TYPE::COMPUTE) {
            rhi.SetComputePipelineState(pState->pipelineState, pState->rootSignature);
        } else {
            rhi.SetRootSignature(pState->rootSignature);
            rhi.SetPipelineState(pState->pipelineState);
            SetPerFrameConstants(frame);
            SetLightInfo(frame);
        }
    }
}

void D3d12GraphicsManager::SetPerFrameConstants(const Frame& frame) {
    auto& buffer = m_PerFrameConstantBuffers[frame.frameIndex];
    void* data = nullptr;
    D3D12_RANGE readRange{0, 0};
    my_assert(SUCCEEDED(buffer.buffer->Map(0, &readRange, &data)));
    PerFrameConstants constants = frame.frameContext;
    constants.ltcAreaLights = SupportsAreaLightShadows();
    memcpy(data, &constants, sizeof(constants));
    buffer.buffer->Unmap(0, nullptr);
}

void D3d12GraphicsManager::SetLightInfo(const Frame& frame) {
    auto& buffer = m_LightBuffers[frame.frameIndex];
    void* data = nullptr;
    D3D12_RANGE readRange{0, 0};
    my_assert(SUCCEEDED(buffer.buffer->Map(0, &readRange, &data)));
    memcpy(data, &frame.lightInfo, sizeof(frame.lightInfo));
    buffer.buffer->Unmap(0, nullptr);

    if (frame.areaLightBezierSegments.size() >
        MAX_AREA_LIGHT_BEZIER_SEGMENTS) {
        cerr << "Area-light Bezier segment buffer capacity exceeded\n";
        return;
    }
    if (!frame.areaLightBezierSegments.empty()) {
        auto& curves = m_AreaLightBezierBuffers[frame.frameIndex];
        data = nullptr;
        my_assert(SUCCEEDED(curves.buffer->Map(0, &readRange, &data)));
        memcpy(data, frame.areaLightBezierSegments.data(),
               frame.areaLightBezierSegments.size() *
                   sizeof(AreaLightBezierSegment));
        curves.buffer->Unmap(0, nullptr);
    }
}

void D3d12GraphicsManager::BindDrawResources(const Frame& frame, const DrawBatchContext& batch) {
    auto& rhi = m_rhi;
    auto* device = rhi.GetDevice();
    auto* cmd = rhi.GetGraphicsCommandList();
    my_assert(m_nextDrawDescriptor + kDescriptorsPerDraw <= kMaxDrawDescriptors);
    auto* heap = m_pDrawHeaps[frame.frameIndex];
    auto cpu = rhi.GetCpuDescriptorHandle(heap, m_nextDrawDescriptor);
    auto gpu = rhi.GetGpuDescriptorHandle(heap, m_nextDrawDescriptor);
    const UINT increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    D3D12_CONSTANT_BUFFER_VIEW_DESC cbv{};
    cbv.BufferLocation = m_LightBuffers[frame.frameIndex].buffer->GetGPUVirtualAddress();
    cbv.SizeInBytes = static_cast<UINT>(kSizeLightInfo);
    device->CreateConstantBufferView(&cbv, cpu);
    cpu.ptr += increment;
    cbv.BufferLocation = m_ShadowBuffers[frame.frameIndex].buffer->GetGPUVirtualAddress();
    if (m_currentShadowLight >= 0) cbv.BufferLocation += m_currentShadowLight * kSizeShadowMapConstantBuffer;
    cbv.SizeInBytes = static_cast<UINT>(kSizeShadowMapConstantBuffer);
    device->CreateConstantBufferView(&cbv, cpu);
    cpu.ptr += increment;

    const TextureBase* textures[] = {
        &batch.material.diffuseMap, &batch.material.normalMap,
        &batch.material.metallicMap, &batch.material.roughnessMap,
        &batch.material.aoMap, &batch.material.heightMap, &frame.brdfLUT,
        &frame.frameContext.shadowMap, &frame.frameContext.globalShadowMap,
        &frame.frameContext.cubeShadowMap, &frame.skybox, &frame.terrainHeightMap,
        &batch.material.bakedSunBounce, &batch.material.doorWindowDelta,
        &m_ltcTables[0], &m_ltcTables[1]
    };
    for (uint32_t i = 0; i < _countof(textures); ++i) {
        auto* resource = reinterpret_cast<ID3D12Resource*>(textures[i]->buff);
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Format = resource ? static_cast<DXGI_FORMAT>(textures[i]->format) : DXGI_FORMAT_R8G8B8A8_UNORM;
        if (i == 7 || i == 8) {
            srv.Format = DXGI_FORMAT_R32_FLOAT;
            srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
            srv.Texture2DArray.MipLevels = 1;
            srv.Texture2DArray.ArraySize = resource ? resource->GetDesc().DepthOrArraySize : 1;
        } else if (i == 9 || i == 10) {
            if (i == 9) srv.Format = DXGI_FORMAT_R32_FLOAT;
            srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBEARRAY;
            srv.TextureCubeArray.MipLevels = resource ? resource->GetDesc().MipLevels : 1;
            srv.TextureCubeArray.NumCubes = resource ? resource->GetDesc().DepthOrArraySize / 6 : 1;
        } else {
            srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            srv.Texture2D.MipLevels = resource ? resource->GetDesc().MipLevels : 1;
        }
        device->CreateShaderResourceView(resource, &srv, cpu);
        cpu.ptr += increment;
    }
    auto* curveBuffer =
        m_AreaLightBezierBuffers[frame.frameIndex].buffer;
    D3D12_SHADER_RESOURCE_VIEW_DESC curveSrv{};
    curveSrv.Shader4ComponentMapping =
        D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    curveSrv.Format = DXGI_FORMAT_UNKNOWN;
    curveSrv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    curveSrv.Buffer.FirstElement = 0;
    curveSrv.Buffer.NumElements = MAX_AREA_LIGHT_BEZIER_SEGMENTS;
    curveSrv.Buffer.StructureByteStride =
        sizeof(AreaLightBezierSegment);
    device->CreateShaderResourceView(curveBuffer, &curveSrv, cpu);
    cpu.ptr += increment;

    // t17: dedicated interior-map atlas (after t16 area-light Bezier buffer).
    auto* interiorResource =
        reinterpret_cast<ID3D12Resource*>(batch.material.interiorMap.buff);
    D3D12_SHADER_RESOURCE_VIEW_DESC interiorSrv{};
    interiorSrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    interiorSrv.Format = interiorResource
        ? static_cast<DXGI_FORMAT>(batch.material.interiorMap.format)
        : DXGI_FORMAT_R8G8B8A8_UNORM;
    interiorSrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    interiorSrv.Texture2D.MipLevels = interiorResource
        ? interiorResource->GetDesc().MipLevels : 1;
    device->CreateShaderResourceView(interiorResource, &interiorSrv, cpu);
    cpu.ptr += increment;

    ID3D12DescriptorHeap* heaps[] = {heap, m_pSamplerHeap};
    cmd->SetDescriptorHeaps(_countof(heaps), heaps);
    cmd->SetGraphicsRootConstantBufferView(0, m_PerFrameConstantBuffers[frame.frameIndex].buffer->GetGPUVirtualAddress());
    static_assert(sizeof(PerBatchConstants) % sizeof(uint32_t) == 0);
    static_assert(sizeof(PerBatchConstants) / sizeof(uint32_t) <= 44);
    cmd->SetGraphicsRoot32BitConstants(
        1, sizeof(PerBatchConstants) / sizeof(uint32_t),
        static_cast<const PerBatchConstants*>(&batch), 0);
    cmd->SetGraphicsRootDescriptorTable(2, gpu);
    cmd->SetGraphicsRootDescriptorTable(3, m_pSamplerHeap->GetGPUDescriptorHandleForHeapStart());
    m_nextDrawDescriptor += kDescriptorsPerDraw;
}

void D3d12GraphicsManager::Present() {
    auto& rhi = m_rhi;
    const auto frameIndex = m_nFrameIndex;
    rhi.Present();
    const auto& frame = m_Frames[frameIndex];
    if (frame.sceneTransitionFrame && frame.scene && frame.scene->TransitionMetrics) {
        const auto& transition = *frame.scene->TransitionMetrics;
        const auto& cpu = frame.cpuTimings;
        const auto& gpu = rhi.GetLastFrameTiming();
        const double renderCpuMs = cpu.beforePresentMs + gpu.submitMs + gpu.presentMs + gpu.frameWaitMs;
        cout << "CITY_TRANSITION_FRAME serial=" << gpu.serial
             << " scene_revision=" << frame.sceneResourceRevision
             << " frame_gap_ms=" << transition.viewerFrameGapMs
             << " structural_attach_ms=" << transition.structuralAttachMs
             << " render_scene_build_ms=" << transition.renderSceneBuildMs
             << " scene_resources_ms=" << cpu.sceneResourcesMs
             << " scene_setup_ms=" << cpu.sceneSetupMs
             << " lighting_setup_ms=" << cpu.lightingSetupMs
             << " material_texture_upload_ms=" << cpu.materialTextureUploadMs
             << " draw_record_ms=" << cpu.drawRecordMs
             << " end_frame_ms=" << cpu.endFrameMs
             << " submit_ms=" << gpu.submitMs
             << " present_ms=" << gpu.presentMs
             << " frame_wait_ms=" << gpu.frameWaitMs
             << " render_cpu_ms=" << renderCpuMs << '\n';
    }
    m_nFrameIndex = rhi.GetCurrentFrameIndex();
}

void D3d12GraphicsManager::DrawSkyBox(const Frame& frame) {
    if (!frame.skybox.buff) return;
    auto& rhi = m_rhi;
    auto* cmd = rhi.GetGraphicsCommandList();
    cmd->IASetVertexBuffers(0, 1, &m_VertexBuffers[m_dbcSkyBox.property_offset].descriptor);
    cmd->IASetIndexBuffer(&m_IndexBuffers[m_dbcSkyBox.index_offset].descriptor);
    cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    BindDrawResources(frame, m_dbcSkyBox);
    cmd->DrawIndexedInstanced(m_dbcSkyBox.index_count, 1, 0, 0, 0);
}

void D3d12GraphicsManager::GenerateCubemapArray(TextureCubeArray& texture_array) {
    auto& rhi = m_rhi;
    my_assert(texture_array.pixel_format == PIXEL_FORMAT::D32);
    my_assert(texture_array.size <= UINT16_MAX / 6);
    auto* texture = rhi.CreateDepthTextureArray(
        texture_array.width, texture_array.height,
        static_cast<uint16_t>(texture_array.size * 6));
    texture_array.buff = reinterpret_cast<TextureHandler>(texture);
    texture_array.handler = texture_array.buff;
    texture_array.format = DXGI_FORMAT_R32_TYPELESS;
    m_Textures.push_back(texture_array);
}

void D3d12GraphicsManager::GenerateTextureArray(Texture2DArray& texture_array) {
    auto& rhi = m_rhi;
    my_assert(texture_array.pixel_format == PIXEL_FORMAT::D32);
    my_assert(texture_array.size <= UINT16_MAX);
    auto* texture = rhi.CreateDepthTextureArray(
        texture_array.width, texture_array.height,
        static_cast<uint16_t>(texture_array.size));
    texture_array.buff = reinterpret_cast<TextureHandler>(texture);
    texture_array.handler = texture_array.buff;
    texture_array.format = DXGI_FORMAT_R32_TYPELESS;
    m_Textures.push_back(texture_array);
}

void D3d12GraphicsManager::CreateImGuiSrv(Texture2D& texture,
                                           const D3D12_SHADER_RESOURCE_VIEW_DESC& desc) {
    auto& rhi = m_rhi;
    uint32_t slot;
    if (!m_freeImGuiSlots.empty()) {
        slot = m_freeImGuiSlots.back();
        m_freeImGuiSlots.pop_back();
    } else {
        my_assert(m_nextImGuiSlot < 4096);
        slot = m_nextImGuiSlot++;
    }
    const auto cpu = rhi.GetCpuDescriptorHandle(m_pCbvSrvUavHeapImGui, slot);
    const auto gpu = rhi.GetGpuDescriptorHandle(m_pCbvSrvUavHeapImGui, slot);
    rhi.GetDevice()->CreateShaderResourceView(
        reinterpret_cast<ID3D12Resource*>(texture.buff), &desc, cpu);
    texture.handler = static_cast<TextureHandler>(gpu.ptr);
    m_imguiSlots.emplace(texture.buff, slot);
}

void D3d12GraphicsManager::GenerateTexture(Texture2D& texture) {
    auto& rhi = m_rhi;
    auto* device = rhi.GetDevice();
    const bool depth = texture.pixel_format == PIXEL_FORMAT::D32;
    my_assert(depth || texture.pixel_format == PIXEL_FORMAT::RGBA8);
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    heap.CreationNodeMask = heap.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = texture.width;
    desc.Height = texture.height;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = depth ? DXGI_FORMAT_D32_FLOAT : DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.SampleDesc.Count = texture.samples;
    desc.SampleDesc.Quality = texture.samples > 1 ? DXGI_STANDARD_MULTISAMPLE_QUALITY_PATTERN : 0;
    desc.Flags = depth ? D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL : D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    D3D12_CLEAR_VALUE clear{};
    clear.Format = desc.Format;
    if (depth) clear.DepthStencil.Depth = 1.0f;
    else {
        clear.Color[0] = 0.2f;
        clear.Color[1] = 0.3f;
        clear.Color[2] = 0.4f;
        clear.Color[3] = 1.0f;
    }
    RenderTexture info;
    info.state = depth ? D3D12_RESOURCE_STATE_DEPTH_WRITE :
        (texture.samples > 1 ? D3D12_RESOURCE_STATE_RENDER_TARGET : D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    ID3D12Resource* resource = nullptr;
    my_assert(SUCCEEDED(device->CreateCommittedResource(
        &heap, D3D12_HEAP_FLAG_NONE, &desc, info.state, &clear, IID_PPV_ARGS(&resource))));
    D3D12_DESCRIPTOR_HEAP_DESC viewHeapDesc{};
    viewHeapDesc.Type = depth ? D3D12_DESCRIPTOR_HEAP_TYPE_DSV : D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
    viewHeapDesc.NumDescriptors = 1;
    my_assert(SUCCEEDED(device->CreateDescriptorHeap(&viewHeapDesc, IID_PPV_ARGS(&info.viewHeap))));
    if (depth) {
        device->CreateDepthStencilView(resource, nullptr, info.viewHeap->GetCPUDescriptorHandleForHeapStart());
    } else {
        device->CreateRenderTargetView(resource, nullptr, info.viewHeap->GetCPUDescriptorHandleForHeapStart());
    }
    m_renderTextures.emplace(resource, info);
    texture.buff = reinterpret_cast<TextureHandler>(resource);
    texture.handler = texture.buff;
    texture.format = desc.Format;
    if (!depth && texture.samples == 1) {
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.Format = desc.Format;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srv.Texture2D.MipLevels = 1;
        CreateImGuiSrv(texture, srv);
    }
}

void D3d12GraphicsManager::CreateTextureView(Texture2D& texture_view,
                                              const TextureArrayBase& texture_array,
                                              uint32_t slice, uint32_t mip) {
    auto& rhi = m_rhi;
    auto* source = reinterpret_cast<ID3D12Resource*>(texture_array.buff);
    my_assert(source);
    auto sourceDesc = source->GetDesc();
    my_assert(slice < sourceDesc.DepthOrArraySize && mip < sourceDesc.MipLevels);
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    heap.CreationNodeMask = heap.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc = sourceDesc;
    desc.Width = (std::max)(UINT64(1), sourceDesc.Width >> mip);
    desc.Height = (std::max)(1u, sourceDesc.Height >> mip);
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Flags = D3D12_RESOURCE_FLAG_NONE;
    ID3D12Resource* target = nullptr;
    my_assert(SUCCEEDED(rhi.GetDevice()->CreateCommittedResource(
        &heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        nullptr, IID_PPV_ARGS(&target))));
    m_renderTextures.emplace(target, RenderTexture{nullptr, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE});
    source->AddRef();
    m_debugViews.emplace(target, DebugTextureView{source, mip + slice * sourceDesc.MipLevels});
    texture_view.buff = reinterpret_cast<TextureHandler>(target);
    texture_view.format = desc.Format == DXGI_FORMAT_R32_TYPELESS ? DXGI_FORMAT_R32_FLOAT : desc.Format;
    texture_view.pixel_format = texture_array.pixel_format;
    texture_view.width = static_cast<uint32_t>(desc.Width);
    texture_view.height = desc.Height;
    D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
    srv.Format = static_cast<DXGI_FORMAT>(texture_view.format);
    srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    srv.Texture2D.MipLevels = 1;
    CreateImGuiSrv(texture_view, srv);
}

void D3d12GraphicsManager::UpdateDebugViews() {
    auto* cmd = m_rhi.GetGraphicsCommandList();
    for (const auto& entry : m_debugViews) {
        auto* target = entry.first;
        auto* source = entry.second.source;
        my_assert(m_RenderedShadowMaps.contains(source));
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition.pResource = source;
        barrier.Transition.Subresource = entry.second.subresource;
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        cmd->ResourceBarrier(1, &barrier);
        TransitionTexture(target, D3D12_RESOURCE_STATE_COPY_DEST);
        D3D12_TEXTURE_COPY_LOCATION src{};
        src.pResource = source;
        src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        src.SubresourceIndex = entry.second.subresource;
        D3D12_TEXTURE_COPY_LOCATION dst{};
        dst.pResource = target;
        dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        cmd->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
        barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        cmd->ResourceBarrier(1, &barrier);
        TransitionTexture(target, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    }
}

void D3d12GraphicsManager::TransitionTexture(ID3D12Resource* resource,
                                             D3D12_RESOURCE_STATES state) {
    auto& info = m_renderTextures.at(resource);
    if (info.state == state) return;
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = resource;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = info.state;
    barrier.Transition.StateAfter = state;
    m_rhi.GetGraphicsCommandList()->ResourceBarrier(1, &barrier);
    info.state = state;
}

void D3d12GraphicsManager::MSAAResolve(std::optional<std::reference_wrapper<Texture2D>> target,
                                        Texture2D& source) {
    my_assert(target.has_value());
    auto* dst = reinterpret_cast<ID3D12Resource*>(target->get().buff);
    auto* src = reinterpret_cast<ID3D12Resource*>(source.buff);
    TransitionTexture(src, D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
    TransitionTexture(dst, D3D12_RESOURCE_STATE_RESOLVE_DEST);
    auto& rhi = m_rhi;
    rhi.GetGraphicsCommandList()->ResolveSubresource(dst, 0, src, 0, DXGI_FORMAT_R8G8B8A8_UNORM);
    TransitionTexture(src, D3D12_RESOURCE_STATE_RENDER_TARGET);
    TransitionTexture(dst, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
}

Texture2D My::D3d12GraphicsManager::CreateTexture(Image& img) {
    auto result = UploadTexture(img);
    D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
    srv.Format = static_cast<DXGI_FORMAT>(result.format);
    srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    srv.Texture2D.MipLevels = 1;
    CreateImGuiSrv(result, srv);
    return result;
}

Texture2D D3d12GraphicsManager::UploadTexture(Image& img, bool useMipChain) {
    Texture2D result;
    auto& rhi = m_rhi;
    result.format = rhi.getDxgiFormat(img);
    result.height = img.Height;
    result.width = img.Width;
    result.samples = 1;
    result.pixel_format = img.pixel_format;
    auto res = rhi.CreateTextureImage(img, useMipChain);
    result.mips = res->GetDesc().MipLevels;
    result.buff = (TextureHandler)res;
    return result;
}

void My::D3d12GraphicsManager::UpdateTexture(Texture2D& texture, Image& img) {
    auto& rhi = m_rhi;
    rhi.UpdateTexture((ID3D12Resource*)texture.buff, img);
}

void D3d12GraphicsManager::BeginShadowMap(
    const int32_t light_index, const TextureBase* pShadowmap, const int32_t layer_index, const Frame& frame) {
    my_assert(pShadowmap && pShadowmap->buff && light_index >= 0 && light_index < MAX_LIGHTS);
    auto& rhi = m_rhi;
    auto* cmd = rhi.GetGraphicsCommandList();
    auto* resource = reinterpret_cast<ID3D12Resource*>(pShadowmap->buff);
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = resource;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = m_RenderedShadowMaps.contains(resource)
        ? D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE : D3D12_RESOURCE_STATE_COMMON;
    barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_DEPTH_WRITE;
    cmd->ResourceBarrier(1, &barrier);

    const auto& light = frame.lightInfo.lights[light_index];
    const bool cube = light.lightType == LightType::Omni;
    D3D12_DEPTH_STENCIL_VIEW_DESC dsv{};
    dsv.Format = DXGI_FORMAT_D32_FLOAT;
    dsv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
    dsv.Texture2DArray.FirstArraySlice = cube ? layer_index * 6 : layer_index;
    dsv.Texture2DArray.ArraySize = cube ? 6 : 1;
    const auto handle = m_pShadowDsvHeap->GetCPUDescriptorHandleForHeapStart();
    rhi.GetDevice()->CreateDepthStencilView(resource, &dsv, handle);
    cmd->OMSetRenderTargets(0, nullptr, FALSE, &handle);
    cmd->ClearDepthStencilView(handle, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
    D3D12_VIEWPORT viewport{0, 0, static_cast<float>(pShadowmap->width),
                            static_cast<float>(pShadowmap->height), 0, 1};
    D3D12_RECT scissor{0, 0, static_cast<LONG>(pShadowmap->width),
                       static_cast<LONG>(pShadowmap->height)};
    cmd->RSSetViewports(1, &viewport);
    cmd->RSSetScissorRects(1, &scissor);

    ShadowMapConstants constants{};
    constants.light_index = light_index;
    constants.shadowmap_layer_index = static_cast<float>(layer_index);
    constants.near_plane = 1.0f;
    constants.far_plane = POINT_SHADOW_FAR_PLANE;
    if (cube) {
        const Vector3f position{light.lightPosition[0], light.lightPosition[1], light.lightPosition[2]};
        BuildD3d12PointShadowMatrices(constants.shadowMatrices, position,
                                      light.lightProjectionMatrix);
    }
    void* data = nullptr;
    D3D12_RANGE readRange{0, 0};
    auto* buffer = m_ShadowBuffers[frame.frameIndex].buffer;
    my_assert(SUCCEEDED(buffer->Map(0, &readRange, &data)));
    memcpy(static_cast<uint8_t*>(data) + light_index * kSizeShadowMapConstantBuffer,
           &constants, sizeof(constants));
    buffer->Unmap(0, nullptr);
    m_currentShadowLight = light_index;
}

void D3d12GraphicsManager::EndShadowMap(const TextureBase* pShadowmap,
                                        const int32_t layer_index, const Frame& frame) {
    auto& rhi = m_rhi;
    auto* resource = reinterpret_cast<ID3D12Resource*>(pShadowmap->buff);
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = resource;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_DEPTH_WRITE;
    barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    rhi.GetGraphicsCommandList()->ResourceBarrier(1, &barrier);
    m_RenderedShadowMaps.insert(resource);
    m_currentShadowLight = -1;
}

void D3d12GraphicsManager::SetShadowMaps(const Frame& frame) {
    auto* cmd = m_rhi.GetGraphicsCommandList();
    const TextureBase* textures[] = {&frame.frameContext.shadowMap, &frame.frameContext.globalShadowMap,
                                     &frame.frameContext.cubeShadowMap, &frame.skybox};
    for (const auto* texture : textures) {
        auto* resource = reinterpret_cast<ID3D12Resource*>(texture->buff);
        if (resource && m_RenderedShadowMaps.insert(resource).second) {
            D3D12_RESOURCE_BARRIER barrier{};
            barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            barrier.Transition.pResource = resource;
            barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COMMON;
            barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
            cmd->ResourceBarrier(1, &barrier);
        }
    }
}

void D3d12GraphicsManager::CreateTexture(SceneObjectTexture& texture) {
    if (m_materialTextures.find(texture.GetName()) != m_materialTextures.end()) return;
    auto image = texture.GetTextureImage();
    if (!image) {
        std::cerr << "Could not load material texture: " << texture.GetName() << std::endl;
        return;
    }
    auto uploaded = UploadTexture(*image, true);
    if (image->compressed &&
        (uploaded.format == DXGI_FORMAT_BC1_UNORM ||
         uploaded.format == DXGI_FORMAT_BC2_UNORM ||
         uploaded.format == DXGI_FORMAT_BC3_UNORM ||
         uploaded.format == DXGI_FORMAT_BC4_UNORM ||
         uploaded.format == DXGI_FORMAT_BC5_UNORM ||
         uploaded.format == DXGI_FORMAT_BC7_UNORM)) {
        auto& rhi = m_rhi;
        if (!m_pMipmapPipeline) {
            AssetLoader loader;
            auto shader = loader.SyncOpenAndReadBinary("Shaders/HLSL/generate_mips.comp.cso");
            my_assert(shader.GetData() && shader.GetDataSize());
            D3D12_SHADER_BYTECODE code{shader.GetData(), shader.GetDataSize()};
            m_pMipmapRoot = rhi.CreateRootSignature(code);
            D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
            desc.pRootSignature = m_pMipmapRoot;
            desc.CS = code;
            m_pMipmapPipeline = rhi.CreateComputePipeline(desc);
        }
        auto* source = reinterpret_cast<ID3D12Resource*>(uploaded.buff);
        auto* mipmapped = rhi.GenerateTextureMipmaps(source, m_pMipmapPipeline, m_pMipmapRoot);
        SafeRelease(&source);
        uploaded.buff = reinterpret_cast<TextureHandler>(mipmapped);
        uploaded.format = mipmapped->GetDesc().Format;
        uploaded.mips = mipmapped->GetDesc().MipLevels;
    }
    m_materialTextures.emplace(texture.GetName(), uploaded);
    m_Textures.push_back(uploaded);
}

void D3d12GraphicsManager::ReleaseTexture(TextureBase& texture) {
    ID3D12Resource* pTmp = reinterpret_cast<ID3D12Resource*>(texture.buff);
    auto debugView = m_debugViews.find(pTmp);
    if (debugView != m_debugViews.end()) {
        m_rhi.WaitForIdle();
        SafeRelease(&debugView->second.source);
        m_debugViews.erase(debugView);
    }
    auto view = m_renderTextures.find(pTmp);
    if (view != m_renderTextures.end()) {
        SafeRelease(&view->second.viewHeap);
        m_renderTextures.erase(view);
    }
    auto slot = m_imguiSlots.find(texture.buff);
    if (slot != m_imguiSlots.end()) {
        m_freeImGuiSlots.push_back(slot->second);
        m_imguiSlots.erase(slot);
    }
    SafeRelease(&pTmp);
    texture.buff = 0;
    texture.handler = 0;
}

void D3d12GraphicsManager::GenerateTextureForWrite(Texture2D& texture) {
    auto& rhi = m_rhi;
    auto* device = rhi.GetDevice();
    my_assert(texture.pixel_format == PIXEL_FORMAT::RG32);

    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    heap.CreationNodeMask = 1;
    heap.VisibleNodeMask = 1;

    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = texture.width;
    desc.Height = texture.height;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = DXGI_FORMAT_R32G32_FLOAT;
    desc.SampleDesc.Count = 1;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

    ID3D12Resource* resource = nullptr;
    my_assert(SUCCEEDED(device->CreateCommittedResource(
        &heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON,
        nullptr, IID_PPV_ARGS(&resource))));
    texture.format = desc.Format;
    texture.buff = reinterpret_cast<TextureHandler>(resource);
    D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
    srv.Format = desc.Format;
    srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    srv.Texture2D.MipLevels = 1;
    CreateImGuiSrv(texture, srv);
    m_Textures.push_back(texture);
}

void D3d12GraphicsManager::BindTextureForWrite(Texture2D& texture, const uint32_t slot_index) {
    my_assert(slot_index == 0 && texture.buff);
    auto& rhi = m_rhi;
    m_pComputeTexture = reinterpret_cast<ID3D12Resource*>(texture.buff);
    rhi.BindComputeTexture(m_pComputeTexture, m_pComputeHeap);
}

void D3d12GraphicsManager::BindTexture(Texture2D& texture, const uint32_t slot_index) {
    auto& rhi = m_rhi;
    my_assert(slot_index < 2);
    rhi.CreateDescriptorSet(m_pCbvSrvUavHeap, slot_index, (ID3D12Resource**)&texture.buff, 1);
    texture.handler = (TextureHandler)rhi.GetGpuDescriptorHandle(m_pCbvSrvUavHeap, slot_index).ptr;
}

void D3d12GraphicsManager::BindDebugTexture(Texture2D& texture, const uint32_t slot_index) {
    auto& rhi = m_rhi;
    rhi.CreateDescriptorSet(m_pCbvSrvUavHeapImGui, slot_index, (ID3D12Resource**)&texture.buff, 1);
    texture.handler = (TextureHandler)rhi.GetGpuDescriptorHandle(m_pCbvSrvUavHeapImGui, slot_index).ptr;
}

void D3d12GraphicsManager::Dispatch(const uint32_t width, const uint32_t height,
                                    const uint32_t depth) {
    m_rhi.Dispatch(width, height, depth);
}

void D3d12GraphicsManager::BeginCompute() {
    m_rhi.BeginCompute();
}

void D3d12GraphicsManager::EndCompute() {
    my_assert(m_pComputeTexture);
    m_rhi.EndCompute(m_pComputeTexture);
    m_pComputeTexture = nullptr;
}
