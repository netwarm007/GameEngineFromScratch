#include "VulkanGraphicsManager.hpp"
#include "VulkanShaderBindings.hpp"

#include <algorithm>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>

using namespace My;

VulkanGraphicsManager::~VulkanGraphicsManager() {
    m_rhi.CreateSwapChainCB({});
    m_rhi.DestroySwapChainCB({});
    m_commands.reset();
    try {
        m_rhi.AbortFrame();
        m_rhi.WaitGPU();
    } catch (const std::runtime_error& error) {
        std::cerr << "Vulkan graphics shutdown wait failed: " << error.what() << '\n';
    }
    m_rhi.DestroyUniformBuffers(m_uniforms);
}

int VulkanGraphicsManager::Initialize() {
    if (!m_rhi.GetDevice()) {
        throw std::logic_error("Vulkan graphics initialization requires an initialized RHI");
    }
    const auto result = GraphicsManager::Initialize();
    if (result != 0) return result;
    // Runtime failures follow the module contract: report an error code after
    // rolling back this manager, rather than unwinding through the application.
    try {
        struct Rollback {
            VulkanGraphicsManager& owner;
            bool active = true;
            ~Rollback() { if (active) owner.Finalize(); }
        } rollback{*this};
        if (m_rhi.GetPhysicalDevice().getProperties().limits.maxUniformBufferRange < sizeof(LightInfo)) {
            throw std::runtime_error(
                "Vulkan renderer requires the shared 32000-byte light "
                "uniform range");
        }
        InitializeFallbacks();
        if (m_rhi.HasSurface()) {
            InitializeCapture();
            m_rhi.CreateSwapChainCB([this] { CreateGuiTargets(); });
            m_rhi.DestroySwapChainCB([this] { m_guiTargets.clear(); });
            m_rhi.CreateSwapChain();
        }
        rollback.active = false;
    } catch (const std::exception& error) {
        std::cerr << "Vulkan graphics initialization failed: " << error.what() << '\n';
        return -1;
    }
    return 0;
}

void VulkanGraphicsManager::Finalize() {
    m_commands.reset();
    m_rhi.AbortFrame();
    m_frameRecording = m_rendering = false;
    m_InitPasses.clear();
    m_DispatchPasses.clear();
    m_DrawPasses.clear();
    GraphicsManager::Finalize();
    m_ownedTextures.clear();
    if (m_gui) m_gui->Finalize();
    m_gui.reset();
    m_rhi.CreateSwapChainCB({});
    m_rhi.DestroySwapChainCB({});
    m_guiTargets.clear();
    m_guiPass.reset();
    m_guiFormat = vk::Format::eUndefined;
    m_screenshot.clear();
    m_screenshotGate.clear();
    m_quitAfterCapture = false;
    m_fallback2D = {};
    m_fallbackShadow = {};
    m_fallbackCubeShadow = {};
    m_fallbackSky = {};
    m_sampler.reset();
    m_shadowSampler.reset();
    // The instance stream buffers are device-lifetime resources created in
    // BeginFrame; release them here so session teardown never destroys the
    // device while they are still alive.
    for (auto& buffer : m_instanceTransformBuffers) buffer = {};
    m_instanceTransformBufferSizes = {};
    m_nSceneRevision = 0;
    m_nFrameIndex = 0;
}

void VulkanGraphicsManager::EndScene() {
    m_commands.reset();
    m_rhi.AbortFrame();
    m_frameRecording = m_rendering = false;
    m_rhi.WaitGPU();
    for (auto& resources : m_renderResources) resources.Clear();
    m_graphicsPipeline.reset();
    m_rhi.DestroyUniformBuffers(m_uniforms);
    m_buffers.clear();
    m_materialTextures.clear();
    m_skyBatch = {};
    m_computeActive = false;
    m_computePipeline.reset();
    m_computeOutput = 0;
    std::set<TextureHandler> sharedTextures;
    for (auto& frame : m_Frames) {
        for (auto* texture : std::initializer_list<TextureBase*>{
                 &frame.brdfLUT, &frame.skybox, &frame.terrainHeightMap,
                 &frame.frameContext.shadowMap, &frame.frameContext.globalShadowMap,
                 &frame.frameContext.cubeShadowMap}) {
            if (texture->handler) sharedTextures.insert(texture->handler);
        }
    }
    for (const auto handle : sharedTextures) {
        TextureBase texture;
        texture.handler = handle;
        ReleaseTexture(texture);
    }
    GraphicsManager::EndScene();
    m_Textures.clear();
    material_map.clear();
    for (auto& frame : m_Frames) {
        const auto index = frame.frameIndex;
        frame = Frame{};
        frame.frameIndex = index;
    }
}

void VulkanGraphicsManager::SetPipelineState(
    const std::shared_ptr<PipelineState>& pipelineState, const Frame& frame) {
    auto state = std::dynamic_pointer_cast<VulkanPipelineState>(pipelineState);
    if (state && state->pipelineType == PIPELINE_TYPE::GRAPHIC) {
        if (!m_frameRecording || !m_rendering || !m_pipelines ||
            !state->pipelineLayout || !state->descriptorSetLayout) {
            throw std::logic_error("Vulkan graphics binding requires an active target and pipeline manager");
        }
        if (state->sampleCount != static_cast<uint32_t>(m_renderDepth->samples) ||
            (state->pixelFormat == PIXEL_FORMAT::UNKNOWN) != (m_renderColor == nullptr)) {
            throw std::invalid_argument("Vulkan pipeline does not match the target attachment/sample configuration");
        }
        if (!state->pipelineState) m_pipelines->CreateGraphicsPipeline(*state, m_renderPass);
        auto& pipelines = m_renderResources.at(m_nFrameIndex).pipelines;
        if (std::find(pipelines.begin(), pipelines.end(), state) == pipelines.end()) {
            pipelines.push_back(state);
        }
        m_graphicsPipeline = std::move(state);
        Command().bindPipeline(vk::PipelineBindPoint::eGraphics, *m_graphicsPipeline->pipelineState);
        return;
    }
    if (!m_computeActive || !state || state->pipelineType != PIPELINE_TYPE::COMPUTE ||
        !state->pipelineState || !state->pipelineLayout || !state->descriptorSetLayout) {
        throw std::logic_error("Vulkan compute binding requires a live compute pipeline and pass");
    }
    if (state->computeShaderName != "integrateBRDF.comp") {
        throw std::invalid_argument("Vulkan graphics compute binding currently supports the shared BRDF kernel only");
    }
    auto& pipelines = m_renderResources.at(m_nFrameIndex).pipelines;
    if (std::find(pipelines.begin(), pipelines.end(), state) == pipelines.end()) {
        pipelines.push_back(state);
    }
    m_computePipeline = std::move(state);
}

void VulkanGraphicsManager::GenerateCubemapArray(TextureCubeArray& texture_array) {
    if (texture_array.size > (std::numeric_limits<uint32_t>::max)() / 6) {
        throw std::invalid_argument("Vulkan cube array layer count overflows");
    }
    if (texture_array.pixel_format != PIXEL_FORMAT::D32 || texture_array.samples != 1) {
        throw std::invalid_argument("Vulkan cube-array generation currently requires D32");
    }
    GenerateTextureResource(texture_array, texture_array.size * 6,
        vk::ImageViewType::eCubeArray,
        vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eDepthStencilAttachment,
        vk::Format::eD32Sfloat);
    InitializeDepth(texture_array);
}

void VulkanGraphicsManager::GenerateTextureArray(Texture2DArray& texture_array) {
    if (texture_array.pixel_format != PIXEL_FORMAT::D32 || texture_array.samples != 1) {
        throw std::invalid_argument("Vulkan shadow-array generation requires D32");
    }
    GenerateTextureResource(texture_array, texture_array.size,
        vk::ImageViewType::e2DArray,
        vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eDepthStencilAttachment,
        vk::Format::eD32Sfloat);
    InitializeDepth(texture_array);
}

void VulkanGraphicsManager::ReleaseTexture(TextureBase& texture) {
    if (!texture.handler && !texture.buff) return;
    const auto& resource = GetTextureResource(texture);
    if (m_frameRecording && !m_ownedTextures.at(texture.handler)->parent) {
        throw std::logic_error("Cannot release an owned texture during Vulkan frame recording");
    }
    m_rhi.CheckTextureAvailable(resource);
    m_rhi.WaitGPU();
    if (!m_frameRecording) {
        for (auto& resources : m_renderResources) resources.Clear();
    }
    if (m_computeOutput == texture.handler) m_computeOutput = 0;
    for (auto& slot : m_computeSlots) {
        if (slot == texture.handler) slot = 0;
    }
    if (m_gui && m_ownedTextures.at(texture.handler)->guiVisible) {
        m_gui->ReleaseTexture(static_cast<ImTextureID>(texture.handler));
    }
    m_ownedTextures.erase(texture.handler);
    texture.handler = 0;
    texture.buff = 0;
}

void VulkanGraphicsManager::GenerateTextureResource(
    TextureBase& texture, uint32_t layers, vk::ImageViewType viewType,
    vk::ImageUsageFlags usage, vk::Format format) {
    if (texture.handler || texture.buff ||
        m_nextTexture == (std::numeric_limits<TextureHandler>::max)()) {
        throw std::invalid_argument("Vulkan texture generation requires an empty descriptor");
    }
    auto owned = std::make_shared<OwnedTexture>(m_rhi);
    owned->texture = m_rhi.CreateTexture(texture.width, texture.height, format,
        texture.mips, layers, viewType, usage,
        static_cast<vk::SampleCountFlagBits>(texture.samples));
    owned->guiVisible = viewType == vk::ImageViewType::e2D && texture.samples == 1;
    texture.handler = StoreTexture(std::move(owned));
}

VulkanRHI::Texture& VulkanGraphicsManager::GetTextureResource(const TextureBase& texture) {
    const auto found = m_ownedTextures.find(texture.handler);
    if (texture.buff || !texture.handler || found == m_ownedTextures.end()) {
        throw std::invalid_argument("Vulkan texture descriptor does not name a live owned texture");
    }
    return found->second->texture;
}

void VulkanGraphicsManager::GenerateTexture(Texture2D& texture) {
    vk::Format format;
    vk::ImageUsageFlags usage = vk::ImageUsageFlagBits::eSampled;
    switch (texture.pixel_format) {
        case PIXEL_FORMAT::RGBA8:
            format = vk::Format::eR8G8B8A8Unorm;
            usage |= vk::ImageUsageFlagBits::eColorAttachment;
            break;
        case PIXEL_FORMAT::D32:
            format = vk::Format::eD32Sfloat;
            usage |= vk::ImageUsageFlagBits::eDepthStencilAttachment;
            break;
        default: throw std::invalid_argument("Unsupported Vulkan render-target pixel format");
    }
    GenerateTextureResource(texture, 1, vk::ImageViewType::e2D, usage, format);
}

void VulkanGraphicsManager::GenerateTextureForWrite(Texture2D& texture) {
    if ((texture.pixel_format != PIXEL_FORMAT::RG32 &&
         texture.pixel_format != PIXEL_FORMAT::RGBA32) || texture.mips != 1 || texture.samples != 1) {
        throw std::invalid_argument("Vulkan shared compute output requires a single-mip floating-point texture");
    }
    // Shared HLSL declares RWTexture2D<float4>, reflected as rgba32f in SPIR-V.
    GenerateTextureResource(texture, 1, vk::ImageViewType::e2D,
        vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eStorage,
        vk::Format::eR32G32B32A32Sfloat);
}

void VulkanGraphicsManager::BindTextureForWrite(Texture2D& texture, const uint32_t slot_index) {
    if (!m_computeActive) throw std::logic_error("Vulkan storage binding requires an active compute pass");
    const auto& resource = GetTextureResource(texture);
    if (slot_index != 0 || !(resource.usage & vk::ImageUsageFlagBits::eStorage)) {
        throw std::invalid_argument("Vulkan shared compute output requires storage slot zero");
    }
    m_computeOutput = texture.handler;
    m_computeSlots[0] = texture.handler;
}

void VulkanGraphicsManager::BindTextureForAccess(Texture2D& texture, const uint32_t slot_index,
                                                 const ComputeAccess access) {
    if (!m_computeActive) throw std::logic_error("Vulkan storage binding requires an active compute pass");
    if (slot_index >= kMaxComputeStorageSlots) {
        throw std::invalid_argument("Vulkan compute storage slot is out of range");
    }
    auto& resource = GetTextureResource(texture);
    if (!(resource.usage & vk::ImageUsageFlagBits::eStorage)) {
        throw std::invalid_argument("Vulkan compute storage binding requires a storage image");
    }
    // The shared HLSL declares float2/float4 storage images, and only the two
    // formats GenerateTextureForWrite can produce carry the needed view type.
    if (resource.format != vk::Format::eR32G32B32A32Sfloat &&
        resource.format != vk::Format::eR32G32Sfloat) {
        throw std::invalid_argument("Vulkan compute storage image is not a supported float format");
    }
    (void)access;  // a storage image is readable and writable in Vulkan; the
                   // mode matters to the OpenGL path, not to the view here.
    m_computeSlots[slot_index] = texture.handler;
    m_computeStaged = true;
    if (!m_computeOutput) m_computeOutput = texture.handler;
}

void VulkanGraphicsManager::BarrierCompute() {
    if (!m_computeActive || !m_computeStaged) {
        throw std::logic_error("Vulkan stage barrier requires a staged compute region");
    }
    m_computeBarrierPending = true;
}

void VulkanGraphicsManager::Dispatch(const uint32_t width, const uint32_t height,
                                    const uint32_t depth) {
    if (!m_computeActive || !m_computePipeline || !m_computePipeline->pipelineState ||
        !m_computeOutput) {
        throw std::logic_error("Vulkan dispatch requires an active pass, live pipeline, and storage output");
    }
    std::array<TextureHandler, kMaxComputeStorageSlots> bound{};
    uint32_t boundCount = 0;
    for (uint32_t slot = 0; slot < kMaxComputeStorageSlots; ++slot) {
        bound[slot] = m_computeSlots[slot];
        if (bound[slot]) ++boundCount;
    }
    const auto limits = m_rhi.GetPhysicalDevice().getProperties().limits;
    if (m_computeStaged) {
        // Staged region: a grid that exists and fits the device is enough. The
        // equality rule that protects the legacy BRDF write (dispatch must
        // match the bound output) cannot be applied here because the backend
        // does not know a pipeline's thread group size; the extent-versus-image
        // check lives on the shared side, in ValidateComputeStages.
        if (!boundCount) {
            throw std::logic_error("Vulkan staged dispatch has no bound storage image");
        }
        if (boundCount == 1 && !bound[0]) {
            // One slot only can reuse the original layout, and that layout's
            // single binding is slot zero; a lone slot above zero needs the
            // staged layout so the descriptor lands where the shader reads it.
            throw std::invalid_argument(
                "A single-slot Vulkan staged region must bind slot zero");
        }
        if (!width || !height || !depth) {
            throw std::invalid_argument("Vulkan staged dispatch needs a non-empty workgroup grid");
        }
        if (width > limits.maxComputeWorkGroupCount[0] ||
            height > limits.maxComputeWorkGroupCount[1] ||
            depth > limits.maxComputeWorkGroupCount[2]) {
            throw std::runtime_error("Vulkan device cannot dispatch the staged workgroup grid");
        }
    } else {
        auto& output = m_ownedTextures.at(m_computeOutput)->texture;
        if (width != 512 || height != 512 || depth != 1 ||
            output.width != width || output.height != height) {
            throw std::invalid_argument("Shared BRDF dispatch requires exactly a 512-by-512 output");
        }
        if (width > limits.maxComputeWorkGroupCount[0] ||
            height > limits.maxComputeWorkGroupCount[1]) {
            throw std::runtime_error("Vulkan device cannot dispatch the shared BRDF workgroup grid");
        }
    }
    const auto device = m_rhi.GetDevice();
    // More than one bound slot needs the multi-slot layout; a single-slot
    // staged region keeps the original layout so nothing about the existing
    // one-image compute path changes shape.
    const uint32_t stagedSlots = m_computePipeline->stagedStorageSlots;
    const bool useMulti = m_computeStaged && boundCount > 1;
    if (useMulti && boundCount > stagedSlots) {
        throw std::runtime_error(
            "Vulkan staged region binds more storage images than the device allows per stage");
    }
    if (useMulti && (!m_stagedScratch || !m_ownedTextures.count(m_stagedScratch))) {
        // Unused slots still have to be backed, and pointing them at an image the
        // stage writes would alias two writable bindings. A private 1x1 storage
        // image is cheaper to reason about.
        Texture2D scratch;
        scratch.width = scratch.height = 1;
        scratch.pixel_format = PIXEL_FORMAT::RGBA32;
        GenerateTextureForWrite(scratch);
        m_stagedScratch = scratch.handler;
    }
    const std::array sizes{
        vk::DescriptorPoolSize(vk::DescriptorType::eUniformBufferDynamic, 4),
        vk::DescriptorPoolSize(vk::DescriptorType::eSampledImage, 12),
        vk::DescriptorPoolSize(vk::DescriptorType::eSampler, 2),
        vk::DescriptorPoolSize(vk::DescriptorType::eStorageImage,
                               useMulti ? stagedSlots : 1u)};
    const auto pool = device.createDescriptorPoolUnique({{}, 1, sizes});
    const auto& setLayout = useMulti ? *m_computePipeline->stagedDescriptorSetLayout
                                     : *m_computePipeline->descriptorSetLayout;
    const auto set = device.allocateDescriptorSets({*pool, setLayout}).front();
    std::array<vk::DescriptorImageInfo, kMaxComputeStorageSlots> infos{};
    std::vector<vk::WriteDescriptorSet> writes;
    for (uint32_t slot = 0; slot < (useMulti ? stagedSlots : 1u); ++slot) {
        // Every declared binding gets a real image: MoltenVK requires a backing
        // resource for each one, so slots the region does not address resolve to
        // the private scratch image.
        const auto handler = bound[slot] ? bound[slot] : m_stagedScratch;
        if (!handler || !m_ownedTextures.count(handler)) {
            throw std::logic_error("Vulkan compute dispatch has an unbacked storage binding");
        }
        auto& image = m_ownedTextures.at(handler)->texture;
        infos[slot] = vk::DescriptorImageInfo({}, image.descriptor, vk::ImageLayout::eGeneral);
        writes.push_back(vk::WriteDescriptorSet(set,
            VulkanShaderBindings::kStorageImageBase + slot, 0, 1,
            vk::DescriptorType::eStorageImage, &infos[slot]));
    }
    device.updateDescriptorSets(writes, {});
    const bool staged = m_computeStaged;
    const bool barrierPending = m_computeBarrierPending;
    m_rhi.ExecuteCommands([&](vk::CommandBuffer command) {
        const vk::ImageSubresourceRange range(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1);
        for (uint32_t slot = 0; slot < kMaxComputeStorageSlots; ++slot) {
            if (!bound[slot]) continue;
            // Storage images stay in eGeneral for the whole region so a later
            // stage can read what an earlier one wrote. TransitionTexture skips
            // a subresource that is already in the requested layout.
            m_rhi.TransitionTexture(command, m_ownedTextures.at(bound[slot])->texture, range,
                                    vk::ImageLayout::eGeneral);
        }
        if (staged && barrierPending) {
            // Publishes the previous stage's writes before this stage reads
            // them. Same-stage ordering inside one dispatch needs no barrier.
            std::vector<vk::ImageMemoryBarrier> barriers;
            for (uint32_t slot = 0; slot < kMaxComputeStorageSlots; ++slot) {
                if (!bound[slot]) continue;
                auto& image = m_ownedTextures.at(bound[slot])->texture;
                barriers.push_back(vk::ImageMemoryBarrier(
                    vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eShaderRead,
                    vk::ImageLayout::eGeneral, vk::ImageLayout::eGeneral,
                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, image.image, range));
            }
            command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                                    vk::PipelineStageFlagBits::eComputeShader, {}, {}, {}, barriers);
        }
        if (useMulti) {
            command.bindPipeline(vk::PipelineBindPoint::eCompute, *m_computePipeline->stagedPipelineState);
        } else {
            command.bindPipeline(vk::PipelineBindPoint::eCompute, *m_computePipeline->pipelineState);
        }
        const std::array<uint32_t, 4> offsets{};
        const auto& bindLayout = useMulti ? *m_computePipeline->stagedPipelineLayout
                                          : *m_computePipeline->pipelineLayout;
        command.bindDescriptorSets(vk::PipelineBindPoint::eCompute, bindLayout, 0, set, offsets);
        command.dispatch(width, height, depth);
        if (!staged) {
            m_rhi.TransitionTexture(command, m_ownedTextures.at(m_computeOutput)->texture,
                                    range, vk::ImageLayout::eShaderReadOnlyOptimal);
        }
    });
    m_computeBarrierPending = false;
}

std::vector<uint8_t> VulkanGraphicsManager::ReadTexture(const TextureBase& texture) {
    return ReadTexture(texture, 0, 0);
}

void VulkanGraphicsManager::BeginCompute() {
    if (!IsInitialized() || m_computeActive || m_frameRecording) {
        throw std::logic_error("Vulkan compute pass requires an initialized manager and no active pass");
    }
    m_computePipeline.reset();
    m_computeOutput = 0;
    m_computeStaged = false;
    m_computeBarrierPending = false;
    m_computeSlots.fill(0);
    m_computeActive = true;
}

void VulkanGraphicsManager::EndCompute() {
    if (!m_computeActive) throw std::logic_error("No Vulkan compute pass is active");
    if (m_computeStaged) {
        // A staged region leaves its images in eGeneral between stages, so the
        // hand-back to shader-read happens once, here, for every bound slot.
        // The legacy path already returned its single output inside Dispatch.
        const vk::ImageSubresourceRange range(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1);
        m_rhi.ExecuteCommands([&](vk::CommandBuffer command) {
            for (const auto handler : m_computeSlots) {
                if (!handler) continue;
                m_rhi.TransitionTexture(command, m_ownedTextures.at(handler)->texture, range,
                                        vk::ImageLayout::eShaderReadOnlyOptimal);
            }
        });
    }
    m_computePipeline.reset();
    m_computeOutput = 0;
    m_computeStaged = false;
    m_computeBarrierPending = false;
    m_computeSlots.fill(0);
    m_computeActive = false;
}
