#pragma once
#include <string>
#include <vector>

#include "IAssetReader.hpp"
#include "PipelineStateManager.hpp"
#include "VulkanRHI.hpp"

namespace My {
struct VulkanStageLimit {
    vk::DescriptorType type;
    uint32_t maxPerStage;
};

bool ValidateVulkanStageLimits(const std::vector<vk::DescriptorSetLayoutBinding>& bindings,
                               const std::vector<VulkanStageLimit>& limits,
                               std::string* error = nullptr);

struct VulkanPipelineState : public PipelineState {
    struct Stage {
        vk::UniqueShaderModule module;
        vk::ShaderStageFlagBits stage;
        std::string entry;
    };

    vk::UniqueDescriptorSetLayout descriptorSetLayout;
    vk::UniquePipelineLayout pipelineLayout;
    std::vector<Stage> stages;
    std::vector<vk::DescriptorSetLayoutBinding> descriptorBindings;
    vk::UniquePipeline pipelineState;

    explicit VulkanPipelineState(const PipelineState& state) : PipelineState(state) {}

    [[nodiscard]] bool HasDescriptorBinding(uint32_t binding) const {
        for (const auto& entry : descriptorBindings) {
            if (entry.binding == binding) return true;
        }
        return false;
    }

    [[nodiscard]] uint32_t CountStageBindings(vk::DescriptorType type,
                                              vk::ShaderStageFlagBits stage) const {
        uint32_t count = 0;
        for (const auto& entry : descriptorBindings) {
            if (entry.descriptorType == type && (entry.stageFlags & stage)) {
                count += entry.descriptorCount;
            }
        }
        return count;
    }
};

class VulkanPipelineStateManager : public PipelineStateManager {
   public:
    VulkanPipelineStateManager(VulkanRHI& rhi, IAssetReader& assets)
        : m_rhi(rhi), m_assets(assets) {}

    int Initialize() final;
    void Clear() final;
    void CreateGraphicsPipeline(VulkanPipelineState& state, vk::RenderPass renderPass);
    std::shared_ptr<VulkanPipelineState> CreateMaterialCopyPipeline(vk::RenderPass renderPass);
    void UnregisterPipelineState(PipelineState& pipelineState) final;

   protected:
    bool InitializePipelineState(PipelineState** ppPipelineState) final;
    void DestroyPipelineState(PipelineState& pipelineState) final;

   private:
    VulkanRHI& m_rhi;
    IAssetReader& m_assets;
};
}  // namespace My