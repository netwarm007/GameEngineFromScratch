#include "VulkanRHI.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <vector>

#include "geommath.hpp"
#include "portable.hpp"

const uint32_t MAX_FRAMES_IN_FLIGHT = My::GfxConfiguration::kMaxInFlightFrameCount;

static std::vector<const char*> deviceExtensions = {
    VK_KHR_SWAPCHAIN_EXTENSION_NAME};

const std::vector<const char*> validationLayers = {
    "VK_LAYER_KHRONOS_validation"};

#ifdef NDEBUG
const bool enableValidationLayers = false;
#else
const bool enableValidationLayers = true;
#endif

static VKAPI_ATTR VkBool32 VKAPI_CALL
debugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT messageSeverity,
              VkDebugUtilsMessageTypeFlagsEXT messageType,
              const VkDebugUtilsMessengerCallbackDataEXT* pCallbackData,
              void* pUserData) {
    std::cerr << "validation layer: " << pCallbackData->pMessage << std::endl;

    return VK_FALSE;
}

static void populateDebugMessengerCreateInfo(
    VkDebugUtilsMessengerCreateInfoEXT& createInfo) {
    createInfo = {};
    createInfo.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    createInfo.messageSeverity =
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    createInfo.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                             VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                             VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    createInfo.pfnUserCallback = debugCallback;
}

VKAPI_ATTR VkBool32 VKAPI_CALL
debugMessageFunc(VkDebugUtilsMessageSeverityFlagBitsEXT messageSeverity,
                 VkDebugUtilsMessageTypeFlagsEXT messageTypes,
                 VkDebugUtilsMessengerCallbackDataEXT const* pCallbackData,
                 void* pUserData) {
    if ((messageSeverity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) && pUserData) {
        ++*static_cast<std::atomic_uint*>(pUserData);
    }
    std::cerr << "Vulkan validation: " << pCallbackData->pMessage << '\n';

    return false;
}

std::vector<const char*> getRequiredExtensions() {
    std::vector<const char*> extensions;

    if (enableValidationLayers) {
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }

    return extensions;
}

bool checkValidationLayerSupport() {
    const auto layers = vk::enumerateInstanceLayerProperties();
    return std::any_of(layers.begin(), layers.end(), [](const auto& layer) {
        return std::strcmp(layer.layerName, validationLayers.front()) == 0;
    });
}

using namespace My;

namespace {
std::mutex vulkanDispatchMutex;

#if defined(VK_KHR_swapchain_maintenance1)
using MaintenanceFeatures = VkPhysicalDeviceSwapchainMaintenance1FeaturesKHR;
using PresentFenceInfo = VkSwapchainPresentFenceInfoKHR;
constexpr auto maintenanceFeaturesType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_KHR;
constexpr auto presentFenceInfoType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_KHR;
#elif defined(VK_EXT_swapchain_maintenance1)
using MaintenanceFeatures = VkPhysicalDeviceSwapchainMaintenance1FeaturesEXT;
using PresentFenceInfo = VkSwapchainPresentFenceInfoEXT;
constexpr auto maintenanceFeaturesType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_EXT;
constexpr auto presentFenceInfoType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT;
#endif

const char* findPresentFenceExtension(vk::PhysicalDevice device, bool khrSurface, bool extSurface) {
    if (!device || (!khrSurface && !extSurface)) return nullptr;
#if defined(VK_KHR_swapchain_maintenance1) || defined(VK_EXT_swapchain_maintenance1)
    const auto extensions = device.enumerateDeviceExtensionProperties();
    const auto available = [&](const char* name) {
        return std::any_of(extensions.begin(), extensions.end(), [name](const auto& extension) {
            return std::strcmp(extension.extensionName, name) == 0;
        });
    };
    const char* name = nullptr;
#ifdef VK_KHR_swapchain_maintenance1
    if (khrSurface && available(VK_KHR_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME)) {
        name = VK_KHR_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME;
    }
#endif
#ifdef VK_EXT_swapchain_maintenance1
    if (!name && extSurface && available(VK_EXT_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME)) {
        name = VK_EXT_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME;
    }
#endif
    if (name) {
        MaintenanceFeatures maintenance{maintenanceFeaturesType, nullptr, VK_FALSE};
        VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &maintenance, {}};
        VULKAN_HPP_DEFAULT_DISPATCHER.vkGetPhysicalDeviceFeatures2(device, &features);
        if (maintenance.swapchainMaintenance1) return name;
    }
#endif
    return nullptr;
}
}  // namespace

VulkanRHI::VulkanRHI() = default;

VulkanRHI::~VulkanRHI() { destroyAll(); }

void VulkanRHI::Initialize(const std::vector<const char*>& extensions,
                           const CreateSurfaceCBFunc& surface) {
    if (!surface) throw std::invalid_argument("Vulkan native initialization requires a surface callback");
    if (std::none_of(extensions.begin(), extensions.end(), [](const char* extension) {
            return extension && std::strcmp(extension, VK_KHR_SURFACE_EXTENSION_NAME) == 0;
        })) {
        throw std::invalid_argument("Vulkan native initialization requires VK_KHR_surface");
    }
    initializeDevice(extensions, surface);
}

void VulkanRHI::InitializeHeadless() {
    std::vector<const char*> extensions;
#ifdef __APPLE__
#ifdef VK_KHR_portability_enumeration
    extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
#else
    throw std::runtime_error("Headless MoltenVK requires SDK headers with portability enumeration");
#endif
#endif
    initializeDevice(extensions, {});
}

void VulkanRHI::initializeDevice(const std::vector<const char*>& extensions,
                                 const CreateSurfaceCBFunc& surface) {
    if (m_vkInstance) {
        throw std::logic_error("Vulkan RHI is already initialized");
    }
    m_dispatchLock = std::unique_lock(vulkanDispatchMutex, std::try_to_lock);
    if (!m_dispatchLock.owns_lock()) {
        throw std::logic_error("Another Vulkan RHI owns the active dispatch context");
    }
    try {
        VULKAN_HPP_DEFAULT_DISPATCHER.init(GetVulkanLoader().GetInstanceProcAddr());
        createInstance(extensions);
        setupDebugMessenger();
        if (surface) createSurface(surface);
        pickPhysicalDevice();
        createLogicalDevice();
        getDeviceQueues();
        createCommandPool();
        if (m_vkSurface) createSwapChain();
        createSyncObjects();
        createCommandBuffers();
    } catch (const std::exception&) {
        destroyAll();
        throw;
    }
}

void VulkanRHI::WaitGPU() {
    if (!m_vkDevice) return;
    m_vkDevice.waitIdle();
    for (size_t image = 0; image < m_presentPending.size(); ++image) {
        if (m_presentPending[image]) {
            if (m_vkDevice.waitForFences(m_vkPresentFences[image], VK_TRUE, UINT64_MAX) != vk::Result::eSuccess) {
                throw std::runtime_error("Vulkan presentation retirement fence wait failed");
            }
            m_presentPending[image] = false;
        }
    }
}

void VulkanRHI::destroyAll() {
    if (m_commands) m_commands->Cancel();
    if (m_vkDevice) {
        try {
            AbortFrame();
            WaitGPU();
        } catch (const vk::SystemError& error) {
            std::cerr << "Vulkan shutdown wait failed: " << error.what() << '\n';
        }

        cleanupSwapChain();

        m_vkDevice.destroyDescriptorPool(m_vkDescriptorPool);
        m_vkDescriptorPool = nullptr;
        m_vkDescriptorSets.clear();

        for (auto semaphore : m_vkImageAvailableSemaphores) {
            m_vkDevice.destroySemaphore(semaphore);
        }

        for (auto fence : m_vkInFlightFences) {
            m_vkDevice.destroyFence(fence);
        }

        m_vkImageAvailableSemaphores.clear();
        m_vkRenderFinishedSemaphores.clear();
        m_vkInFlightFences.clear();
        m_vkCommandBuffers.clear();
        m_vkDevice.destroyCommandPool(m_vkCommandPool);
        m_vkDevice.destroyCommandPool(m_vkCommandPoolTransfer);
        m_vkCommandPool = nullptr;
        m_vkCommandPoolTransfer = nullptr;

        m_vkDevice.destroy();
        m_vkDevice = nullptr;
    }

    if (m_vkInstance) {
        if (m_vkSurface) m_vkInstance.destroySurfaceKHR(m_vkSurface);
        m_vkSurface = nullptr;
        if (m_vkDebugMessenger && m_destroyDebugMessenger) {
            m_destroyDebugMessenger(m_vkInstance, m_vkDebugMessenger, nullptr);
        }
        m_vkDebugMessenger = nullptr;
        m_destroyDebugMessenger = nullptr;
        m_vkInstance.destroy();
        m_vkInstance = nullptr;
    }
    m_vkPhysicalDevice = nullptr;
    m_vkGraphicsQueue = nullptr;
    m_vkComputeQueue = nullptr;
    m_vkPresentQueue = nullptr;
    m_vkTransferQueue = nullptr;
    m_nCurrentFrame = 0;
    m_currentImage = 0;
    m_frameActive = false;
    m_recreateSwapChain = false;
    m_surfaceMaintenanceKHR = false;
    m_surfaceMaintenanceEXT = false;
    m_presentationFencesEnabled = false;
    if (m_dispatchLock.owns_lock()) {
        VULKAN_HPP_DEFAULT_DISPATCHER = {};
        m_dispatchLock.unlock();
    }
}

void VulkanRHI::createInstance(std::vector<const char*> extensions) {
    if (m_vkInstance) throw std::logic_error("Vulkan instance is already initialized");
    for (const char* extension : extensions) {
        if (!extension) throw std::invalid_argument("Null Vulkan instance extension");
    }
    if (enableValidationLayers && !checkValidationLayerSupport()) {
        throw std::runtime_error(
            "validation layers requested, but not available!");
    }

    const auto availableExtensions = vk::enumerateInstanceExtensionProperties();
    const auto available = [&](const char* name) {
        return std::any_of(availableExtensions.begin(), availableExtensions.end(), [name](const auto& extension) {
            return std::strcmp(extension.extensionName, name) == 0;
        });
    };
    const auto requested = [&](const char* name) {
        return std::any_of(extensions.begin(), extensions.end(), [name](const char* extension) {
            return std::strcmp(extension, name) == 0;
        });
    };
    const auto add = [&](const char* name) {
        if (!requested(name)) extensions.push_back(name);
    };
    if (enableValidationLayers) add(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    if (requested(VK_KHR_SURFACE_EXTENSION_NAME)) {
#if !defined(VK_KHR_swapchain_maintenance1) && !defined(VK_EXT_swapchain_maintenance1)
        throw std::runtime_error("Native Vulkan requires SDK headers exposing swapchain-maintenance1; headless Vulkan 1.1 remains supported");
#else
        if (!available(VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME)) {
            throw std::runtime_error("Native Vulkan requires VK_KHR_get_surface_capabilities2");
        }
#ifdef VK_KHR_swapchain_maintenance1
        m_surfaceMaintenanceKHR = available(VK_KHR_SURFACE_MAINTENANCE_1_EXTENSION_NAME);
        if (m_surfaceMaintenanceKHR) add(VK_KHR_SURFACE_MAINTENANCE_1_EXTENSION_NAME);
#endif
#ifdef VK_EXT_swapchain_maintenance1
        m_surfaceMaintenanceEXT = available(VK_EXT_SURFACE_MAINTENANCE_1_EXTENSION_NAME);
        if (m_surfaceMaintenanceEXT) add(VK_EXT_SURFACE_MAINTENANCE_1_EXTENSION_NAME);
#endif
        if (!m_surfaceMaintenanceKHR && !m_surfaceMaintenanceEXT) {
            throw std::runtime_error("Native Vulkan requires a supported surface-maintenance1 extension");
        }
        add(VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME);
#endif
    }
    for (const char* extension : extensions) {
        if (!available(extension)) {
            throw std::runtime_error(std::string("Required Vulkan instance extension unavailable: ") + extension);
        }
    }

    std::cout << "create instance with extensions:\n";

    for (const auto& extension : extensions) {
        std::cout << '\t' << extension << std::endl;
    }

    // 初始化 vk::ApplicationInfo 结构体
    vk::ApplicationInfo applicationInfo(
        "Hello, Vulkan!", VK_MAKE_VERSION(1, 0, 0), "GEFS",
        VK_MAKE_VERSION(0, 1, 0), VK_API_VERSION_1_1);

    vk::InstanceCreateInfo instanceCreateInfo({}, &applicationInfo, {}, extensions);
    if (enableValidationLayers) instanceCreateInfo.setPEnabledLayerNames(validationLayers);
    const vk::DebugUtilsMessengerCreateInfoEXT debugInfo(
        {}, vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning |
                vk::DebugUtilsMessageSeverityFlagBitsEXT::eError,
        vk::DebugUtilsMessageTypeFlagBitsEXT::eGeneral |
            vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation |
            vk::DebugUtilsMessageTypeFlagBitsEXT::ePerformance,
        debugMessageFunc, &m_validationErrors);
    const VkValidationFeatureEnableEXT sync =
        VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT;
    const VkValidationFeaturesEXT validation{
        VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT, &debugInfo, 1, &sync, 0, nullptr};
    if (enableValidationLayers) instanceCreateInfo.pNext = &validation;
#ifdef VK_KHR_portability_enumeration
    if (std::any_of(extensions.begin(), extensions.end(), [](const char* extension) {
            return std::strcmp(extension, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME) == 0;
        })) {
        instanceCreateInfo.flags |= vk::InstanceCreateFlagBits::eEnumeratePortabilityKHR;
    }
#endif

    m_vkInstance = vk::createInstance(instanceCreateInfo);
    VULKAN_HPP_DEFAULT_DISPATCHER.init(m_vkInstance);
}

void VulkanRHI::setupDebugMessenger() {
    if (enableValidationLayers) {
        const auto createDebugMessenger =
            reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
                m_vkInstance.getProcAddr("vkCreateDebugUtilsMessengerEXT"));
        m_destroyDebugMessenger =
            reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
                m_vkInstance.getProcAddr("vkDestroyDebugUtilsMessengerEXT"));
        if (!createDebugMessenger || !m_destroyDebugMessenger) {
            throw std::runtime_error("Vulkan debug utils entry points unavailable");
        }

        vk::DebugUtilsMessageSeverityFlagsEXT severityFlags(
            vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning |
            vk::DebugUtilsMessageSeverityFlagBitsEXT::eError);
        vk::DebugUtilsMessageTypeFlagsEXT messageTypeFlags(
            vk::DebugUtilsMessageTypeFlagBitsEXT::eGeneral |
            vk::DebugUtilsMessageTypeFlagBitsEXT::ePerformance |
            vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation);
        const vk::DebugUtilsMessengerCreateInfoEXT info(
            {}, severityFlags, messageTypeFlags, &debugMessageFunc, &m_validationErrors);
        VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
        const auto result = createDebugMessenger(
            m_vkInstance, reinterpret_cast<const VkDebugUtilsMessengerCreateInfoEXT*>(&info),
            nullptr, &messenger);
        if (result != VK_SUCCESS) {
            throw std::runtime_error("Failed to create Vulkan debug messenger: " +
                                     std::to_string(result));
        }
        m_vkDebugMessenger = messenger;
    }
}

void VulkanRHI::createSurface(
    const CreateSurfaceCBFunc&
        createSurfaceKHR) {
    if (!m_vkInstance || !createSurfaceKHR) {
        throw std::logic_error("Vulkan surface requires an instance and callback");
    }
    createSurfaceKHR(m_vkInstance, m_vkSurface);
    if (!m_vkSurface) throw std::runtime_error("Vulkan surface callback returned no surface");
}

// 一些辅助结构体和辅助方法
struct QueueFamilyIndices {
    std::optional<uint32_t> graphicsFamily;
    std::optional<uint32_t> presentFamily;
    std::optional<uint32_t> transferFamily;

    bool isComplete() {
        return graphicsFamily.has_value() && presentFamily.has_value() &&
               transferFamily.has_value();
    }
};

static QueueFamilyIndices findQueueFamilies(const vk::PhysicalDevice& device,
                                            const VkSurfaceKHR surface) {
    QueueFamilyIndices _indices;
    std::vector<vk::QueueFamilyProperties> queueFamilyProperties =
        device.getQueueFamilyProperties();

    int i = 0;
    for (const auto& queueFamilyProperty : queueFamilyProperties) {
        const auto required = vk::QueueFlagBits::eGraphics | vk::QueueFlagBits::eCompute;
        if (!_indices.graphicsFamily.has_value() &&
            (queueFamilyProperty.queueFlags & required) == required) {
            _indices.graphicsFamily = i;
            _indices.transferFamily = i;
        }

        if (surface) {
            if (!_indices.presentFamily.has_value() && device.getSurfaceSupportKHR(i, surface)) {
                _indices.presentFamily = i;
            }
        } else {
            _indices.presentFamily = _indices.graphicsFamily;
        }

        if (_indices.isComplete()) break;

        i++;
    }

    if (!_indices.transferFamily.has_value()) {
        _indices.transferFamily = _indices.graphicsFamily;
    }

    return _indices;
};

struct SwapChainSupportDetails {
    vk::SurfaceCapabilitiesKHR capabilities;
    std::vector<vk::SurfaceFormatKHR> formats;
    std::vector<vk::PresentModeKHR> presentModes;
};

static SwapChainSupportDetails querySwapChainSupport(
    const vk::PhysicalDevice& device, const vk::SurfaceKHR& surface) {
    SwapChainSupportDetails details;

    details.capabilities = device.getSurfaceCapabilitiesKHR(surface);

    details.formats = device.getSurfaceFormatsKHR(surface);

    details.presentModes = device.getSurfacePresentModesKHR(surface);

    return details;
};

void VulkanRHI::pickPhysicalDevice() {
    std::vector<vk::PhysicalDevice> devices =
        m_vkInstance.enumeratePhysicalDevices();

    if (devices.size() == 0) {
        throw std::runtime_error("failed to find GPUs with Vulkan support!");
    }

    // 设备能力检测用辅助函数
    auto checkDeviceExtensionSupport = [](vk::PhysicalDevice device) -> bool {
        std::vector<vk::ExtensionProperties> availableExtensions =
            device.enumerateDeviceExtensionProperties();

        std::set<std::string> requiredExtensions(deviceExtensions.begin(),
                                                 deviceExtensions.end());

        for (const auto& extension : availableExtensions) {
            requiredExtensions.erase(extension.extensionName);
        }

        return requiredExtensions.empty();
    };

    // 设备能力检查
    auto isDeviceSuitable = [&](const vk::PhysicalDevice& device,
                                const vk::SurfaceKHR& surface) -> bool {
        if (device.getProperties().apiVersion < VK_API_VERSION_1_1) return false;
        auto _indices = findQueueFamilies(device, surface);

        bool extensionsSupported = !surface || checkDeviceExtensionSupport(device);
        if (surface && !findPresentFenceExtension(device, m_surfaceMaintenanceKHR, m_surfaceMaintenanceEXT)) {
            std::cerr << "Vulkan native device rejected: swapchain-maintenance1 presentation fences required\n";
            return false;
        }
        if (!_indices.isComplete() || !extensionsSupported) return false;

        bool swapChainAdequate = !surface;
        if (surface && extensionsSupported) {
            SwapChainSupportDetails swapChainSupport =
                querySwapChainSupport(device, surface);
            swapChainAdequate = !swapChainSupport.formats.empty() &&
                                !swapChainSupport.presentModes.empty();
        }

        vk::PhysicalDeviceFeatures supportedFeatures = device.getFeatures();

        return _indices.isComplete() && extensionsSupported &&
               swapChainAdequate && supportedFeatures.imageCubeArray;
    };

    for (const auto& device : devices) {
        std::cout << "Checking Vulkan device: " << device.getProperties().deviceName << '\n';
        if (isDeviceSuitable(device, m_vkSurface)) {
            m_vkPhysicalDevice = device;
            m_vkMsaaSamples = getMaxUsableSampleCount();
            if (m_fGetGfxConfigCB &&
                static_cast<uint32_t>(m_vkMsaaSamples) != m_fGetGfxConfigCB().msaaSamples) {
                std::cerr << "Requested Vulkan MSAA count unsupported; using "
                          << static_cast<uint32_t>(m_vkMsaaSamples) << " samples\n";
            }
            break;
        }
    }

    if (!m_vkPhysicalDevice) {
        throw std::runtime_error("No suitable Vulkan 1.1 graphics/compute device; native presentation also requires swapchain-maintenance1");
    }
}

void VulkanRHI::createLogicalDevice() {
    auto indices = findQueueFamilies(m_vkPhysicalDevice, m_vkSurface);

    std::vector<vk::DeviceQueueCreateInfo> queueCreateInfos;
    std::set<uint32_t> uniqueQueueFamilies;
    if (indices.graphicsFamily.has_value()) {
        uniqueQueueFamilies.emplace(indices.graphicsFamily.value());
    }
    if (indices.presentFamily.has_value()) {
        uniqueQueueFamilies.emplace(indices.presentFamily.value());
    }
    if (indices.transferFamily.has_value()) {
        uniqueQueueFamilies.emplace(indices.transferFamily.value());
    }

    float queuePriority = 1.0f;
    for (uint32_t queueFamily : uniqueQueueFamilies) {
        vk::DeviceQueueCreateInfo queueCreateInfo(
            vk::DeviceQueueCreateFlags(), queueFamily, 1, &queuePriority);
        queueCreateInfos.push_back(queueCreateInfo);
    }

    const auto supported = m_vkPhysicalDevice.getFeatures();
    vk::PhysicalDeviceFeatures deviceFeatures;
    deviceFeatures.samplerAnisotropy = supported.samplerAnisotropy;
    deviceFeatures.sampleRateShading = supported.sampleRateShading;
    deviceFeatures.imageCubeArray = VK_TRUE;
    deviceFeatures.geometryShader = supported.geometryShader;
    deviceFeatures.textureCompressionBC = supported.textureCompressionBC;
    deviceFeatures.textureCompressionETC2 = supported.textureCompressionETC2;
    deviceFeatures.textureCompressionASTC_LDR = supported.textureCompressionASTC_LDR;
    deviceFeatures.shaderStorageImageExtendedFormats = supported.shaderStorageImageExtendedFormats;
    m_bUseSampleShading = deviceFeatures.sampleRateShading;

    std::vector<const char*> extensions;
    if (m_vkSurface) extensions = deviceExtensions;

    for (const auto& extension : m_vkPhysicalDevice.enumerateDeviceExtensionProperties()) {
        if (std::strcmp(extension.extensionName, "VK_KHR_portability_subset") == 0) {
            extensions.push_back("VK_KHR_portability_subset");
        }
    }

    vk::DeviceCreateInfo createInfo(vk::DeviceCreateFlags(), queueCreateInfos,
                                    {}, extensions, &deviceFeatures);
#if defined(VK_KHR_swapchain_maintenance1) || defined(VK_EXT_swapchain_maintenance1)
    MaintenanceFeatures maintenance{maintenanceFeaturesType, nullptr, VK_TRUE};
    if (m_vkSurface) {
        const auto extension = findPresentFenceExtension(m_vkPhysicalDevice, m_surfaceMaintenanceKHR, m_surfaceMaintenanceEXT);
        if (!extension) throw std::runtime_error("Native Vulkan device lacks swapchain-maintenance1");
        extensions.push_back(extension);
        createInfo.setPEnabledExtensionNames(extensions);
        createInfo.pNext = &maintenance;
    }
#else
    if (m_vkSurface) throw std::runtime_error("Native Vulkan SDK lacks swapchain-maintenance1");
#endif
    m_vkDevice = m_vkPhysicalDevice.createDevice(createInfo);
    VULKAN_HPP_DEFAULT_DISPATCHER.init(m_vkDevice);
    m_presentationFencesEnabled = static_cast<bool>(m_vkSurface);
}

static vk::SurfaceFormatKHR chooseSwapSurfaceFormat(
    const std::vector<vk::SurfaceFormatKHR>& availableFormats) {
    if (availableFormats.empty()) throw std::runtime_error("Vulkan surface has no formats");
    if (availableFormats.size() == 1 && availableFormats.front().format == vk::Format::eUndefined) {
        return {vk::Format::eB8G8R8A8Unorm, vk::ColorSpaceKHR::eSrgbNonlinear};
    }
    for (const auto& availableFormat : availableFormats) {
        if (availableFormat.format == vk::Format::eB8G8R8A8Unorm &&
            availableFormat.colorSpace == vk::ColorSpaceKHR::eSrgbNonlinear) {
            return availableFormat;
        }
    }

    for (const auto& availableFormat : availableFormats) {
        if (availableFormat.format == vk::Format::eR8G8B8A8Unorm &&
            availableFormat.colorSpace == vk::ColorSpaceKHR::eSrgbNonlinear) return availableFormat;
    }
    throw std::runtime_error("Vulkan composition requires an RGBA8/BGRA8 UNORM surface for display-encoded shared shaders");
}

static const vk::PresentModeKHR chooseSwapPresentMode(
    const std::vector<vk::PresentModeKHR>& availablePresentModes) {
    for (const auto& availablePresentMode : availablePresentModes) {
        if (availablePresentMode == vk::PresentModeKHR::eMailbox) {
            return availablePresentMode;
        }
    }

    return vk::PresentModeKHR::eFifo;
}

static vk::Extent2D chooseSwapExtent(
    const int width, const int height,
    const vk::SurfaceCapabilitiesKHR& capabilities) {
    if (capabilities.currentExtent.width !=
        std::numeric_limits<uint32_t>::max()) {
        return capabilities.currentExtent;
    } else {
        vk::Extent2D actualExtent = {static_cast<uint32_t>(width),
                                     static_cast<uint32_t>(height)};

        actualExtent.width =
            std::clamp(actualExtent.width, capabilities.minImageExtent.width,
                       capabilities.maxImageExtent.width);
        actualExtent.height =
            std::clamp(actualExtent.height, capabilities.minImageExtent.height,
                       capabilities.maxImageExtent.height);

        return actualExtent;
    }
}

void VulkanRHI::createSwapChain() {
    if (!m_vkDevice || !m_vkSurface || !m_presentationFencesEnabled) {
        throw std::logic_error("Vulkan swapchain requires native presentation-fence support");
    }
    if (!m_fQueryFramebufferSizeCB) {
        throw std::logic_error("Vulkan swapchain requires a framebuffer size callback");
    }
    if (m_vkSwapChain) {
        throw std::logic_error("Existing Vulkan swapchain must be released before recreation");
    }
    uint32_t width = 0, height = 0;
    m_fQueryFramebufferSizeCB(width, height);
    if (width == 0 || height == 0) return;

    SwapChainSupportDetails swapChainSupport =
        querySwapChainSupport(m_vkPhysicalDevice, m_vkSurface);

    vk::SurfaceFormatKHR surfaceFormat =
        chooseSwapSurfaceFormat(swapChainSupport.formats);
    vk::PresentModeKHR presentMode =
        chooseSwapPresentMode(swapChainSupport.presentModes);
    vk::Extent2D extent =
        chooseSwapExtent(width, height, swapChainSupport.capabilities);
    if (extent.width == 0 || extent.height == 0) return;

    uint32_t imageCount = swapChainSupport.capabilities.minImageCount + 1;

    if (swapChainSupport.capabilities.maxImageCount > 0 &&
        imageCount > swapChainSupport.capabilities.maxImageCount) {
        imageCount = swapChainSupport.capabilities.maxImageCount;
    }

    vk::SwapchainCreateInfoKHR createInfo(
        vk::SwapchainCreateFlagsKHR(), m_vkSurface, imageCount,
        surfaceFormat.format, surfaceFormat.colorSpace, extent, 1,
        vk::ImageUsageFlagBits::eColorAttachment);
    m_swapChainCanCapture = bool(swapChainSupport.capabilities.supportedUsageFlags &
                                 vk::ImageUsageFlagBits::eTransferSrc);
    if (m_swapChainCanCapture) createInfo.imageUsage |= vk::ImageUsageFlagBits::eTransferSrc;

    auto indices = findQueueFamilies(m_vkPhysicalDevice, m_vkSurface);

    std::array<uint32_t, 2> queueFamilyIndices = {
        indices.graphicsFamily.value(), indices.presentFamily.value()};

    if (indices.graphicsFamily != indices.presentFamily) {
        createInfo.setImageSharingMode(vk::SharingMode::eConcurrent);
        createInfo.setQueueFamilyIndices(queueFamilyIndices);
    } else {
        createInfo.imageSharingMode = vk::SharingMode::eExclusive;
    }
    createInfo.preTransform = swapChainSupport.capabilities.currentTransform;
    const auto alpha = swapChainSupport.capabilities.supportedCompositeAlpha;
    for (auto candidate : {vk::CompositeAlphaFlagBitsKHR::eOpaque,
                           vk::CompositeAlphaFlagBitsKHR::ePreMultiplied,
                           vk::CompositeAlphaFlagBitsKHR::ePostMultiplied,
                           vk::CompositeAlphaFlagBitsKHR::eInherit}) {
        if (alpha & candidate) {
            createInfo.compositeAlpha = candidate;
            break;
        }
    }
    createInfo.presentMode = presentMode;
    createInfo.clipped = VK_TRUE;

    m_vkSwapChain = m_vkDevice.createSwapchainKHR(createInfo);

    m_vkSwapChainImages = m_vkDevice.getSwapchainImagesKHR(m_vkSwapChain);

    m_vkSwapChainImageFormat = surfaceFormat.format;
    m_vkSwapChainExtent = extent;
    m_framebufferWidth = width;
    m_framebufferHeight = height;

    m_vkSwapChainImageViews.resize(m_vkSwapChainImages.size());

    for (size_t i = 0; i < m_vkSwapChainImages.size(); i++) {
        m_vkSwapChainImageViews[i] =
            createImageView(m_vkSwapChainImages[i], m_vkSwapChainImageFormat,
                            vk::ImageAspectFlagBits::eColor);
    }

    m_vkImagesInFlight.assign(m_vkSwapChainImages.size(), vk::Fence{});
    m_vkRenderFinishedSemaphores.resize(m_vkSwapChainImages.size());
    m_vkPresentFences.resize(m_vkSwapChainImages.size());
    m_presentPending.assign(m_vkSwapChainImages.size(), false);
    for (size_t image = 0; image < m_vkSwapChainImages.size(); ++image) {
        m_vkRenderFinishedSemaphores[image] = m_vkDevice.createSemaphore({});
        m_vkPresentFences[image] = m_vkDevice.createFence({});
    }
    ++m_swapChainGeneration;
    m_recreateSwapChain = false;
    if (m_fCreateSwapChainCB) CreateSwapChain();
}

void VulkanRHI::getDeviceQueues() {
    auto indices = findQueueFamilies(m_vkPhysicalDevice, m_vkSurface);

    m_vkGraphicsQueue = m_vkDevice.getQueue(indices.graphicsFamily.value(), 0);
    m_vkPresentQueue = m_vkDevice.getQueue(indices.presentFamily.value(), 0);
    m_vkTransferQueue = m_vkDevice.getQueue(indices.transferFamily.value(), 0);
    m_vkComputeQueue = m_vkGraphicsQueue;
}

uint32_t VulkanRHI::GetGraphicsQueueFamily() const {
    if (!m_vkPhysicalDevice) throw std::logic_error("Vulkan queue family requires an initialized device");
    return findQueueFamilies(m_vkPhysicalDevice, m_vkSurface).graphicsFamily.value();
}

vk::RenderPass VulkanRHI::createRenderPass() {
    vk::AttachmentDescription colorAttachment;
    colorAttachment.format = m_vkSwapChainImageFormat;
    colorAttachment.samples = m_vkMsaaSamples;
    colorAttachment.loadOp = vk::AttachmentLoadOp::eClear;
    colorAttachment.storeOp = vk::AttachmentStoreOp::eStore;
    colorAttachment.stencilLoadOp = vk::AttachmentLoadOp::eDontCare;
    colorAttachment.stencilStoreOp = vk::AttachmentStoreOp::eDontCare;
    colorAttachment.initialLayout = vk::ImageLayout::eUndefined;
    colorAttachment.finalLayout = m_vkMsaaSamples == vk::SampleCountFlagBits::e1
                                      ? vk::ImageLayout::ePresentSrcKHR
                                      : vk::ImageLayout::eColorAttachmentOptimal;

    vk::AttachmentReference colorAttachmentRef;
    colorAttachmentRef.attachment = 0;
    colorAttachmentRef.layout = vk::ImageLayout::eColorAttachmentOptimal;

    vk::AttachmentDescription depthAttachment;
    depthAttachment.format = findDepthFormat();
    depthAttachment.samples = m_vkMsaaSamples;
    depthAttachment.loadOp = vk::AttachmentLoadOp::eClear;
    depthAttachment.storeOp = vk::AttachmentStoreOp::eDontCare;
    depthAttachment.stencilLoadOp = vk::AttachmentLoadOp::eDontCare;
    depthAttachment.stencilStoreOp = vk::AttachmentStoreOp::eDontCare;
    depthAttachment.initialLayout = vk::ImageLayout::eUndefined;
    depthAttachment.finalLayout =
        vk::ImageLayout::eDepthStencilAttachmentOptimal;

    vk::AttachmentReference depthAttachmentRef;
    depthAttachmentRef.attachment = 1;
    depthAttachmentRef.layout = vk::ImageLayout::eDepthStencilAttachmentOptimal;

    vk::AttachmentDescription colorAttachmentResolve;
    colorAttachmentResolve.format = m_vkSwapChainImageFormat;
    colorAttachmentResolve.samples = vk::SampleCountFlagBits::e1;
    colorAttachmentResolve.loadOp = vk::AttachmentLoadOp::eDontCare;
    colorAttachmentResolve.storeOp = vk::AttachmentStoreOp::eStore;
    colorAttachmentResolve.stencilLoadOp = vk::AttachmentLoadOp::eDontCare;
    colorAttachmentResolve.stencilStoreOp = vk::AttachmentStoreOp::eDontCare;
    colorAttachmentResolve.initialLayout = vk::ImageLayout::eUndefined;
    colorAttachmentResolve.finalLayout = vk::ImageLayout::ePresentSrcKHR;

    vk::AttachmentReference colorAttachmentResolveRef;
    colorAttachmentResolveRef.attachment = 2;
    colorAttachmentResolveRef.layout = vk::ImageLayout::eColorAttachmentOptimal;

    vk::SubpassDescription subpass;
    subpass.pipelineBindPoint = vk::PipelineBindPoint::eGraphics;
    subpass.setColorAttachments(colorAttachmentRef);
    subpass.setPDepthStencilAttachment(&depthAttachmentRef);
    if (m_vkMsaaSamples != vk::SampleCountFlagBits::e1) {
        subpass.setPResolveAttachments(&colorAttachmentResolveRef);
    }

    vk::SubpassDependency dependency;
    dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
    dependency.dstSubpass = 0;
    dependency.srcStageMask =
        vk::PipelineStageFlagBits::eColorAttachmentOutput |
        vk::PipelineStageFlagBits::eEarlyFragmentTests |
        vk::PipelineStageFlagBits::eLateFragmentTests;
    dependency.srcAccessMask = vk::AccessFlagBits::eColorAttachmentWrite |
                               vk::AccessFlagBits::eDepthStencilAttachmentWrite;
    dependency.dstStageMask =
        vk::PipelineStageFlagBits::eColorAttachmentOutput |
        vk::PipelineStageFlagBits::eEarlyFragmentTests;
    dependency.dstAccessMask = vk::AccessFlagBits::eColorAttachmentWrite |
                               vk::AccessFlagBits::eDepthStencilAttachmentWrite;

    std::vector<vk::AttachmentDescription> attachments = {colorAttachment, depthAttachment};
    if (m_vkMsaaSamples != vk::SampleCountFlagBits::e1) {
        attachments.push_back(colorAttachmentResolve);
    }

    vk::RenderPassCreateInfo renderPassInfo(vk::RenderPassCreateFlags(),
                                            attachments, subpass, dependency);

    return m_vkDevice.createRenderPass(renderPassInfo);
}

vk::ShaderModule VulkanRHI::createShaderModule(const Buffer& code) {
    if (!m_vkDevice || !code.GetData() || code.GetDataSize() < 5 * sizeof(uint32_t) ||
        code.GetDataSize() % sizeof(uint32_t) != 0) {
        throw std::invalid_argument("Vulkan shader requires an initialized device and complete SPIR-V words");
    }
    std::vector<uint32_t> words(code.GetDataSize() / sizeof(uint32_t));
    std::memcpy(words.data(), code.GetData(), code.GetDataSize());
    if (words.front() != 0x07230203u) throw std::invalid_argument("Invalid Vulkan SPIR-V magic");
    vk::ShaderModuleCreateInfo createInfo;
    createInfo.codeSize = code.GetDataSize();
    createInfo.pCode = words.data();

    vk::ShaderModule shaderModule;
    shaderModule = m_vkDevice.createShaderModule(createInfo);

    return shaderModule;
}

void VulkanRHI::createGraphicsPipeline(const VulkanRHI::Shader *shaders, size_t shaderCount,
                                       const vk::VertexInputBindingDescription &bindingDescription, 
                                       const vk::VertexInputAttributeDescription *attributeDescriptions, size_t attributeCount,
                                       const vk::DescriptorSetLayout &descriptorSetLayout,
                                       const vk::RenderPass &renderPass,
                                       vk::PipelineLayout &pipelineLayout,
                                       vk::Pipeline &pipeline
                                       ) {
    std::vector<vk::PipelineShaderStageCreateInfo> shaderStages;

    for (size_t i = 0; i < shaderCount; i++) {
        vk::PipelineShaderStageCreateInfo shaderStageInfo;
        shaderStageInfo.stage = shaders[i].stage;
        shaderStageInfo.module = shaders[i].module;
        shaderStageInfo.pName = shaders[i].entry_point.c_str();

        shaderStages.push_back(shaderStageInfo);
    }

    // 顶点输入格式
    vk::PipelineVertexInputStateCreateInfo vertexInputInfo;

    vertexInputInfo.vertexBindingDescriptionCount = 1;
    vertexInputInfo.pVertexBindingDescriptions = &bindingDescription;
    vertexInputInfo.vertexAttributeDescriptionCount =
        static_cast<uint32_t>(attributeCount);
    vertexInputInfo.pVertexAttributeDescriptions = attributeDescriptions;

    // IA
    vk::PipelineInputAssemblyStateCreateInfo inputAssembly;
    inputAssembly.topology = vk::PrimitiveTopology::eTriangleList;
    inputAssembly.primitiveRestartEnable = VK_FALSE;

    // 视口和裁剪
    vk::Viewport viewport(0.0f, 0.0f, m_vkSwapChainExtent.width,
                          m_vkSwapChainExtent.height, 0.0f, 1.0f);

    vk::Rect2D scissor({0, 0}, m_vkSwapChainExtent);

    vk::PipelineViewportStateCreateInfo viewportState({}, viewport, scissor);

    // 光栅化器
    vk::PipelineRasterizationStateCreateInfo rasterizer;
    rasterizer.depthClampEnable = VK_FALSE;
    rasterizer.rasterizerDiscardEnable = VK_FALSE;
    rasterizer.polygonMode = vk::PolygonMode::eFill;
    rasterizer.lineWidth = 1.0f;
    rasterizer.cullMode = vk::CullModeFlagBits::eBack;
    rasterizer.frontFace = vk::FrontFace::eCounterClockwise;
    rasterizer.depthBiasEnable = VK_FALSE;
    rasterizer.depthBiasConstantFactor = 0.0f;
    rasterizer.depthBiasClamp = 0.0f;
    rasterizer.depthBiasSlopeFactor = 0.0f;

    // 多采样（Multisampling）
    vk::PipelineMultisampleStateCreateInfo multisampling;
    multisampling.rasterizationSamples = m_vkMsaaSamples;
    multisampling.sampleShadingEnable = m_bUseSampleShading;
    multisampling.minSampleShading = 0.2f;
    multisampling.pSampleMask = nullptr;
    multisampling.alphaToCoverageEnable = VK_FALSE;
    multisampling.alphaToOneEnable = VK_FALSE;

    // 深度以及蒙板测试
    vk::PipelineDepthStencilStateCreateInfo depthStencil;
    depthStencil.depthTestEnable = VK_TRUE;
    depthStencil.depthWriteEnable = VK_TRUE;
    depthStencil.depthCompareOp = vk::CompareOp::eLess;
    depthStencil.depthBoundsTestEnable = VK_FALSE;
    depthStencil.minDepthBounds = 0.0f;
    depthStencil.maxDepthBounds = 1.0f;
    depthStencil.stencilTestEnable = VK_FALSE;

    // 色彩混合
    vk::PipelineColorBlendAttachmentState colorBlendAttachment;
    colorBlendAttachment.colorWriteMask =
        vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
        vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA;
    colorBlendAttachment.blendEnable = VK_FALSE;
    colorBlendAttachment.srcColorBlendFactor = vk::BlendFactor::eOne;
    colorBlendAttachment.dstColorBlendFactor = vk::BlendFactor::eZero;
    colorBlendAttachment.colorBlendOp = vk::BlendOp::eAdd;
    colorBlendAttachment.srcAlphaBlendFactor = vk::BlendFactor::eOne;
    colorBlendAttachment.dstAlphaBlendFactor = vk::BlendFactor::eZero;
    colorBlendAttachment.alphaBlendOp = vk::BlendOp::eAdd;

    vk::PipelineColorBlendStateCreateInfo colorBlending;
    colorBlending.logicOpEnable = VK_FALSE;
    colorBlending.logicOp = vk::LogicOp::eCopy;
    colorBlending.setAttachments(colorBlendAttachment);
    colorBlending.setBlendConstants({0.0f, 0.0f, 0.0f, 0.0f});

    // 动态（间接）管线状态
    std::array<vk::DynamicState, 2> states = {vk::DynamicState::eViewport,
                                              vk::DynamicState::eLineWidth};

    vk::PipelineDynamicStateCreateInfo dynamicState({}, states);

    // 常量布局
    vk::PipelineLayoutCreateInfo pipelineLayoutInfo;
    pipelineLayoutInfo.setSetLayouts(descriptorSetLayout);

    pipelineLayout = m_vkDevice.createPipelineLayout(pipelineLayoutInfo);

    // 创建图形渲染管道
    vk::GraphicsPipelineCreateInfo pipelineInfo(
        vk::PipelineCreateFlags(), shaderStages, &vertexInputInfo,
        &inputAssembly, nullptr, &viewportState, &rasterizer, &multisampling,
        &depthStencil, &colorBlending, nullptr, pipelineLayout,
        renderPass);

    vk::Result result;
    std::tie(result, pipeline) =
        m_vkDevice.createGraphicsPipeline(nullptr, pipelineInfo);

    switch (result) {
        case vk::Result::eSuccess:
            break;
        case vk::Result::ePipelineCompileRequiredEXT:
            // something meaningfull here
            break;
        default:
            assert(false);  // should never happen
    }
}

void VulkanRHI::createFramebuffers(const vk::RenderPass &renderPass) {
    m_vkSwapChainFramebuffers.resize(m_vkSwapChainImageViews.size());

    for (size_t i = 0; i < m_vkSwapChainImageViews.size(); i++) {
        std::vector<vk::ImageView> attachments = {
            m_vkSwapChainImageViews[i], m_vkDepthImageView};
        if (m_vkMsaaSamples != vk::SampleCountFlagBits::e1) {
            attachments = {m_vkColorImageView, m_vkDepthImageView, m_vkSwapChainImageViews[i]};
        }

        vk::FramebufferCreateInfo framebufferInfo(
            {}, renderPass, attachments, m_vkSwapChainExtent.width,
            m_vkSwapChainExtent.height, 1);

        m_vkSwapChainFramebuffers[i] =
            m_vkDevice.createFramebuffer(framebufferInfo);
    }
}

void VulkanRHI::createCommandPool() {
    auto indices = findQueueFamilies(m_vkPhysicalDevice, m_vkSurface);

    vk::CommandPoolCreateInfo poolInfo(
        vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
        indices.graphicsFamily.value());

    m_vkCommandPool = m_vkDevice.createCommandPool(poolInfo);

    // create a secondary command pool for command buffers submits to transfer
    // queue family
    poolInfo.queueFamilyIndex = indices.transferFamily.value();

    m_vkCommandPoolTransfer = m_vkDevice.createCommandPool(poolInfo);
}

void VulkanRHI::createCommandBuffers() {
    m_vkCommandBuffers.resize(MAX_FRAMES_IN_FLIGHT);

    vk::CommandBufferAllocateInfo allocInfo(
        m_vkCommandPool, vk::CommandBufferLevel::ePrimary,
        static_cast<uint32_t>(m_vkCommandBuffers.size()));

    m_vkCommandBuffers = m_vkDevice.allocateCommandBuffers(allocInfo);
}

void VulkanRHI::recordCommandBuffer(const vk::RenderPass &renderPass,
                                    const vk::Pipeline &pipeline,
                                    const vk::PipelineLayout &pipelineLayout,
                                    const vk::Buffer &vertexBuffer,
                                    const vk::Buffer &indexBuffer,
                                    const vk::CommandBuffer& commandBuffer, 
                                    uint32_t indicesCount,
                                    uint32_t imageIndex) {
    std::array<vk::ClearValue, 2> clearValues;
    clearValues[0].color =
        vk::ClearColorValue(std::array<float, 4>({{0.2f, 0.2f, 0.2f, 0.2f}}));
    clearValues[1].depthStencil = vk::ClearDepthStencilValue(1.0f, 0);

    vk::RenderPassBeginInfo renderPassInfo(
        renderPass, m_vkSwapChainFramebuffers[imageIndex],
        vk::Rect2D(vk::Offset2D(0, 0), m_vkSwapChainExtent), clearValues);

    commandBuffer.beginRenderPass(renderPassInfo, vk::SubpassContents::eInline);

    commandBuffer.bindPipeline(vk::PipelineBindPoint::eGraphics,
                               pipeline);

    commandBuffer.bindVertexBuffers(0, vertexBuffer, vk::DeviceSize(0));

    commandBuffer.bindIndexBuffer(indexBuffer, 0, vk::IndexType::eUint32);

    commandBuffer.bindDescriptorSets(
        vk::PipelineBindPoint::eGraphics, pipelineLayout, 0,
        m_vkDescriptorSets[m_nCurrentFrame], nullptr);

    commandBuffer.drawIndexed(indicesCount, 1, 0, 0,
                              0);

    commandBuffer.endRenderPass();

}

void VulkanRHI::createSyncObjects() {
    m_vkImageAvailableSemaphores.resize(MAX_FRAMES_IN_FLIGHT);
    m_vkInFlightFences.resize(MAX_FRAMES_IN_FLIGHT);

    vk::SemaphoreCreateInfo semaphoreInfo;

    vk::FenceCreateInfo fenceInfo(vk::FenceCreateFlagBits::eSignaled);

    for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        m_vkImageAvailableSemaphores[i] =
            m_vkDevice.createSemaphore(semaphoreInfo);
        m_vkInFlightFences[i] = m_vkDevice.createFence(fenceInfo);
    }
}

bool VulkanRHI::BeginFrame() {
    if (m_frameActive || m_commands) throw std::logic_error("Vulkan commands are already recording");
    if (!m_vkDevice || !m_fQueryFramebufferSizeCB ||
        m_vkInFlightFences.size() != MAX_FRAMES_IN_FLIGHT) {
        throw std::logic_error("Vulkan frame resources are not initialized");
    }
    uint32_t width = 0, height = 0;
    m_fQueryFramebufferSizeCB(width, height);
    if (width == 0 || height == 0) return false;
    if (!m_vkSwapChain || m_recreateSwapChain ||
        width != m_framebufferWidth || height != m_framebufferHeight) {
        recreateSwapChain();
    }
    if (!m_vkSwapChain) return false;
    const auto fence = m_vkInFlightFences[m_nCurrentFrame];
    if (m_vkDevice.waitForFences(fence, VK_TRUE, UINT64_MAX) != vk::Result::eSuccess) {
        throw std::runtime_error("Vulkan frame fence wait failed");
    }
    const auto result = static_cast<vk::Result>(VULKAN_HPP_DEFAULT_DISPATCHER.vkAcquireNextImageKHR(
        m_vkDevice, m_vkSwapChain, UINT64_MAX,
        m_vkImageAvailableSemaphores[m_nCurrentFrame], VK_NULL_HANDLE, &m_currentImage));
    if (result == vk::Result::eErrorOutOfDateKHR) {
        m_recreateSwapChain = true;
        return false;
    }
    if (result != vk::Result::eSuccess && result != vk::Result::eSuboptimalKHR) {
        throw std::runtime_error("Vulkan image acquisition failed: " + vk::to_string(result));
    }
    m_recreateSwapChain = result == vk::Result::eSuboptimalKHR;
    m_frameActive = true;
    if (m_vkImagesInFlight[m_currentImage] &&
        m_vkDevice.waitForFences(m_vkImagesInFlight[m_currentImage], VK_TRUE,
                                 UINT64_MAX) != vk::Result::eSuccess) {
        throw std::runtime_error("Vulkan swapchain image fence wait failed");
    }
    auto command = m_vkCommandBuffers.at(m_nCurrentFrame);
    command.reset();
    command.begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    return true;
}

void VulkanRHI::AbortFrame() {
    if (!m_frameActive) return;
    const vk::PipelineStageFlags stage = vk::PipelineStageFlagBits::eAllCommands;
    vk::SubmitInfo drain;
    drain.setWaitSemaphores(m_vkImageAvailableSemaphores.at(m_nCurrentFrame));
    drain.setWaitDstStageMask(stage);
    const auto fence = m_vkDevice.createFenceUnique({});
    m_vkGraphicsQueue.submit(drain, *fence);
    if (m_vkDevice.waitForFences(*fence, VK_TRUE, UINT64_MAX) != vk::Result::eSuccess) {
        throw std::runtime_error("Vulkan abandoned acquisition drain failed");
    }
    m_vkCommandBuffers.at(m_nCurrentFrame).reset();
    for (auto& [state, layouts] : m_frameLayouts) state->layouts = std::move(layouts);
    m_frameLayouts.clear();
    m_frameActive = false;
    m_recreateSwapChain = true;
}

vk::Result VulkanRHI::PresentAndWait(vk::Queue queue, const VkPresentInfoKHR& present) {
    if (!m_vkDevice || !m_presentationFencesEnabled || !queue ||
        !present.swapchainCount || !present.pSwapchains || !present.pImageIndices || present.pNext) {
        throw std::invalid_argument("Vulkan scoped presentation requires maintenance support and an unextended present");
    }
#if defined(VK_KHR_swapchain_maintenance1) || defined(VK_EXT_swapchain_maintenance1)
    std::vector<vk::UniqueFence> fences;
    std::vector<VkFence> nativeFences;
    std::vector<vk::Fence> waits;
    for (uint32_t image = 0; image < present.swapchainCount; ++image) {
        fences.push_back(m_vkDevice.createFenceUnique({}));
        nativeFences.push_back(*fences.back());
        waits.push_back(*fences.back());
    }
    const PresentFenceInfo fenceInfo{presentFenceInfoType, nullptr, present.swapchainCount, nativeFences.data()};
    auto info = present;
    info.pNext = &fenceInfo;
    const auto result = static_cast<vk::Result>(VULKAN_HPP_DEFAULT_DISPATCHER.vkQueuePresentKHR(queue, &info));
    if (result == vk::Result::eSuccess || result == vk::Result::eSuboptimalKHR ||
        result == vk::Result::eErrorOutOfDateKHR || result == vk::Result::eErrorSurfaceLostKHR) {
        if (m_vkDevice.waitForFences(waits, VK_TRUE, UINT64_MAX) != vk::Result::eSuccess) {
            throw std::runtime_error("Vulkan secondary presentation retirement fence wait failed");
        }
    }
    return result;
#else
    throw std::runtime_error("Vulkan secondary presentation requires maintenance-aware SDK headers");
#endif
}

vk::CommandBuffer VulkanRHI::GetFrameCommandBuffer() const {
    if (!m_frameActive) throw std::logic_error("No Vulkan frame is recording");
    return m_vkCommandBuffers.at(m_nCurrentFrame);
}

vk::Framebuffer VulkanRHI::GetFrameFramebuffer() const {
    if (!m_frameActive) throw std::logic_error("No Vulkan frame is recording");
    return m_vkSwapChainFramebuffers.at(m_currentImage);
}

void VulkanRHI::EndFrame() {
    const auto command = GetFrameCommandBuffer();
    command.end();
    const auto fence = m_vkInFlightFences[m_nCurrentFrame];
    const auto finished = m_vkRenderFinishedSemaphores.at(m_currentImage);
    const vk::PipelineStageFlags waitStage = vk::PipelineStageFlagBits::eColorAttachmentOutput;
    const vk::SubmitInfo submit(m_vkImageAvailableSemaphores[m_nCurrentFrame],
                                waitStage, command, finished);
    // Reset only after acquisition and recording have succeeded.
    m_vkDevice.resetFences(fence);
    m_vkGraphicsQueue.submit(submit, fence);
    m_frameLayouts.clear();
    m_vkImagesInFlight[m_currentImage] = fence;
    m_frameActive = false;
    m_nCurrentFrame = (m_nCurrentFrame + 1) % MAX_FRAMES_IN_FLIGHT;
    const VkSemaphore semaphore = finished;
    const VkSwapchainKHR swapchain = m_vkSwapChain;
    const void* presentNext = nullptr;
#if defined(VK_KHR_swapchain_maintenance1) || defined(VK_EXT_swapchain_maintenance1)
    const auto fenceIndex = m_currentImage;
    const VkFence presentFence = m_vkPresentFences.at(fenceIndex);
    if (m_presentPending[fenceIndex] &&
        m_vkDevice.waitForFences(m_vkPresentFences[fenceIndex], VK_TRUE, UINT64_MAX) != vk::Result::eSuccess) {
        throw std::runtime_error("Vulkan presentation fence reuse wait failed");
    }
    m_presentPending[fenceIndex] = false;
    m_vkDevice.resetFences(m_vkPresentFences[fenceIndex]);
    const PresentFenceInfo fenceInfo{presentFenceInfoType, nullptr, 1, &presentFence};
    presentNext = &fenceInfo;
#endif
    const VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, presentNext,
                                  1, &semaphore, 1, &swapchain, &m_currentImage, nullptr};
    const auto result = static_cast<vk::Result>(VULKAN_HPP_DEFAULT_DISPATCHER.vkQueuePresentKHR(m_vkPresentQueue, &present));
    // WSI rejection still enqueues the presentation waits and fence.
    if (result == vk::Result::eSuccess || result == vk::Result::eSuboptimalKHR ||
        result == vk::Result::eErrorOutOfDateKHR || result == vk::Result::eErrorSurfaceLostKHR) {
        m_presentPending.at(m_currentImage) = true;
    }
    if (result == vk::Result::eErrorOutOfDateKHR || result == vk::Result::eSuboptimalKHR) {
        m_recreateSwapChain = true;
    } else if (result != vk::Result::eSuccess) {
        throw std::runtime_error("Vulkan presentation failed: " + vk::to_string(result));
    }
}

Image VulkanRHI::EndFrameWithCapture() {
    const auto command = GetFrameCommandBuffer();
    const auto format = m_vkSwapChainImageFormat;
    const bool bgra = format == vk::Format::eB8G8R8A8Unorm || format == vk::Format::eB8G8R8A8Srgb;
    if (!m_swapChainCanCapture || (!bgra &&
        format != vk::Format::eR8G8B8A8Unorm && format != vk::Format::eR8G8B8A8Srgb)) {
        throw std::runtime_error("Vulkan application capture requires a transfer-readable RGBA8/BGRA8 swapchain");
    }
    Image image;
    image.Width = m_vkSwapChainExtent.width;
    image.Height = m_vkSwapChainExtent.height;
    image.bitcount = 32;
    image.bitdepth = 8;
    image.pitch = size_t{image.Width} * 4;
    image.data_size = image.pitch * image.Height;
    image.pixel_format = PIXEL_FORMAT::RGBA8;
    image.data = new uint8_t[image.data_size];
    BufferAllocation staging(m_vkDevice);
    createBuffer(image.data_size, vk::BufferUsageFlagBits::eTransferDst,
        vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
        staging.buffer, staging.memory);
    const auto swapImage = m_vkSwapChainImages.at(m_currentImage);
    const vk::ImageSubresourceRange range(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1);
    command.pipelineBarrier(vk::PipelineStageFlagBits::eColorAttachmentOutput, vk::PipelineStageFlagBits::eTransfer,
        {}, {}, {}, vk::ImageMemoryBarrier(vk::AccessFlagBits::eColorAttachmentWrite, vk::AccessFlagBits::eTransferRead,
            vk::ImageLayout::ePresentSrcKHR, vk::ImageLayout::eTransferSrcOptimal,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, swapImage, range));
    command.copyImageToBuffer(swapImage, vk::ImageLayout::eTransferSrcOptimal, staging.buffer,
        vk::BufferImageCopy(0, 0, 0, {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
            {0, 0, 0}, {image.Width, image.Height, 1}));
    command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost, {},
        vk::MemoryBarrier(vk::AccessFlagBits::eTransferWrite, vk::AccessFlagBits::eHostRead), {}, {});
    command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eBottomOfPipe,
        {}, {}, {}, vk::ImageMemoryBarrier(vk::AccessFlagBits::eTransferRead, {},
            vk::ImageLayout::eTransferSrcOptimal, vk::ImageLayout::ePresentSrcKHR,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, swapImage, range));
    try {
        EndFrame();
        WaitGPU();
    } catch (...) {
        AbortFrame();
        WaitGPU();
        throw;
    }
    const auto mapped = m_vkDevice.mapMemory(staging.memory, 0, image.data_size);
    std::memcpy(image.data, mapped, image.data_size);
    m_vkDevice.unmapMemory(staging.memory);
    if (bgra) {
        for (size_t pixel = 0; pixel < image.data_size; pixel += 4) {
            std::swap(image.data[pixel], image.data[pixel + 2]);
        }
    }
    return image;
}

void VulkanRHI::drawFrame(const vk::RenderPass &renderPass,
                          const vk::Pipeline &pipeline,
                          const vk::PipelineLayout &pipelineLayout,
                          const vk::Buffer &vertexBuffer,
                          const vk::Buffer &indexBuffer,
                          uint32_t indicesCount) {
    if (!BeginFrame()) return;
    recordCommandBuffer(renderPass, pipeline, pipelineLayout, vertexBuffer,
                         indexBuffer, GetFrameCommandBuffer(), indicesCount, m_currentImage);
    EndFrame();
}

void VulkanRHI::cleanupSwapChain() {
    for (auto framebuffer : m_vkSwapChainFramebuffers) {
        m_vkDevice.destroyFramebuffer(framebuffer);
    }
    m_vkSwapChainFramebuffers.clear();
    if (m_swapChainResourcesCreated && m_fDestroySwapChainCB) {
        m_fDestroySwapChainCB();
    }
    m_swapChainResourcesCreated = false;

    m_vkDevice.destroyImageView(m_vkColorImageView);
    m_vkDevice.destroyImage(m_vkColorImage);
    m_vkDevice.freeMemory(m_vkColorImageMemory);

    m_vkDevice.destroyImageView(m_vkDepthImageView);
    m_vkDevice.destroyImage(m_vkDepthImage);
    m_vkDevice.freeMemory(m_vkDepthImageMemory);

    m_vkColorImageView = nullptr;
    m_vkColorImage = nullptr;
    m_vkColorImageMemory = nullptr;
    m_vkDepthImageView = nullptr;
    m_vkDepthImage = nullptr;
    m_vkDepthImageMemory = nullptr;

    for (auto& imageView : m_vkSwapChainImageViews) {
        m_vkDevice.destroyImageView(imageView);
    }
    m_vkSwapChainImageViews.clear();

    if (m_vkSwapChain) m_vkDevice.destroySwapchainKHR(m_vkSwapChain);
    m_vkSwapChain = nullptr;
    m_vkSwapChainImages.clear();
    m_vkImagesInFlight.clear();
    for (auto semaphore : m_vkRenderFinishedSemaphores) {
        m_vkDevice.destroySemaphore(semaphore);
    }
    m_vkRenderFinishedSemaphores.clear();
    for (auto fence : m_vkPresentFences) m_vkDevice.destroyFence(fence);
    m_vkPresentFences.clear();
    m_presentPending.clear();
}

void VulkanRHI::recreateSwapChain(const vk::RenderPass&) {
    uint32_t width = 0, height = 0;
    if (!m_fQueryFramebufferSizeCB) throw std::logic_error("Missing Vulkan framebuffer size callback");
    m_fQueryFramebufferSizeCB(width, height);
    if (width == 0 || height == 0) return;
    WaitGPU();
    cleanupSwapChain();
    createSwapChain();
}

uint32_t VulkanRHI::findMemoryType(uint32_t typeFilter,
                                   vk::MemoryPropertyFlags properties) {
    vk::PhysicalDeviceMemoryProperties memProperties =
        m_vkPhysicalDevice.getMemoryProperties();

    for (uint32_t i = 0; i < memProperties.memoryTypeCount; i++) {
        if ((typeFilter & (1 << i)) &&
            ((memProperties.memoryTypes[i].propertyFlags & properties) ==
             properties)) {
            return i;
        }
    }

    throw std::runtime_error("failed to find suitable memory type!");
}

void VulkanRHI::createBuffer(vk::DeviceSize size, vk::BufferUsageFlags usage,
                             vk::MemoryPropertyFlags properties,
                             vk::Buffer& buffer,
                             vk::DeviceMemory& bufferMemory) {
    if (size == 0 || buffer || bufferMemory) {
        throw std::invalid_argument("Vulkan buffer requires a nonzero size and empty output handles");
    }
    if (!m_vkDevice) throw std::logic_error("Vulkan buffer creation requires a device");
    BufferAllocation allocation(m_vkDevice);
    vk::BufferCreateInfo bufferInfo({}, size, usage);
    allocation.buffer = m_vkDevice.createBuffer(bufferInfo);

    vk::MemoryRequirements memRequirements;
    memRequirements = m_vkDevice.getBufferMemoryRequirements(allocation.buffer);

    vk::MemoryAllocateInfo allocInfo;
    allocInfo.allocationSize = memRequirements.size;
    allocInfo.memoryTypeIndex =
        findMemoryType(memRequirements.memoryTypeBits, properties);

    allocation.memory = m_vkDevice.allocateMemory(allocInfo);
    m_vkDevice.bindBufferMemory(allocation.buffer, allocation.memory, 0);
    buffer = allocation.buffer;
    bufferMemory = allocation.memory;
    allocation.Release();
}

void VulkanRHI::createVertexBuffer(const void *buffer, vk::DeviceSize bufferSize, VulkanRHI::VertexBuffer &vertexBuffer) {
    if (!buffer || bufferSize == 0 || bufferSize > (std::numeric_limits<size_t>::max)() ||
        vertexBuffer.buffer || vertexBuffer.heap) {
        throw std::invalid_argument("Vulkan vertices require valid data, size, and empty output");
    }
    BufferAllocation staging(m_vkDevice);
    createBuffer(bufferSize, vk::BufferUsageFlagBits::eTransferSrc,
                 vk::MemoryPropertyFlagBits::eHostVisible |
                     vk::MemoryPropertyFlagBits::eHostCoherent,
                 staging.buffer, staging.memory);

    // 上传数据
    void* data;
    data = m_vkDevice.mapMemory(staging.memory, 0, bufferSize);
    memcpy(data, buffer, static_cast<size_t>(bufferSize));
    m_vkDevice.unmapMemory(staging.memory);

    // 创建设备专有缓冲区
    BufferAllocation destination(m_vkDevice);
    createBuffer(bufferSize,
                 vk::BufferUsageFlagBits::eTransferDst |
                     vk::BufferUsageFlagBits::eTransferSrc |
                     vk::BufferUsageFlagBits::eVertexBuffer,
                 vk::MemoryPropertyFlagBits::eDeviceLocal, destination.buffer,
                 destination.memory);
    copyBuffer(staging.buffer, destination.buffer, bufferSize);
    vertexBuffer.buffer = destination.buffer;
    vertexBuffer.heap = destination.memory;
    destination.Release();
}

void VulkanRHI::createDynamicVertexBuffer(vk::DeviceSize bufferSize,
                                          VulkanRHI::VertexBuffer& vertexBuffer) {
    if (!bufferSize || vertexBuffer.buffer || vertexBuffer.heap) {
        throw std::invalid_argument("Vulkan dynamic vertices require a size and empty output");
    }
    BufferAllocation allocation(m_vkDevice);
    createBuffer(bufferSize, vk::BufferUsageFlagBits::eVertexBuffer,
                 vk::MemoryPropertyFlagBits::eHostVisible |
                     vk::MemoryPropertyFlagBits::eHostCoherent,
                 allocation.buffer, allocation.memory);
    vertexBuffer.buffer = allocation.buffer;
    vertexBuffer.heap = allocation.memory;
    allocation.Release();
}

void VulkanRHI::createIndexBuffer(const void *buffer, vk::DeviceSize bufferSize, VulkanRHI::IndexBuffer &indexBuffer) {
    if (!buffer || bufferSize == 0 || bufferSize > (std::numeric_limits<size_t>::max)() ||
        indexBuffer.buffer || indexBuffer.heap) {
        throw std::invalid_argument("Vulkan indices require valid data, size, and empty output");
    }
    BufferAllocation staging(m_vkDevice);
    createBuffer(bufferSize, vk::BufferUsageFlagBits::eTransferSrc,
                 vk::MemoryPropertyFlagBits::eHostVisible |
                     vk::MemoryPropertyFlagBits::eHostCoherent,
                 staging.buffer, staging.memory);

    // 上传数据
    void* data;
    data = m_vkDevice.mapMemory(staging.memory, 0, bufferSize);
    memcpy(data, buffer, static_cast<size_t>(bufferSize));
    m_vkDevice.unmapMemory(staging.memory);

    // 创建设备专有缓冲区
    BufferAllocation destination(m_vkDevice);
    createBuffer(bufferSize,
                 vk::BufferUsageFlagBits::eTransferDst |
                     vk::BufferUsageFlagBits::eTransferSrc |
                     vk::BufferUsageFlagBits::eIndexBuffer,
                 vk::MemoryPropertyFlagBits::eDeviceLocal, destination.buffer,
                 destination.memory);
    copyBuffer(staging.buffer, destination.buffer, bufferSize);
    indexBuffer.buffer = destination.buffer;
    indexBuffer.heap = destination.memory;
    destination.Release();
}

void VulkanRHI::copyBuffer(vk::Buffer srcBuffer, vk::Buffer dstBuffer,
                           vk::DeviceSize size) {
    auto commandBuffer = beginSingleTimeCommands();

    vk::BufferCopy copyRegion(0, 0, size);
    commandBuffer.copyBuffer(srcBuffer, dstBuffer, copyRegion);
    const vk::MemoryBarrier barrier(vk::AccessFlagBits::eTransferWrite,
                                    vk::AccessFlagBits::eMemoryRead);
    commandBuffer.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
                                   vk::PipelineStageFlagBits::eAllCommands,
                                   {}, barrier, {}, {});

    endSingleTimeCommands(commandBuffer);
}

void VulkanRHI::copyBufferToImage(vk::Buffer srcBuffer, vk::Image image,
                                  uint32_t width, uint32_t height) {
    auto commandBuffer = beginSingleTimeCommands();

    vk::BufferImageCopy region;
    region.bufferOffset = 0;
    region.bufferRowLength = 0;
    region.bufferImageHeight = 0;

    region.imageSubresource.aspectMask = vk::ImageAspectFlagBits::eColor;
    region.imageSubresource.mipLevel = 0;
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount = 1;

    region.imageOffset = vk::Offset3D(0, 0, 0);
    region.imageExtent = vk::Extent3D(width, height, 1);

    commandBuffer.copyBufferToImage(
        srcBuffer, image, vk::ImageLayout::eTransferDstOptimal, region);

    endSingleTimeCommands(commandBuffer);
}

vk::DescriptorSetLayout VulkanRHI::createDescriptorSetLayout() {
    vk::DescriptorSetLayoutBinding uboLayoutBinding;
    uboLayoutBinding.binding = 0;
    uboLayoutBinding.descriptorType = vk::DescriptorType::eUniformBuffer;
    uboLayoutBinding.descriptorCount = 1;
    uboLayoutBinding.stageFlags = vk::ShaderStageFlagBits::eVertex;
    uboLayoutBinding.pImmutableSamplers = nullptr;

    vk::DescriptorSetLayoutBinding samplerLayoutBinding;
    samplerLayoutBinding.binding = 1;
    samplerLayoutBinding.descriptorType =
        vk::DescriptorType::eCombinedImageSampler;
    samplerLayoutBinding.descriptorCount = 1;
    samplerLayoutBinding.stageFlags = vk::ShaderStageFlagBits::eFragment;
    samplerLayoutBinding.pImmutableSamplers = nullptr;

    std::array<vk::DescriptorSetLayoutBinding, 2> bindings = {
        uboLayoutBinding, samplerLayoutBinding};

    vk::DescriptorSetLayoutCreateInfo layoutInfo({}, bindings);

    return m_vkDevice.createDescriptorSetLayout(layoutInfo);
}

void VulkanRHI::createUniformBuffers(std::vector<VulkanRHI::UniformBuffer> &uniformBuffers, vk::DeviceSize bufferSize) {
    if (!m_vkDevice) throw std::logic_error("Uniform allocation requires a Vulkan device");
    if (!uniformBuffers.empty() || bufferSize > (std::numeric_limits<size_t>::max)()) {
        throw std::invalid_argument("Uniform output is not empty or its allocation size is invalid");
    }
    const auto stride = GetUniformBufferStride(bufferSize);
    std::vector<std::unique_ptr<BufferAllocation>> allocations;
    allocations.reserve(MAX_FRAMES_IN_FLIGHT);
    for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        auto allocation = std::make_unique<BufferAllocation>(m_vkDevice);
        createBuffer(stride, vk::BufferUsageFlagBits::eUniformBuffer |
                                vk::BufferUsageFlagBits::eTransferSrc,
                     vk::MemoryPropertyFlagBits::eHostVisible |
                         vk::MemoryPropertyFlagBits::eHostCoherent,
                     allocation->buffer, allocation->memory);
        allocations.push_back(std::move(allocation));
    }
    std::vector<UniformBuffer> result(MAX_FRAMES_IN_FLIGHT);
    for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        result[i].buffer = allocations[i]->buffer;
        result[i].heap = allocations[i]->memory;
        result[i].size = static_cast<size_t>(bufferSize);
        allocations[i]->Release();
    }
    uniformBuffers = std::move(result);
}

void VulkanRHI::UpdateUniformBuffer(const std::vector<VulkanRHI::UniformBuffer> &uniformBuffers,
                                   const void *ubo, size_t uboSize, size_t offset) {
    if (!m_vkDevice) throw std::logic_error("Uniform updates require a Vulkan device");
    if (!ubo || uboSize == 0 || uniformBuffers.size() != MAX_FRAMES_IN_FLIGHT ||
        !uniformBuffers[m_nCurrentFrame].buffer || !uniformBuffers[m_nCurrentFrame].heap ||
        offset > uniformBuffers[m_nCurrentFrame].size ||
        uboSize > uniformBuffers[m_nCurrentFrame].size - offset ||
        offset % m_vkPhysicalDevice.getProperties().limits.minUniformBufferOffsetAlignment != 0) {
        throw std::invalid_argument("Invalid Vulkan uniform upload");
    }
    if (m_vkDevice.waitForFences(m_vkInFlightFences.at(m_nCurrentFrame), VK_TRUE,
                                 UINT64_MAX) != vk::Result::eSuccess) {
        throw std::runtime_error("Vulkan uniform upload fence wait failed");
    }

    UpdateUniformBuffer(uniformBuffers[m_nCurrentFrame], ubo, uboSize, offset);
}

void VulkanRHI::UpdateUniformBuffer(const UniformBuffer& buffer, const void* data,
                                  size_t size, size_t offset) {
    if (!m_vkDevice || !buffer.buffer || !buffer.heap || !data || !size ||
        offset > buffer.size || size > buffer.size - offset ||
        offset % m_vkPhysicalDevice.getProperties().limits.minUniformBufferOffsetAlignment) {
        throw std::invalid_argument("Invalid Vulkan uniform slice upload");
    }
    auto* mapped = static_cast<uint8_t*>(m_vkDevice.mapMemory(buffer.heap, 0, buffer.size));
    std::memcpy(mapped + offset, data, size);
    m_vkDevice.unmapMemory(buffer.heap);
}

void VulkanRHI::createDescriptorPool() {
    std::array<vk::DescriptorPoolSize, 2> poolSize;
    poolSize[0].type = vk::DescriptorType::eUniformBuffer;
    poolSize[0].descriptorCount = static_cast<uint32_t>(MAX_FRAMES_IN_FLIGHT);
    poolSize[1].type = vk::DescriptorType::eCombinedImageSampler;
    poolSize[1].descriptorCount = static_cast<uint32_t>(MAX_FRAMES_IN_FLIGHT);

    vk::DescriptorPoolCreateInfo poolInfo(
        {}, static_cast<uint32_t>(MAX_FRAMES_IN_FLIGHT), poolSize);

    m_vkDescriptorPool = m_vkDevice.createDescriptorPool(poolInfo);
}

void VulkanRHI::createDescriptorSets(const vk::DescriptorSetLayout &descriptorSetLayout, 
                                     const std::vector<VulkanRHI::UniformBuffer> &uniformBuffers,
                                     const std::vector<VulkanRHI::Texture> &textures,
                                     const  vk::Sampler &textureSampler) {
    if (!m_vkDevice || !m_vkDescriptorPool) {
        throw std::logic_error("Legacy Vulkan descriptors require a device and pool");
    }
    if (!descriptorSetLayout || !textureSampler || textures.empty() ||
        !textures.front().descriptor || uniformBuffers.size() != MAX_FRAMES_IN_FLIGHT) {
        throw std::invalid_argument("Incomplete legacy Vulkan descriptor resources");
    }
    for (const auto& uniform : uniformBuffers) {
        if (!uniform.buffer || uniform.size == 0 ||
            uniform.size > m_vkPhysicalDevice.getProperties().limits.maxUniformBufferRange) {
            throw std::invalid_argument("Legacy Vulkan descriptors require a valid uniform block range");
        }
    }
    std::vector<vk::DescriptorSetLayout> layouts(MAX_FRAMES_IN_FLIGHT,
                                                 descriptorSetLayout);
    vk::DescriptorSetAllocateInfo allocInfo;
    allocInfo.descriptorPool = m_vkDescriptorPool;
    allocInfo.setSetLayouts(layouts);

    m_vkDescriptorSets.resize(MAX_FRAMES_IN_FLIGHT);
    m_vkDescriptorSets = m_vkDevice.allocateDescriptorSets(allocInfo);

    for (size_t i = 0; i < MAX_FRAMES_IN_FLIGHT; i++) {
        vk::DescriptorBufferInfo bufferInfo(uniformBuffers[i].buffer, 0,
                                            uniformBuffers[i].size);

        vk::DescriptorImageInfo imageInfo(
            textureSampler, textures[0].descriptor,
            vk::ImageLayout::eShaderReadOnlyOptimal);

        std::array<vk::WriteDescriptorSet, 2> descriptorWrites;
        descriptorWrites[0].dstSet = m_vkDescriptorSets[i];
        descriptorWrites[0].dstBinding = 0;
        descriptorWrites[0].dstArrayElement = 0;
        descriptorWrites[0].descriptorType = vk::DescriptorType::eUniformBuffer;
        descriptorWrites[0].descriptorCount = 1;
        descriptorWrites[0].pBufferInfo = &bufferInfo;

        descriptorWrites[1].dstSet = m_vkDescriptorSets[i];
        descriptorWrites[1].dstBinding = 1;
        descriptorWrites[1].dstArrayElement = 0;
        descriptorWrites[1].descriptorType =
            vk::DescriptorType::eCombinedImageSampler;
        descriptorWrites[1].descriptorCount = 1;
        descriptorWrites[1].pImageInfo = &imageInfo;

        m_vkDevice.updateDescriptorSets(descriptorWrites, nullptr);
    }
}

void VulkanRHI::getTextureFormat(const Image& img,
                                 vk::Format& internal_format) {
    if (img.compressed) {
        switch (img.compress_format) {
            case COMPRESSED_FORMAT::BC1:
                internal_format = vk::Format::eBc1RgbUnormBlock;
                break;
            case COMPRESSED_FORMAT::BC1A:
                internal_format = vk::Format::eBc1RgbaUnormBlock;
                break;
            case COMPRESSED_FORMAT::BC2:
                internal_format = vk::Format::eBc2UnormBlock;
                break;
            case COMPRESSED_FORMAT::BC3:
                internal_format = vk::Format::eBc3UnormBlock;
                break;
            case COMPRESSED_FORMAT::BC4:
                internal_format = (img.is_signed) ? vk::Format::eBc4SnormBlock
                                                  : vk::Format::eBc4UnormBlock;
                break;
            case COMPRESSED_FORMAT::BC5:
                internal_format = (img.is_signed) ? vk::Format::eBc5SnormBlock
                                                  : vk::Format::eBc5UnormBlock;
                break;
            case COMPRESSED_FORMAT::BC6H:
                internal_format = (img.is_signed)
                                      ? vk::Format::eBc6HSfloatBlock
                                      : vk::Format::eBc6HUfloatBlock;
                break;
            case COMPRESSED_FORMAT::BC7:
                internal_format = vk::Format::eBc7UnormBlock;
                break;
            case COMPRESSED_FORMAT::ASTC_4x4:
                internal_format = vk::Format::eAstc4x4SrgbBlock;
                break;
            case COMPRESSED_FORMAT::ASTC_5x4:
                internal_format = vk::Format::eAstc5x4SrgbBlock;
                break;
            case COMPRESSED_FORMAT::ASTC_5x5:
                internal_format = vk::Format::eAstc5x5SrgbBlock;
                break;
            case COMPRESSED_FORMAT::ASTC_6x5:
                internal_format = vk::Format::eAstc6x5SrgbBlock;
                break;
            case COMPRESSED_FORMAT::ASTC_6x6:
                internal_format = vk::Format::eAstc6x6SrgbBlock;
                break;
            case COMPRESSED_FORMAT::ASTC_8x5:
                internal_format = vk::Format::eAstc8x5SrgbBlock;
                break;
            case COMPRESSED_FORMAT::ASTC_8x6:
                internal_format = vk::Format::eAstc8x6SrgbBlock;
                break;
            case COMPRESSED_FORMAT::ASTC_8x8:
                internal_format = vk::Format::eAstc8x8SrgbBlock;
                break;
            case COMPRESSED_FORMAT::ASTC_10x5:
                internal_format = vk::Format::eAstc10x5SrgbBlock;
                break;
            case COMPRESSED_FORMAT::ASTC_10x6:
                internal_format = vk::Format::eAstc10x6SrgbBlock;
                break;
            case COMPRESSED_FORMAT::ASTC_10x8:
                internal_format = vk::Format::eAstc10x8SrgbBlock;
                break;
            case COMPRESSED_FORMAT::ASTC_10x10:
                internal_format = vk::Format::eAstc10x10SrgbBlock;
                break;
            case COMPRESSED_FORMAT::ASTC_12x10:
                internal_format = vk::Format::eAstc12x10SrgbBlock;
                break;
            case COMPRESSED_FORMAT::ASTC_12x12:
                internal_format = vk::Format::eAstc12x12SrgbBlock;
                break;
#if 0
            case COMPRESSED_FORMAT::ASTC_3x3x3:
                internal_format = vk::Format::eAstc3x3x3SrgbBlock;
                break;
            case COMPRESSED_FORMAT::ASTC_4x3x3:
                internal_format = vk::Format::eAstc4x3x3SrgbBlock;
                break;
            case COMPRESSED_FORMAT::ASTC_4x4x3:
                internal_format = vk::Format::eAstc4x4x3SrgbBlock;
                break;
            case COMPRESSED_FORMAT::ASTC_4x4x4:
                internal_format = vk::Format::eAstc4x4x4SrgbBlock;
                break;
            case COMPRESSED_FORMAT::ASTC_5x4x4:
                internal_format = vk::Format::eAstc5x4x4SrgbBlock;
                break;
            case COMPRESSED_FORMAT::ASTC_5x5x4:
                internal_format = vk::Format::eAstc5x5x4SrgbBlock;
                break;
            case COMPRESSED_FORMAT::ASTC_5x5x5:
                internal_format = vk::Format::eAstc5x5x5SrgbBlock;
                break;
            case COMPRESSED_FORMAT::ASTC_6x5x5:
                internal_format = vk::Format::eAstc6x5x5SrgbBlock;
                break;
            case COMPRESSED_FORMAT::ASTC_6x6x5:
                internal_format = vk::Format::eAstc6x6x5SrgbBlock;
                break;
            case COMPRESSED_FORMAT::ASTC_6x6x6:
                internal_format = vk::Format::eAstc6x6x6SrgbBlock;
                break;
#endif
            default:
                throw std::invalid_argument("Unsupported Vulkan compressed image format");
        }
    } else {
        switch (img.pixel_format) {
            case PIXEL_FORMAT::R8:
                internal_format = img.is_signed ? vk::Format::eR8Snorm : vk::Format::eR8Unorm; return;
            case PIXEL_FORMAT::RG8:
                internal_format = img.is_signed ? vk::Format::eR8G8Snorm : vk::Format::eR8G8Unorm; return;
            case PIXEL_FORMAT::RGB8:
            case PIXEL_FORMAT::RGBA8:
                internal_format = img.is_signed ? vk::Format::eR8G8B8A8Snorm : vk::Format::eR8G8B8A8Unorm; return;
            case PIXEL_FORMAT::R16:
                internal_format = img.is_float ? vk::Format::eR16Sfloat :
                    (img.is_signed ? vk::Format::eR16Snorm : vk::Format::eR16Unorm); return;
            case PIXEL_FORMAT::RG16:
                internal_format = img.is_float ? vk::Format::eR16G16Sfloat :
                    (img.is_signed ? vk::Format::eR16G16Snorm : vk::Format::eR16G16Unorm); return;
            case PIXEL_FORMAT::RGB16:
            case PIXEL_FORMAT::RGBA16:
                internal_format = img.is_float ? vk::Format::eR16G16B16A16Sfloat :
                    (img.is_signed ? vk::Format::eR16G16B16A16Snorm : vk::Format::eR16G16B16A16Unorm); return;
            case PIXEL_FORMAT::R32:
                internal_format = img.is_float ? vk::Format::eR32Sfloat :
                    (img.is_signed ? vk::Format::eR32Sint : vk::Format::eR32Uint); return;
            case PIXEL_FORMAT::RG32:
                internal_format = img.is_float ? vk::Format::eR32G32Sfloat :
                    (img.is_signed ? vk::Format::eR32G32Sint : vk::Format::eR32G32Uint); return;
            case PIXEL_FORMAT::RGB32:
            case PIXEL_FORMAT::RGBA32:
                internal_format = img.is_float ? vk::Format::eR32G32B32A32Sfloat :
                    (img.is_signed ? vk::Format::eR32G32B32A32Sint : vk::Format::eR32G32B32A32Uint); return;
            case PIXEL_FORMAT::R10G10B10A2: internal_format = vk::Format::eA2B10G10R10UnormPack32; return;
            case PIXEL_FORMAT::R5G6B5: internal_format = vk::Format::eR5G6B5UnormPack16; return;
            case PIXEL_FORMAT::D32: internal_format = vk::Format::eD32Sfloat; return;
            case PIXEL_FORMAT::D24R8:
                throw std::invalid_argument("Packed Vulkan depth/stencil upload requires separate aspects");
            case PIXEL_FORMAT::UNKNOWN: break;
        }
        if (img.bitcount == 8) {
            internal_format = vk::Format::eR8Unorm;
        } else if (img.bitcount == 16) {
            internal_format = vk::Format::eR16Unorm;
        } else if (img.bitcount == 24) {
            internal_format = vk::Format::eR8G8B8A8Unorm;
        } else if (img.bitcount == 32) {
            internal_format = vk::Format::eR8G8B8A8Unorm;
        } else if (img.bitcount == 64) {
            if (img.is_float) {
                internal_format = vk::Format::eR16G16B16A16Sfloat;
            } else {
                internal_format = vk::Format::eR16G16B16A16Snorm;
            }
        } else if (img.bitcount == 128) {
            if (img.is_float) {
                internal_format = vk::Format::eR32G32B32A32Sfloat;
            } else {
                internal_format = vk::Format::eR32G32B32A32Sint;
            }
        } else {
            throw std::invalid_argument("Unsupported Vulkan image bit count");
        }
    }
}

void VulkanRHI::createImage(
    Image& image, vk::ImageTiling tiling, vk::ImageUsageFlags usage,
    vk::SharingMode sharing_mode, vk::MemoryPropertyFlags properties,
    vk::Image& vk_image, vk::DeviceMemory& vk_image_memory,
    uint32_t queueFamilyIndexCount, uint32_t* queueFamilyIndices) {
    if (!image.data) {
        throw std::runtime_error("faild to load texture image!");
    }

    vk::Format format;
    getTextureFormat(image, format);
    createImage(image.Width, image.Height, vk::SampleCountFlagBits::e1, format,
                tiling, usage, sharing_mode, properties, vk_image,
                vk_image_memory, queueFamilyIndexCount, queueFamilyIndices);
}

void VulkanRHI::createImage(
    uint32_t width, uint32_t height, vk::SampleCountFlagBits numSamples,
    vk::Format format, vk::ImageTiling tiling, vk::ImageUsageFlags usage,
    vk::SharingMode sharing_mode, vk::MemoryPropertyFlags properties,
    vk::Image& vk_image, vk::DeviceMemory& vk_image_memory,
    uint32_t queueFamilyIndexCount, uint32_t* queueFamilyIndices) {
    vk::ImageCreateInfo imageInfo;
    imageInfo.imageType = vk::ImageType::e2D;
    imageInfo.extent.width = width;
    imageInfo.extent.height = height;
    imageInfo.extent.depth = 1;
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;

    imageInfo.format = format;
    imageInfo.tiling = tiling;
    imageInfo.initialLayout = vk::ImageLayout::eUndefined;
    imageInfo.usage = usage;
    imageInfo.sharingMode = sharing_mode;
    if (queueFamilyIndexCount > 0) {
        imageInfo.queueFamilyIndexCount = queueFamilyIndexCount;
        imageInfo.pQueueFamilyIndices = queueFamilyIndices;
    }
    imageInfo.samples = numSamples;

    vk_image = m_vkDevice.createImage(imageInfo);

    vk::MemoryRequirements memRequirements =
        m_vkDevice.getImageMemoryRequirements(vk_image);

    vk::MemoryAllocateInfo allocInfo;
    allocInfo.allocationSize = memRequirements.size;
    allocInfo.memoryTypeIndex =
        findMemoryType(memRequirements.memoryTypeBits, properties);

    vk_image_memory = m_vkDevice.allocateMemory(allocInfo);

    m_vkDevice.bindImageMemory(vk_image, vk_image_memory, 0);
}

vk::ImageView VulkanRHI::createImageView(vk::Image image, vk::Format format,
                                         vk::ImageAspectFlags aspectFlags) {
    vk::ImageViewCreateInfo viewInfo;
    viewInfo.image = image;
    viewInfo.viewType = vk::ImageViewType::e2D;
    viewInfo.format = format;
    viewInfo.subresourceRange.aspectMask = aspectFlags;
    viewInfo.subresourceRange.baseMipLevel = 0;
    viewInfo.subresourceRange.levelCount = 1;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = 1;

    vk::ImageView imageView;
    imageView = m_vkDevice.createImageView(viewInfo);

    return imageView;
}

vk::Sampler VulkanRHI::createTextureSampler() {
    if (!m_vkDevice) throw std::logic_error("Sampler creation requires a Vulkan device");
    vk::SamplerCreateInfo samplerInfo;
    samplerInfo.magFilter = vk::Filter::eLinear;
    samplerInfo.minFilter = vk::Filter::eLinear;
    samplerInfo.addressModeU = vk::SamplerAddressMode::eRepeat;
    samplerInfo.addressModeV = vk::SamplerAddressMode::eRepeat;
    samplerInfo.addressModeW = vk::SamplerAddressMode::eRepeat;
    samplerInfo.anisotropyEnable = m_vkPhysicalDevice.getFeatures().samplerAnisotropy;

    vk::PhysicalDeviceProperties properties =
        m_vkPhysicalDevice.getProperties();
    samplerInfo.maxAnisotropy = properties.limits.maxSamplerAnisotropy;
    samplerInfo.borderColor = vk::BorderColor::eIntOpaqueBlack;
    samplerInfo.unnormalizedCoordinates = VK_FALSE;
    samplerInfo.compareEnable = VK_FALSE;
    samplerInfo.compareOp = vk::CompareOp::eAlways;
    samplerInfo.mipmapMode = vk::SamplerMipmapMode::eLinear;
    samplerInfo.mipLodBias = 0.0f;
    samplerInfo.minLod = 0.0f;
    samplerInfo.maxLod = VK_LOD_CLAMP_NONE;

    return m_vkDevice.createSampler(samplerInfo);
}

vk::CommandBuffer VulkanRHI::beginSingleTimeCommands() {
    if (!m_vkDevice || m_frameActive || m_commands) {
        throw std::logic_error("Vulkan immediate transfers cannot overlap a graphics recording");
    }
    vk::CommandBufferAllocateInfo allocInfo(
        m_vkCommandPoolTransfer, vk::CommandBufferLevel::ePrimary, 1);

    vk::CommandBuffer commandBuffer;
    commandBuffer = m_vkDevice.allocateCommandBuffers(allocInfo).front();

    vk::CommandBufferBeginInfo beginInfo(
        vk::CommandBufferUsageFlagBits::eOneTimeSubmit);

    commandBuffer.begin(beginInfo);

    return commandBuffer;
}

void VulkanRHI::endSingleTimeCommands(vk::CommandBuffer& commandBuffer) {
    commandBuffer.end();
    submitAndWait(commandBuffer);
    m_vkDevice.freeCommandBuffers(m_vkCommandPoolTransfer, commandBuffer);
}

void VulkanRHI::submitAndWait(vk::CommandBuffer commandBuffer) {
    vk::SubmitInfo submitInfo;
    submitInfo.setCommandBuffers(commandBuffer);

    const auto fence = m_vkDevice.createFenceUnique({});
    m_vkTransferQueue.submit(submitInfo, *fence);
    if (m_vkDevice.waitForFences(*fence, VK_TRUE, UINT64_MAX) != vk::Result::eSuccess) {
        throw std::runtime_error("Vulkan immediate command fence wait failed");
    }
}

void VulkanRHI::ExecuteCommands(const std::function<void(vk::CommandBuffer)>& record) {
    if (!record) throw std::invalid_argument("Vulkan commands require a recorder");
    auto commands = BeginCommands();
    record(commands->Get());
    commands->Submit();
}

std::unique_ptr<VulkanRHI::Commands> VulkanRHI::BeginCommands() {
    return std::unique_ptr<Commands>(new Commands(*this));
}

VulkanRHI::Commands::Commands(VulkanRHI& rhi, bool independentTransfer) : m_rhi(&rhi) {
    if (!rhi.m_vkDevice || (!independentTransfer && (rhi.m_frameActive || rhi.m_commands))) {
        throw std::logic_error("Vulkan immediate recording requires an idle initialized RHI");
    }
    auto commands = rhi.m_vkDevice.allocateCommandBuffersUnique(
        {rhi.m_vkCommandPoolTransfer, vk::CommandBufferLevel::ePrimary, 1});
    m_command = std::move(commands.front());
    m_command->begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    m_previous = rhi.m_commands;
    rhi.m_commands = this;
}

VulkanRHI::Commands::~Commands() { Cancel(); }

vk::CommandBuffer VulkanRHI::Commands::Get() const {
    if (!m_rhi) throw std::logic_error("Vulkan recording has already completed");
    return *m_command;
}

void VulkanRHI::Commands::Submit() {
    const auto command = Get();
    command.end();
    m_rhi->submitAndWait(command);
    m_layouts.clear();
    Cancel();
}

void VulkanRHI::Commands::Cancel() {
    if (!m_rhi) return;
    for (auto& [state, layouts] : m_layouts) state->layouts = std::move(layouts);
    m_layouts.clear();
    m_command.reset();
    m_rhi->m_commands = m_previous;
    m_rhi = nullptr;
}

void VulkanRHI::CheckTextureAvailable(const Texture& texture, vk::CommandBuffer command) const {
    const auto overlaps = [&](const auto& layouts) {
        return std::any_of(layouts.begin(), layouts.end(),
            [&](const auto& entry) { return entry.first->image == texture.image; });
    };
    for (auto* active = m_commands; active; active = active->m_previous) {
        if (active->Get() != command && overlaps(active->m_layouts)) {
            throw std::logic_error("Vulkan texture is referenced by an unsubmitted recording");
        }
    }
    if (m_frameActive && GetFrameCommandBuffer() != command && overlaps(m_frameLayouts)) {
        throw std::logic_error("Vulkan texture is referenced by an unsubmitted native frame");
    }
}

void VulkanRHI::ExecuteTextureCommands(Texture& texture,
    const std::function<void(vk::CommandBuffer)>& record) {
    CheckTextureAvailable(texture);
    Commands commands(*this, true);
    record(commands.Get());
    commands.Submit();
}

void VulkanRHI::transitionImageLayout(vk::Image image, vk::Format format,
                                      vk::ImageLayout oldLayout,
                                      vk::ImageLayout newLayout,
                                      uint32_t srcQueueFamilyIndex,
                                      uint32_t dstQueueFamilyIndex) {
    auto commandBuffer = beginSingleTimeCommands();

    vk::ImageMemoryBarrier barrier;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = srcQueueFamilyIndex;
    barrier.dstQueueFamilyIndex = dstQueueFamilyIndex;
    barrier.image = image;
    barrier.subresourceRange.aspectMask = vk::ImageAspectFlagBits::eColor;
    barrier.subresourceRange.baseMipLevel = 0;
    barrier.subresourceRange.levelCount = 1;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = 1;

    vk::PipelineStageFlags sourceStage;
    vk::PipelineStageFlags destinationStage;

    if (oldLayout == vk::ImageLayout::eUndefined &&
        newLayout == vk::ImageLayout::eTransferDstOptimal) {
        barrier.srcAccessMask = vk::AccessFlagBits::eNoneKHR;
        barrier.dstAccessMask = vk::AccessFlagBits::eTransferWrite;

        sourceStage = vk::PipelineStageFlagBits::eTopOfPipe;
        destinationStage = vk::PipelineStageFlagBits::eTransfer;
    } else if (oldLayout == vk::ImageLayout::eTransferDstOptimal &&
               newLayout == vk::ImageLayout::eShaderReadOnlyOptimal) {
        barrier.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
        barrier.dstAccessMask = vk::AccessFlagBits::eShaderRead;

        sourceStage = vk::PipelineStageFlagBits::eTransfer;
        destinationStage = vk::PipelineStageFlagBits::eFragmentShader |
                           vk::PipelineStageFlagBits::eVertexShader |
                           vk::PipelineStageFlagBits::eComputeShader;
    } else {
        throw std::invalid_argument("unsupported layout transition!");
    }

    commandBuffer.pipelineBarrier(sourceStage, destinationStage,
                                  vk::DependencyFlagBits::eByRegion, nullptr,
                                  nullptr, barrier);

    endSingleTimeCommands(commandBuffer);
}

vk::Format VulkanRHI::findSupportedFormat(
    const std::vector<vk::Format>& candidates, vk::ImageTiling tiling,
    vk::FormatFeatureFlags features) {
    for (auto format : candidates) {
        vk::FormatProperties props =
            m_vkPhysicalDevice.getFormatProperties(format);

        if (tiling == vk::ImageTiling::eLinear &&
            (props.linearTilingFeatures & features) == features) {
            return format;
        } else if (tiling == vk::ImageTiling::eOptimal &&
                   (props.optimalTilingFeatures & features) == features) {
            return format;
        }
    }

    throw std::runtime_error("failed to find supported format!");
}

vk::Format VulkanRHI::findDepthFormat() {
    return findSupportedFormat(
        {vk::Format::eD32Sfloat, vk::Format::eD32SfloatS8Uint,
         vk::Format::eD24UnormS8Uint},
        vk::ImageTiling::eOptimal,
        vk::FormatFeatureFlagBits::eDepthStencilAttachment);
}

static bool hasStencilComponent(vk::Format format) {
    return format == vk::Format::eD32SfloatS8Uint ||
           format == vk::Format::eD24UnormS8Uint;
}

void VulkanRHI::createDepthResources() {
    auto depthFormat = findDepthFormat();

    createImage(m_vkSwapChainExtent.width, m_vkSwapChainExtent.height,
                m_vkMsaaSamples, depthFormat, vk::ImageTiling::eOptimal,
                vk::ImageUsageFlagBits::eDepthStencilAttachment,
                vk::SharingMode::eExclusive,
                vk::MemoryPropertyFlagBits::eDeviceLocal, m_vkDepthImage,
                m_vkDepthImageMemory);
    m_vkDepthImageView = createImageView(m_vkDepthImage, depthFormat,
                                         vk::ImageAspectFlagBits::eDepth);
}

vk::SampleCountFlagBits VulkanRHI::getMaxUsableSampleCount() {
    vk::PhysicalDeviceProperties physicalDeviceProperties =
        m_vkPhysicalDevice.getProperties();

    vk::SampleCountFlags counts =
        physicalDeviceProperties.limits.framebufferColorSampleCounts &
        physicalDeviceProperties.limits.framebufferDepthSampleCounts;
    const auto requested = m_fGetGfxConfigCB ? m_fGetGfxConfigCB().msaaSamples : 1;
    if (requested == 0 || requested > 64 || (requested & (requested - 1)) != 0) {
        throw std::invalid_argument("Vulkan MSAA count must be a power of two in [1,64]");
    }
    if (requested >= 64 && (counts & vk::SampleCountFlagBits::e64)) {
        return vk::SampleCountFlagBits::e64;
    }
    if (requested >= 32 && (counts & vk::SampleCountFlagBits::e32)) {
        return vk::SampleCountFlagBits::e32;
    }
    if (requested >= 16 && (counts & vk::SampleCountFlagBits::e16)) {
        return vk::SampleCountFlagBits::e16;
    }
    if (requested >= 8 && (counts & vk::SampleCountFlagBits::e8)) {
        return vk::SampleCountFlagBits::e8;
    }
    if (requested >= 4 && (counts & vk::SampleCountFlagBits::e4)) {
        return vk::SampleCountFlagBits::e4;
    }
    if (requested >= 2 && (counts & vk::SampleCountFlagBits::e2)) {
        return vk::SampleCountFlagBits::e2;
    }

    return vk::SampleCountFlagBits::e1;
}

void VulkanRHI::createColorResources() {
    if (m_vkMsaaSamples == vk::SampleCountFlagBits::e1) return;
    vk::Format colorFormat = m_vkSwapChainImageFormat;

    createImage(m_vkSwapChainExtent.width, m_vkSwapChainExtent.height,
                m_vkMsaaSamples, colorFormat, vk::ImageTiling::eOptimal,
                vk::ImageUsageFlagBits::eColorAttachment,
                vk::SharingMode::eExclusive,
                vk::MemoryPropertyFlagBits::eDeviceLocal, m_vkColorImage,
                m_vkColorImageMemory);
    m_vkColorImageView = createImageView(m_vkColorImage, colorFormat,
                                         vk::ImageAspectFlagBits::eColor);
}

void VulkanRHI::CreateSwapChain() {
    if (!m_fCreateSwapChainCB) throw std::logic_error("Missing Vulkan swapchain resource callback");
    if (!m_vkSwapChain) return;
    m_swapChainResourcesCreated = true;
    m_fCreateSwapChainCB();
}
