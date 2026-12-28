#include "RhiComposition.hpp"

#include <algorithm>
#include <exception>
#include <iterator>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "config.h"

#if defined(OS_WINDOWS)
#include "Platform/Windows/VulkanApplication.hpp"
#include "Platform/Windows/WindowsApplication.hpp"
#elif defined(OS_MACOS)
#include "Platform/Darwin/CocoaApplication.h"
#include "Platform/Darwin/VulkanApplication.hpp"
#elif defined(OS_LINUX)
#include "Platform/Linux/VulkanApplication.hpp"
#include "Platform/Linux/XcbApplication.hpp"
#if defined(HAS_SDL2)
#include "Platform/Linux/LinuxHost.hpp"
#endif
#endif
#include "RHI/Vulkan/VulkanGraphicsManager.hpp"
#include "RHI/Vulkan/VulkanLoader.hpp"
#include "RHI/Vulkan/VulkanPipelineStateManager.hpp"

namespace My {

RhiSessionModules ComposeVulkanSession(IRenderBackend& backendObject,
                                       ISceneManager& sceneManager,
                                       IAssetReader& assetReader) {
    auto& backend = static_cast<VulkanBackend&>(backendObject);
    VulkanRHI& rhi = backend.GetRHI();
    RhiSessionModules modules;
    // The Vulkan graphics manager borrows the concrete pipeline manager.
    auto pipelines =
        std::make_unique<VulkanPipelineStateManager>(rhi, assetReader);
    modules.graphicsManager = std::make_unique<VulkanGraphicsManager>(
        rhi, sceneManager, *pipelines);
    modules.pipelineStateManager = std::move(pipelines);
    return modules;
}

std::unique_ptr<RhiStartupComposition> ComposeVulkanStartup(
    GfxConfiguration& configuration, ISceneManager& sceneManager,
    IAssetReader& assetReader) {
    auto composition = std::make_unique<RhiStartupComposition>();
    composition->backend = RhiBackend::Vulkan;
    configuration.fixOpenGLPerspectiveMatrix = false;
#if defined(OS_WINDOWS)
    auto host = std::make_unique<WindowsApplication>(configuration);
    composition->sessionBackend = MakeWin32VulkanBackend(*host);
#elif defined(OS_MACOS)
    auto host = std::make_unique<CocoaApplication>(configuration);
    composition->sessionBackend = MakeCocoaVulkanBackend(*host);
#elif defined(OS_LINUX)
#if defined(HAS_SDL2)
    auto host = std::make_unique<LinuxHost>(configuration);
    host->SetMode(LinuxHost::Mode::Xcb);
    composition->sessionBackend = MakeXcbVulkanBackend(
        *host, *host, [host = host.get()] { return host->GetXcbConnection(); });
#else
    auto host = std::make_unique<XcbApplication>(configuration);
    composition->sessionBackend = MakeXcbVulkanBackend(
        *host, *host, [host = host.get()] { return host->GetXcbConnection(); });
#endif
#endif
    composition->recreateWindowOnReconstruction =
        composition->sessionBackend->RequiresWindowRecreation();
    auto modules = ComposeVulkanSession(*composition->sessionBackend,
                                        sceneManager, assetReader);
    composition->application = std::move(host);
    composition->pipelineStateManager = std::move(modules.pipelineStateManager);
    composition->graphicsManager = std::move(modules.graphicsManager);
    return composition;
}

RhiBackendAvailability ProbeVulkanRuntimeAvailability() {
    try {
        auto& loader = GetVulkanLoader();
        const auto getInstanceProcAddr = loader.GetInstanceProcAddr();
        if (!getInstanceProcAddr) {
            return {RhiBackend::Vulkan, RhiAvailability::RuntimeUnavailable,
                    "Vulkan loader does not expose vkGetInstanceProcAddr"};
        }
        const auto enumerate = reinterpret_cast<
            PFN_vkEnumerateInstanceExtensionProperties>(
            getInstanceProcAddr(
                nullptr, "vkEnumerateInstanceExtensionProperties"));
        if (!enumerate) {
            return {RhiBackend::Vulkan, RhiAvailability::RuntimeUnavailable,
                    "Vulkan loader does not export "
                    "vkEnumerateInstanceExtensionProperties"};
        }
        uint32_t count = 0;
        VkResult result = enumerate(nullptr, &count, nullptr);
        if (result == VK_SUCCESS) {
            std::vector<VkExtensionProperties> properties(count);
            result = enumerate(nullptr, &count, properties.data());
            if (result == VK_SUCCESS) {
                std::vector<std::string> extensions;
                extensions.reserve(properties.size());
                for (const auto& property : properties) {
                    extensions.emplace_back(property.extensionName);
                }
                const auto evaluated =
                    EvaluateVulkanInstanceExtensions(extensions);
                if (evaluated.state ==
                    RhiAvailability::ReadyForInitialization) {
                    return evaluated;
                }
                // The extension gate would refuse. A present driver that
                // statically lacks surface-maintenance1 is refused here,
                // before any teardown (K-37). With no usable ICD at all the
                // enumeration cannot tell that case apart, and the
                // documented post-retirement recovery (M4.4 switch-recovery
                // evidence) owns the no-driver attempt: keep the historical
                // Ready so the real switch runs and fails into recovery.
                const auto createInstance =
                    reinterpret_cast<PFN_vkCreateInstance>(
                        getInstanceProcAddr(nullptr, "vkCreateInstance"));
                if (!createInstance) {
                    return evaluated;
                }
                VkApplicationInfo applicationInfo{};
                applicationInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
                applicationInfo.pApplicationName =
                    "GEFS availability probe";
                applicationInfo.apiVersion = VK_API_VERSION_1_0;
                VkInstanceCreateInfo createInfo{};
                createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
                createInfo.pApplicationInfo = &applicationInfo;
                VkInstance probeInstance = VK_NULL_HANDLE;
                createInstance(&createInfo, nullptr, &probeInstance);
                if (probeInstance == VK_NULL_HANDLE) {
                    return {RhiBackend::Vulkan,
                            RhiAvailability::ReadyForInitialization, {}};
                }
                const auto destroyInstance =
                    reinterpret_cast<PFN_vkDestroyInstance>(
                        getInstanceProcAddr(probeInstance,
                                            "vkDestroyInstance"));
                if (destroyInstance) {
                    destroyInstance(probeInstance, nullptr);
                }
                return evaluated;
            }
        }
        return {RhiBackend::Vulkan, RhiAvailability::RuntimeUnavailable,
                "vkEnumerateInstanceExtensionProperties failed (" +
                    std::to_string(static_cast<int>(result)) + ")"};
    } catch (const std::exception& error) {
        return {RhiBackend::Vulkan, RhiAvailability::RuntimeUnavailable,
                error.what()};
    }
}

std::string ProbeVulkanSwitchDiagnostics() {
    std::ostringstream out;
    out << "[RhiSwitch][vulkan-diag]";
    try {
        const auto gipa = GetVulkanLoader().GetInstanceProcAddr();
        if (!gipa) {
            return out.str() + " loader unavailable (no vkGetInstanceProcAddr)";
        }
        const auto createInstance = reinterpret_cast<PFN_vkCreateInstance>(
            gipa(nullptr, "vkCreateInstance"));
        const auto destroyInstance = reinterpret_cast<PFN_vkDestroyInstance>(
            gipa(nullptr, "vkDestroyInstance"));
        const auto enumerateDevices =
            reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
                gipa(nullptr, "vkEnumeratePhysicalDevices"));
        const auto getProperties =
            reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
                gipa(nullptr, "vkGetPhysicalDeviceProperties"));
        const auto enumerateLayers =
            reinterpret_cast<PFN_vkEnumerateInstanceLayerProperties>(
                gipa(nullptr, "vkEnumerateInstanceLayerProperties"));
        if (!createInstance || !destroyInstance || !enumerateDevices ||
            !getProperties) {
            return out.str() + " loader exports missing (instance/device enumeration)";
        }

        // Instance layers are the ICD registry view the loader sees; a switch
        // that stalled with zero visible layers means no usable driver
        // (K-37 attribution), which is exactly the data a manual dump needs.
        if (enumerateLayers) {
            uint32_t layerCount = 0;
            if (enumerateLayers(nullptr, &layerCount, nullptr) == VK_SUCCESS &&
                layerCount) {
                std::vector<VkLayerProperties> layers(layerCount);
                if (enumerateLayers(nullptr, &layerCount, layers.data()) ==
                    VK_SUCCESS) {
                    out << " layers(" << layerCount << "):";
                    for (const auto& layer : layers) {
                        out << " " << layer.layerName;
                    }
                }
            } else {
                out << " layers: none";
            }
        }

        // An extension-free instance is deliberately minimal: the real
        // backend already had its chance with surface extensions; this probe
        // must survive drivers where those are the failing part.
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "GEFS switch diagnostics";
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        info.pApplicationInfo = &app;
        VkInstance instance = nullptr;
        const VkResult created = createInstance(&info, nullptr, &instance);
        if (created != VK_SUCCESS || !instance) {
            out << " vkCreateInstance(extensions-free) failed: "
                << static_cast<int>(created);
            return out.str();
        }

        uint32_t deviceCount = 0;
        VkResult enumerated = enumerateDevices(instance, &deviceCount, nullptr);
        if (enumerated != VK_SUCCESS || !deviceCount) {
            out << " physical devices: none (enumerated="
                << static_cast<int>(enumerated) << ")";
            destroyInstance(instance, nullptr);
            return out.str();
        }
        std::vector<VkPhysicalDevice> devices(deviceCount);
        if (enumerateDevices(instance, &deviceCount, devices.data()) !=
            VK_SUCCESS) {
            out << " physical device list read failed";
            destroyInstance(instance, nullptr);
            return out.str();
        }
        out << " devices(" << deviceCount << "):";
        for (const auto& device : devices) {
            VkPhysicalDeviceProperties props;
            getProperties(device, &props);
            const char* type = "other";
            switch (props.deviceType) {
                case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: type = "igpu"; break;
                case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: type = "dgpu"; break;
                case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: type = "vgpu"; break;
                case VK_PHYSICAL_DEVICE_TYPE_CPU: type = "cpu"; break;
                default: break;
            }
            out << " [" << props.deviceName << " | " << type
                << " | api " << VK_VERSION_MAJOR(props.apiVersion) << '.'
                << VK_VERSION_MINOR(props.apiVersion)
                << " | driver " << props.driverVersion << ']';
        }
        destroyInstance(instance, nullptr);
        return out.str();
    } catch (const std::exception& error) {
        return out.str() + std::string(" exception: ") + error.what();
    } catch (...) {
        return out.str() + " unknown exception";
    }
}

}  // namespace My
