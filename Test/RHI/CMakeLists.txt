if(NOT ANDROID AND NOT WA)
    if(WIN32)
        set(SHADER_TOOL_PLATFORM "Windows")
        set(SHADER_TOOL_SUFFIX ".exe")
        set(SPIRV_CROSS_NAME "SPIRV-Cross")
    else()
        set(SHADER_TOOL_PLATFORM "${CMAKE_HOST_SYSTEM_NAME}")
        set(SHADER_TOOL_SUFFIX "")
        set(SPIRV_CROSS_NAME "spirv-cross")
    endif()
    add_test(NAME TEST_ShadowShaderCompatibility
        COMMAND ${CMAKE_COMMAND}
            "-DSOURCE_DIR=${PROJECT_SOURCE_DIR}"
            "-DBINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            "-DGLSL_VALIDATOR=${PROJECT_SOURCE_DIR}/External/${SHADER_TOOL_PLATFORM}/bin/glslang${SHADER_TOOL_SUFFIX}"
            "-DSPIRV_CROSS=${PROJECT_SOURCE_DIR}/External/${SHADER_TOOL_PLATFORM}/bin/${SPIRV_CROSS_NAME}${SHADER_TOOL_SUFFIX}"
            "-DAPPLE_PLATFORM=${APPLE}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/ShadowShaderCompatibility.cmake")
endif()

if(BUILD_TESTING AND VULKAN_RHI_TESTS)
    if(NOT Vulkan_FOUND)
        message(FATAL_ERROR
            "VULKAN_RHI_TESTS=ON requires a Vulkan SDK. Install one, or configure "
            "with -DVULKAN_RHI_TESTS=OFF to omit the Vulkan regression suite.")
    endif()
    add_subdirectory(Vulkan)
endif()

if(OS_MACOS OR OS_WINDOWS)
    if(Vulkan_FOUND)
        execute_process(COMMAND git submodule update --init ${MYGE_EXTERNAL_ROOT}/../src/tinyobjloader)
        add_executable(VulkanRHITest VulkanRHITest.cpp)
        target_include_directories(VulkanRHITest PRIVATE ${PROJECT_SOURCE_DIR}/External/src/tinyobjloader)
        target_link_libraries(VulkanRHITest Framework VulkanRHI PlatformInterface)
    endif(Vulkan_FOUND)
endif(OS_MACOS OR OS_WINDOWS)

if(OS_MACOS)
    add_executable(MetalInitializationTest MetalInitializationTest.mm)
    target_link_libraries(MetalInitializationTest Framework MetalRHI PlatformInterface)
    add_test(NAME TEST_MetalInitialization COMMAND MetalInitializationTest)
    set_tests_properties(TEST_MetalInitialization PROPERTIES TIMEOUT 60)
endif()

if(OS_WINDOWS)
    add_executable(D3d12InitializationTest D3d12InitializationTest.cpp)
    target_link_libraries(D3d12InitializationTest Framework D3dRHI PlatformInterface)
    add_test(NAME TEST_D3d12Initialization COMMAND D3d12InitializationTest)
    set_tests_properties(TEST_D3d12Initialization PROPERTIES TIMEOUT 60)

    add_executable(D3d12GeometryUploadTest D3d12GeometryUploadTest.cpp)
    target_link_libraries(D3d12GeometryUploadTest Framework D3dRHI PlatformInterface)
    add_test(NAME TEST_D3d12GeometryUpload COMMAND D3d12GeometryUploadTest)
    set_tests_properties(TEST_D3d12GeometryUpload PROPERTIES TIMEOUT 60)

    add_executable(D2dRHITest D2dRHITest.cpp)
    target_link_libraries(D2dRHITest Framework D2dRHI PlatformInterface)

    execute_process(COMMAND git submodule update --init ${MYGE_EXTERNAL_ROOT}/../src/tinyobjloader)
    add_executable(D3d12RHITest D3d12RHITest.cpp)
    target_include_directories(D3d12RHITest PRIVATE ${PROJECT_SOURCE_DIR}/External/src/tinyobjloader)
    target_link_libraries(D3d12RHITest Framework D3dRHI PlatformInterface)

    add_executable(D3d12ComputeTest D3d12ComputeTest.cpp)
    target_link_libraries(D3d12ComputeTest Framework D3dRHI PlatformInterface)
    add_dependencies(D3d12ComputeTest Engine_Asset_Shaders)
    add_custom_command(TARGET D3d12ComputeTest PRE_BUILD
        COMMAND dxc.exe -T cs_6_1 -E main
            -I "${PROJECT_SOURCE_DIR}" -I "${PROJECT_SOURCE_DIR}/Framework/Common"
            -I "${PROJECT_SOURCE_DIR}/Asset/Shaders/HLSL"
            -Fo "${CMAKE_CURRENT_BINARY_DIR}/ShadowCoordinatesTest.cso"
            "${CMAKE_CURRENT_SOURCE_DIR}/ShadowCoordinatesTest.comp.hlsl"
        VERBATIM)
    add_custom_command(TARGET D3d12ComputeTest PRE_BUILD
        # -O0: legacy Basic Render Driver returns E_OUTMEMORY from
        # CreateComputePipelineState for optimized DXIL of this large test
        # shader (verified against the same BRD adapter locally); unoptimized
        # DXIL compiles and runs, and float semantics are unchanged.
        COMMAND dxc.exe -O0 -T cs_6_1 -E main -D LTC_INTEGRATION_TEST=1
            -I "${PROJECT_SOURCE_DIR}" -I "${PROJECT_SOURCE_DIR}/Framework/Common"
            -I "${PROJECT_SOURCE_DIR}/Asset/Shaders/HLSL"
            -Fo "${CMAKE_CURRENT_BINARY_DIR}/LtcBezierIntegralTest.cso"
            "${CMAKE_CURRENT_SOURCE_DIR}/LtcBezierIntegralTest.comp.hlsl"
        VERBATIM)
    add_test(NAME TEST_D3d12Compute COMMAND D3d12ComputeTest
        "${PROJECT_BINARY_DIR}/Asset/Shaders/HLSL/integrateBRDF.comp.cso"
        "${PROJECT_BINARY_DIR}/Asset/Shaders/HLSL/generate_mips.comp.cso"
        "${CMAKE_CURRENT_BINARY_DIR}/ShadowCoordinatesTest.cso"
        "${CMAKE_CURRENT_BINARY_DIR}/LtcBezierIntegralTest.cso")

    add_executable(D3d12GuiTextureTest D3d12GuiTextureTest.cpp)
    target_link_libraries(D3d12GuiTextureTest Framework D3dRHI PlatformInterface)
    add_test(NAME TEST_D3d12GuiTexture COMMAND D3d12GuiTextureTest)
endif(OS_WINDOWS)
