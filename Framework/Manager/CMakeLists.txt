if(NOT TARGET RhiStartup)
    add_library(RhiStartup RhiStartup.cpp)
    target_include_directories(RhiStartup PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
endif()

add_library(SceneResources SceneResourceLoader.cpp)
target_link_libraries(SceneResources PUBLIC SceneGraph PRIVATE ImageDecoders)

add_library(SceneServices AnimationManager.cpp SceneManager.cpp)
target_link_libraries(SceneServices PUBLIC SceneGraph)

add_library(SceneCamera SceneCamera.cpp)
target_link_libraries(SceneCamera PUBLIC SceneGraph)

add_library(SceneLighting SceneLighting.cpp)
target_link_libraries(SceneLighting PUBLIC SceneGraph)

add_library(RenderServices GraphicsManager.cpp)
target_link_libraries(RenderServices PUBLIC SceneCamera SceneLighting
    PRIVATE DrawPass DrawSubPass DispatchPass)

# The memory/input service sources now live under Framework/System/. They stay in this
# target because the allocator stack (which they own) remains here; the target list,
# ordering and link libraries are otherwise unchanged.
add_library(Manager
        BaseApplication.cpp
        BlockAllocator.cpp
        BuddyAllocator.cpp
        DebugManager.cpp
        FrameAllocator.cpp
        "${PROJECT_SOURCE_DIR}/Framework/System/Input/InputManager.cpp"
        LinearAllocator.cpp
        "${PROJECT_SOURCE_DIR}/Framework/System/Memory/MemoryManager.cpp"
        StackAllocator.cpp
        TlsfAllocator.cpp
        TrackingAllocator.cpp
        GpuSubAllocator.cpp
        ThreadCacheAllocator.cpp
        RoutingAllocator.cpp
        "${PROJECT_SOURCE_DIR}/Framework/System/Memory/MemorySystem.cpp"
        EngineAllocation.cpp
        RuntimeRoot.cpp
        PipelineStateManager.cpp
        RingAllocator.cpp
        SizeClassAllocator.cpp
        SlabAllocator.cpp
)
target_link_libraries(Manager PUBLIC AssetIO RhiStartup SceneServices SceneResources RenderServices)
if(USE_ENGINE_ALLOCATORS)
    target_compile_definitions(Manager PUBLIC USE_ENGINE_ALLOCATORS)
    if(ENABLE_ALLOCATOR_TRACKING)
        target_compile_definitions(Manager PUBLIC ENABLE_ALLOCATOR_TRACKING)
    endif()
endif()
