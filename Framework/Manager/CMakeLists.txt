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

# The allocator stack now lives under Framework/System/Memory and is built by the Memory
# target; the memory service sources that own it stay in this target, which links Memory
# publicly so downstream link order and includes are unchanged.
add_library(Manager
        BaseApplication.cpp
        DebugManager.cpp
        "${PROJECT_SOURCE_DIR}/Framework/System/Input/InputManager.cpp"
        "${PROJECT_SOURCE_DIR}/Framework/System/Memory/MemoryManager.cpp"
        "${PROJECT_SOURCE_DIR}/Framework/System/Memory/MemorySystem.cpp"
        RuntimeRoot.cpp
        PipelineStateManager.cpp
)
target_link_libraries(Manager PUBLIC Memory AssetIO RhiStartup SceneServices SceneResources RenderServices)
if(USE_ENGINE_ALLOCATORS)
    target_compile_definitions(Manager PUBLIC USE_ENGINE_ALLOCATORS)
    if(ENABLE_ALLOCATOR_TRACKING)
        target_compile_definitions(Manager PUBLIC ENABLE_ALLOCATOR_TRACKING)
    endif()
endif()
