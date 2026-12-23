add_subdirectory(CodeGen)
add_subdirectory(Common)
add_subdirectory(DrawPass)
add_subdirectory(DrawSubPass)
add_subdirectory(DispatchPass)
add_subdirectory(GeomMath)
add_subdirectory(System)
add_subdirectory(Manager)
add_subdirectory(Parser)
add_subdirectory(SceneGraph)
add_subdirectory(Vegetation)

add_library(Framework INTERFACE)

if(USE_ISPC)
target_link_libraries(Framework INTERFACE
        Manager
        Memory
        CodeGen
        DrawPass
        DrawSubPass
        DispatchPass
        Parser
        SceneGraph
        GeomMath
        Common
        Vegetation
)
else()
target_link_libraries(Framework INTERFACE
        Manager
        Memory
        CodeGen
        DrawPass
        DrawSubPass
        DispatchPass
        Parser
        SceneGraph
        Common
        Vegetation
)
endif()
