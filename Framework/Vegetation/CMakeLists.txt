add_library(Vegetation
        VegetationCatalog.cpp
        VegetationSceneLoader.cpp
        VegetationStreaming.cpp
)

target_include_directories(Vegetation PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Common"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Geometries"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Ability"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Algorism"
        "${CMAKE_CURRENT_SOURCE_DIR}/../GeomMath"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Interface"
        "${CMAKE_CURRENT_SOURCE_DIR}/../Manager"
        "${CMAKE_CURRENT_SOURCE_DIR}/../SceneGraph"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../External/src/crossguid"
        "${CMAKE_BINARY_DIR}"
)

find_package(Threads REQUIRED)
target_link_libraries(Vegetation PUBLIC SceneGraph Threads::Threads)
