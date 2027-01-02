add_library(ImageDecoders INTERFACE)
target_link_libraries(ImageDecoders INTERFACE Common)
if(MSVC)
    target_link_libraries(ImageDecoders INTERFACE
        optimized ${ZLIB_LIBRARY} debug ${ZLIB_LIBRARY_DEBUG})
else()
    target_link_libraries(ImageDecoders INTERFACE ${ZLIB_LIBRARY})
endif()

find_package(BISON)
BISON_TARGET(MGEMXParser MGEMX.y ${CMAKE_CURRENT_BINARY_DIR}/MGEMX.parser.generated.cpp)

find_package(FLEX)
if(OS_WINDOWS)
set(FLEX_COMPILE_FLAGS "--wincompat")
endif(OS_WINDOWS)

FLEX_TARGET(MGEMXScanner MGEMX.l ${CMAKE_CURRENT_BINARY_DIR}/MGEMX.scanner.generated.cpp
    COMPILE_FLAGS ${FLEX_COMPILE_FLAGS}
)

add_library(Parser OGEX.cpp
    GLB.cpp
    cgltf_impl.c
    ${BISON_MGEMXParser_OUTPUTS}
    ${FLEX_MGEMXScanner_OUTPUTS})

# K-38: cgltf (pinned submodule v1.13) is header-only with one implementation
# TU (cgltf_impl.c); only the Parser target consumes it.
target_include_directories(Parser PUBLIC
    "${PROJECT_SOURCE_DIR}/External/src/cgltf")

target_link_libraries(Parser
    ${OPENGEX_LIBRARY}
    ${OPENDDL_LIBRARY}
)
