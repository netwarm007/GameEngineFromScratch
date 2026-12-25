add_executable(TextureCompressor TextureCompressor.cpp)
target_link_libraries(TextureCompressor Framework PlatformInterface ImageDecoders ${ISPCTEXCOMP_LIBRARY})

add_executable(MaterialBaker MaterialBaker.cpp)
target_link_libraries(MaterialBaker Framework PlatformInterface ${ISPCTEXCOMP_LIBRARY})

# gefscook (K-32 stage B): manifest records and atomic cooked-tree writes.
add_library(CookManifest STATIC gefscook/CookManifest.cpp)
target_include_directories(CookManifest PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/gefscook")

add_library(CookSha256 STATIC gefscook/Sha256.cpp)
target_include_directories(CookSha256 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/gefscook")

add_library(CookStatus STATIC gefscook/CookStatus.cpp)
target_include_directories(CookStatus PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/gefscook")
target_link_libraries(CookStatus PUBLIC CookManifest CookSha256)

add_executable(gefscook gefscook/main.cpp)
target_link_libraries(gefscook PRIVATE CookStatus)