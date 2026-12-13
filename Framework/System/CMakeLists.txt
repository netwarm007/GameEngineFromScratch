# Application-lifetime services live under System/. The library targets keep the
# existing composition (AssetIO) so downstream link order and includes are unchanged.
add_library(AssetIO IO/AssetLoader.cpp)

add_subdirectory(Memory)
