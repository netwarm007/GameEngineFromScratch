# Engine-owned application entry point (K-26 R-6 step 1).
#
# The runner is header-only in this step: the per-application RHI configuration
# aliases (TGraphicsManager/TPipelineStateManager, IS_OPENGL) are mutually
# exclusive in one translation unit, so EngineMain is compiled with the
# consuming application's platform defines. Follow-up: the compiled Core split
# with an explicit platform-host seam, and the Runtime/ -> Core/ move of the
# startup composition.
add_library(EngineEntry INTERFACE)
target_include_directories(EngineEntry INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(EngineEntry INTERFACE Framework)
# The engine owns main() itself (phase 2 of the engine-entry phasing); each
# application compiles the entry with its own platform defines and exports
# My::GetAppDescriptor().
target_sources(EngineEntry INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/EngineMainEntry.cpp")