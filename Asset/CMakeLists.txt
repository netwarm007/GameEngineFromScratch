add_subdirectory(Shaders)
add_custom_target(Engine_Asset
        DEPENDS Engine_Asset_Shaders)

if(WIN32)
    set(ltc_tables "${CMAKE_CURRENT_SOURCE_DIR}/Textures/LTC")
    add_custom_command(TARGET Engine_Asset POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_directory_if_different
            "${ltc_tables}" "${PROJECT_BINARY_DIR}/Asset/Textures/LTC"
        VERBATIM)
    if(NOT BUILD_ALL_DESKTOP_RHIS)
        install(DIRECTORY "${ltc_tables}" DESTINATION Asset/Textures)
    endif()
endif()