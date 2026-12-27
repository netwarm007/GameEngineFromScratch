add_library(SplashSequence SplashSequence.cpp)
target_link_libraries(SplashSequence PUBLIC SceneServices)

if(WIN32)
    option(VIEWER_USE_WIN32_OPENGL "Build Viewer with native Win32 OpenGL instead of D3D12" OFF)
endif()

set(SCENE_FILES
                    ${PROJECT_SOURCE_DIR}/Asset/Scene/splash.ogex
)

set(FONT_FILES
                    ${PROJECT_SOURCE_DIR}/Asset/Fonts/NotoSansMonoCJKsc-VF.ttf
)

set(SDR_TEXTURES
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/gold-scuffed_basecolor.png
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/gold-scuffed_normal.png
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/gold-scuffed_metallic.png
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/gold-scuffed_roughness.png
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/default_ao.png
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/redbricks2b-albedo.png
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/redbricks2b-normal.png
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/redbricks2b-metalness.png
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/redbricks2b-rough.png
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/redbricks2b-ao.png
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/texture_missing.png
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/terrain/area_1_0_0.png
)

set(ICON_TEXTURES
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/Icons/scene_empty.png
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/Icons/scene_geometry.png
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/Icons/scene_light.png
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/Icons/scene_camera.png
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/Icons/scene_bone.png
)

set(HDR_TEXTURES
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/hdr/spruit_sunrise_posx.dds
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/hdr/spruit_sunrise_posy.dds
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/hdr/spruit_sunrise_posz.dds
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/hdr/spruit_sunrise_negx.dds
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/hdr/spruit_sunrise_negy.dds
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/hdr/spruit_sunrise_negz.dds
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/hdr/spruit_sunrise_irradiance_posx.dds
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/hdr/spruit_sunrise_irradiance_posy.dds
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/hdr/spruit_sunrise_irradiance_posz.dds
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/hdr/spruit_sunrise_irradiance_negx.dds
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/hdr/spruit_sunrise_irradiance_negy.dds
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/hdr/spruit_sunrise_irradiance_negz.dds
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/hdr/spruit_sunrise_radiance_posx.dds
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/hdr/spruit_sunrise_radiance_posy.dds
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/hdr/spruit_sunrise_radiance_posz.dds
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/hdr/spruit_sunrise_radiance_negx.dds
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/hdr/spruit_sunrise_radiance_negy.dds
                    ${PROJECT_SOURCE_DIR}/Asset/Textures/hdr/spruit_sunrise_radiance_negz.dds
)

set(SHADER_SOURCES basic.vert basic.frag
            debug.vert debug.frag
            pbr.vert pbr.frag
            skybox.vert skybox.frag
            shadowmap.vert shadowmap.frag
            shadowmap_omni.vert shadowmap_omni.frag
            texture.frag texturearray.frag
            cubemap.frag cubemaparray.frag
            passthrough.vert passthrough_cube.vert
            integrateBRDF.comp
            raytrace.comp
        )

IF(ANDROID)
    # Export ANativeActivity_onCreate(),
    # Refer to: https://github.com/android-ndk/ndk/issues/381.
    set(CMAKE_SHARED_LINKER_FLAGS
        "${CMAKE_SHARED_LINKER_FLAGS} -u ANativeActivity_onCreate")

    add_library(Viewer SHARED 
        ViewerLogic.cpp)
ELSEIF(APPLE)
    if(BUILD_ALL_DESKTOP_RHIS OR NOT VULKAN_APPLICATIONS)
        set(VIEWER_SHADER_LIBRARY Main.metallib)
    endif()
    add_executable(Viewer MACOSX_BUNDLE
        ViewerApp.cpp ViewerLogic.cpp
        ${VIEWER_SHADER_LIBRARY} ${SCENE_FILES} ${FONT_FILES} ${SDR_TEXTURES} ${ICON_TEXTURES} ${HDR_TEXTURES}
        )
ELSE()
    add_executable(Viewer 
        ViewerApp.cpp ViewerLogic.cpp ${SCENE_FILES} ${SDR_TEXTURES} ${ICON_TEXTURES} ${HDR_TEXTURES}
        )
ENDIF()

set(VIEWER_RUNTIME_RHI OFF)
if(BUILD_ALL_DESKTOP_RHIS AND NOT VULKAN_APPLICATIONS AND TARGET RuntimeComposition)
    set(VIEWER_RUNTIME_RHI ON)
endif()

IF(VULKAN_APPLICATIONS)
    myge_vulkan_application(Viewer)
endif()

IF(APPLE AND (BUILD_ALL_DESKTOP_RHIS OR NOT VULKAN_APPLICATIONS))
    list(APPEND SHADER_SOURCES material_texture_copy.comp shadowmap_omni_metal.vert)
    foreach(SHADER IN LISTS SHADER_SOURCES)
        add_custom_command(OUTPUT ${SHADER}.air
            COMMAND xcrun -sdk macosx metal -g -MO -c ${PROJECT_BINARY_DIR}/Asset/Shaders/Metal/${SHADER}.metal -o ${SHADER}.air
            COMMENT "Compile ${SHADER}.metal --> ${SHADER}.air"
            DEPENDS Engine_Asset_Shaders
            )

        list(APPEND AIRS ${SHADER}.air)
    endforeach(SHADER)

    add_custom_command(OUTPUT Main.metalar
            COMMAND xcrun -sdk macosx metal-ar rucv Main.metalar ${AIRS}
            COMMENT "Archive ${AIRS} --> Main.metalar"
            DEPENDS ${AIRS}
        )

    add_custom_command(OUTPUT Main.metallib
            COMMAND xcrun -sdk macosx metallib Main.metalar -o Main.metallib
            COMMENT "Compile Main.metalar --> Main.metallib"
            DEPENDS Main.metalar
        )

    add_custom_target(ViewerShaderLibrary
                    DEPENDS Main.metallib
        )

    target_link_libraries(Viewer
                            BulletPhysics
                            Framework
                            MetalRHI
                            PlatformInterface
                        )

    set_target_properties(Viewer PROPERTIES
        MACOSX_BUNDLE_INFO_PLIST ${CMAKE_CURRENT_SOURCE_DIR}/mac/Info.plist
        )

    add_dependencies(Viewer ViewerShaderLibrary)

    set(RESOURCE_FILES
        Main.metallib
        SCENE_FILES
        SDR_TEXTURES
        ICON_TEXTURES
        HDR_TEXTURES
    )

    set_target_properties(Viewer PROPERTIES
        RESOURCE "${RESOURCE_FILES}"
    )

    foreach(SCENE_FILE ${SCENE_FILES})
        set_property(SOURCE ${SCENE_FILE} PROPERTY
            MACOSX_PACKAGE_LOCATION "Resources/Asset/Scene"
        )
    endforeach(SCENE_FILE)

    set_property(SOURCE ${FONT_FILES} PROPERTY
        MACOSX_PACKAGE_LOCATION "Resources/Asset/Fonts"
    )

    foreach(SDR_TEXTURE_FILE ${SDR_TEXTURES})
        set_property(SOURCE ${SDR_TEXTURE_FILE} PROPERTY
            MACOSX_PACKAGE_LOCATION "Resources/Asset/Textures"
        )
    endforeach(SDR_TEXTURE_FILE)

    foreach(ICON_TEXTURE_FILE ${ICON_TEXTURES})
        set_property(SOURCE ${ICON_TEXTURE_FILE} PROPERTY
            MACOSX_PACKAGE_LOCATION "Resources/Asset/Textures/Icons"
        )
    endforeach(ICON_TEXTURE_FILE)

    foreach(HDR_TEXTURE_FILE ${HDR_TEXTURES})
        set_property(SOURCE ${HDR_TEXTURE_FILE} PROPERTY
            MACOSX_PACKAGE_LOCATION "Resources/Asset/Textures/hdr"
        )
    endforeach(HDR_TEXTURE_FILE)

ELSEIF(WA AND NOT VULKAN_APPLICATIONS)
    target_link_libraries(Viewer
                            BulletPhysics
                            OpenGLRHI
                            Framework
                            Sdl
                        )

    add_custom_target(SplashAssets ALL
        python $ENV{EMSCRIPTEN}/tools/file_packager.py ${CMAKE_CURRENT_BINARY_DIR}/Asset.data 
            --lz4
            --no-heap-copy
            --js-output=${CMAKE_CURRENT_BINARY_DIR}/Asset.preload.js 
            --preload ${SDR_TEXTURES} 
                    ${ICON_TEXTURES}
                    ${HDR_TEXTURES}
        WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
        VERBATIM
            )

    set_target_properties(Viewer
            PROPERTIES LINK_FLAGS "-s FULL_ES2=1 -s FULL_ES3=1 -s USE_WEBGL2=1 -s USE_SDL=2 -s DEMANGLE_SUPPORT=1 --shell-file ${CMAKE_CURRENT_SOURCE_DIR}/Viewer.html"
            )
ELSEIF(WIN32 AND NOT VULKAN_APPLICATIONS)
    if(VIEWER_USE_WIN32_OPENGL AND NOT VIEWER_RUNTIME_RHI)
        # MYGE_APP_WIN32_OPENGL_HOST selects the native Win32 OpenGL host inside
        # the engine entry point (Core/EngineMain.hpp).
        target_compile_definitions(Viewer PRIVATE VIEWER_USE_WIN32_OPENGL MYGE_APP_WIN32_OPENGL_HOST)
        set_target_properties(Viewer PROPERTIES OUTPUT_NAME ViewerOpenGL)
        set(VIEWER_WINDOWS_RHI OpenGLRHI)
        set(VIEWER_WINDOWS_SHADERS OpenGL)
    else()
        set(VIEWER_WINDOWS_RHI D3dRHI)
        set(VIEWER_WINDOWS_SHADERS HLSL)
    endif()
    target_link_libraries(Viewer
                            BulletPhysics
                            ${VIEWER_WINDOWS_RHI}
                            Framework
                            PlatformInterface
                        )

    if(NOT BUILD_ALL_DESKTOP_RHIS)
        install(DIRECTORY ${PROJECT_BINARY_DIR}/Asset/Shaders/${VIEWER_WINDOWS_SHADERS} DESTINATION Asset/Shaders)
        install(FILES ${FONT_FILES} DESTINATION Asset/Fonts)
        install(FILES ${SCENE_FILES} DESTINATION Asset/Scene)
        install(FILES ${SDR_TEXTURES} DESTINATION Asset/Textures)
        install(FILES ${ICON_TEXTURES} DESTINATION Asset/Textures/Icons)
        install(FILES ${HDR_TEXTURES} DESTINATION Asset/Textures/hdr)
    endif()
ELSEIF(NOT VULKAN_APPLICATIONS) # LINUX
if(SDL2_FOUND AND NOT VIEWER_RUNTIME_RHI)
set(PLATFORM_INTERFACE PlatformInterfaceSDL2)
else()
set(PLATFORM_INTERFACE PlatformInterface)
endif()
if(VIEWER_RUNTIME_RHI)
# RuntimeComposition brings the SDL OpenGL host and XCB Vulkan host.
target_link_libraries(Viewer BulletPhysics Framework)
else()
target_link_libraries(Viewer
                        BulletPhysics
                        OpenGLRHI
                        Framework
                        ${PLATFORM_INTERFACE})
endif()

    if(NOT BUILD_ALL_DESKTOP_RHIS)
        install(DIRECTORY ${PROJECT_BINARY_DIR}/Asset/Shaders/OpenGL DESTINATION Asset/Shaders)
        install(FILES ${FONT_FILES} DESTINATION Asset/Fonts)
        install(FILES ${SCENE_FILES} DESTINATION Asset/Scene)
        install(FILES ${SDR_TEXTURES} DESTINATION Asset/Textures)
        install(FILES ${ICON_TEXTURES} DESTINATION Asset/Textures/Icons)
        install(FILES ${HDR_TEXTURES} DESTINATION Asset/Textures/hdr)
    endif()
ENDIF()

add_dependencies(Viewer Engine_Asset)
target_link_libraries(Viewer SplashSequence EngineEntry)

if(WIN32 AND NOT CMAKE_CROSSCOMPILING AND TARGET CityBuildingStream)
    target_sources(Viewer PRIVATE CityBuildingPreview.cpp)
    target_compile_definitions(Viewer PRIVATE MYGE_CITY_BUILDING_PREVIEW)
    target_link_libraries(Viewer CityBuildingStream)
endif()

if(VIEWER_RUNTIME_RHI)
    target_compile_definitions(Viewer PRIVATE MYGE_RUNTIME_RHI)
    target_link_libraries(Viewer RuntimeComposition)
    if(WIN32)
        # The Win32 OpenGL self-capture writes PNG through zlib.
        if(MSVC)
            target_link_libraries(Viewer optimized ${ZLIB_LIBRARY} debug ${ZLIB_LIBRARY_DEBUG})
        else()
            target_link_libraries(Viewer ${ZLIB_LIBRARY})
        endif()
    endif()
endif()

if(BUILD_ALL_DESKTOP_RHIS)
    myge_desktop_application(Viewer)
endif()

install(TARGETS Viewer RUNTIME BUNDLE DESTINATION bin)
