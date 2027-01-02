if(WIN32)
    option(BILLIARD_USE_D3D12 "Use D3D12 instead of OpenGL for Billiard" OFF)
endif()

IF(ANDROID)
    # Export ANativeActivity_onCreate(),
    # Refer to: https://github.com/android-ndk/ndk/issues/381.
    set(CMAKE_SHARED_LINKER_FLAGS
        "${CMAKE_SHARED_LINKER_FLAGS} -u ANativeActivity_onCreate")

    add_library(BilliardGame SHARED 
        BilliardGameLogic.cpp)
ELSEIF(APPLE)
    if(BUILD_ALL_DESKTOP_RHIS OR NOT VULKAN_APPLICATIONS)
        set(BILLIARD_SHADER_LIBRARY Main.metallib)
    endif()
    add_executable(BilliardGame MACOSX_BUNDLE
        BilliardApp.cpp BilliardGameLogic.cpp BilliardPhysicsRegression.cpp
        ${BILLIARD_SHADER_LIBRARY}
        )
ELSE()
    add_executable(BilliardGame
        BilliardApp.cpp BilliardGameLogic.cpp BilliardPhysicsRegression.cpp)
ENDIF()

if(VULKAN_APPLICATIONS AND BILLIARD_USE_D3D12)
    message(FATAL_ERROR "BILLIARD_USE_D3D12 conflicts with VULKAN_APPLICATIONS")
endif()

set(BILLIARD_RUNTIME_RHI OFF)
if(BUILD_ALL_DESKTOP_RHIS AND NOT VULKAN_APPLICATIONS AND TARGET RuntimeComposition)
    set(BILLIARD_RUNTIME_RHI ON)
endif()

if(WIN32 AND BILLIARD_USE_D3D12 AND NOT BILLIARD_RUNTIME_RHI)
    target_compile_definitions(BilliardGame PRIVATE BILLIARD_USE_D3D12)
endif()

if(WIN32 AND NOT BILLIARD_RUNTIME_RHI AND NOT VULKAN_APPLICATIONS AND NOT BILLIARD_USE_D3D12)
    # The engine runner selects the legacy Win32 OpenGL host by this define
    # (the same host the Viewer uses). Billiard's historical Windows default
    # is OpenGL unless built with BILLIARD_USE_D3D12.
    target_compile_definitions(BilliardGame PRIVATE MYGE_APP_WIN32_OPENGL_HOST)
endif()

IF(VULKAN_APPLICATIONS)
    myge_vulkan_application(BilliardGame)
    add_dependencies(BilliardGame Engine_Asset)
endif()

IF(APPLE AND (BUILD_ALL_DESKTOP_RHIS OR NOT VULKAN_APPLICATIONS))
    set(SHADER_SOURCES basic.vert basic.frag
    debug.vert debug.frag
    pbr.vert pbr.frag pbr_a2c.frag
    skybox.vert skybox.frag
    shadowmap.vert shadowmap.frag
    shadowmap_omni.vert shadowmap_omni.frag
    shadowmap_omni_metal.vert
    texture.frag texturearray.frag
    passthrough.vert passthrough_cube.vert
    integrateBRDF.comp
    material_texture_copy.comp
    )

    foreach(SHADER IN LISTS SHADER_SOURCES)
        add_custom_command(OUTPUT ${SHADER}.air
        COMMAND xcrun -sdk macosx metal -g -MO -c ${PROJECT_BINARY_DIR}/Asset/Shaders/Metal/${SHADER}.metal -o ${SHADER}.air
        COMMENT "Compile ${SHADER}.metal --> ${SHADER}.air"
        DEPENDS Engine_Asset_Shaders
    )

    list(APPEND AIRS ${SHADER}.air)
    endforeach(SHADER)

    add_custom_command(OUTPUT Main.metalar
        COMMAND xcrun -sdk macosx metal-ar rcv Main.metalar ${AIRS}
        COMMENT "Archive ${AIRS} --> Main.metalar"
        DEPENDS ${AIRS}
    )

    add_custom_command(OUTPUT Main.metallib
        COMMAND xcrun -sdk macosx metallib Main.metalar -o Main.metallib
        COMMENT "Compile Main.metalar --> Main.metallib"
        DEPENDS Main.metalar
    )

    add_custom_target(BilliardGameShaderLibrary
        DEPENDS Main.metallib
    )

    add_dependencies(BilliardGame BilliardGameShaderLibrary)

    set(RESOURCE_FILES
        Main.metallib
    )

    set_target_properties(BilliardGame PROPERTIES
        RESOURCE "${RESOURCE_FILES}"
    )

    target_link_libraries(BilliardGame 
                            BulletPhysics
                            Framework
                            MetalRHI
                            PlatformInterface
                        )
ELSEIF(WA AND NOT VULKAN_APPLICATIONS)
    target_link_libraries(BilliardGame 
                            BulletPhysics
                            OpenGLRHI
                            Framework
                            Sdl
                        )
    set_target_properties(BilliardGame
            PROPERTIES LINK_FLAGS "-s FULL_ES2=1 -s FULL_ES3=1 -s USE_SDL=2 -s USE_WEBGL2=1"
            )
ELSEIF(NOT VULKAN_APPLICATIONS)
    if(BILLIARD_RUNTIME_RHI)
        # RuntimeComposition brings the platform hosts and every included RHI;
        # linking PlatformInterface here would clash with the SDL OpenGL host.
        target_link_libraries(BilliardGame
                                BulletPhysics
                                Framework
                            )
    else()
        if(WIN32 AND BILLIARD_USE_D3D12)
            set(BILLIARD_RHI D3dRHI)
        else()
            set(BILLIARD_RHI OpenGLRHI)
        endif()
        target_link_libraries(BilliardGame
                                BulletPhysics
                                ${BILLIARD_RHI}
                                Framework
                                PlatformInterface
                            )
    endif()
ENDIF()

if(BILLIARD_RUNTIME_RHI)
    target_compile_definitions(BilliardGame PRIVATE MYGE_RUNTIME_RHI)
    target_link_libraries(BilliardGame RuntimeComposition)
endif()

# The engine entry-point runner and its descriptor (Core/).
target_link_libraries(BilliardGame EngineEntry)

if(BUILD_ALL_DESKTOP_RHIS)
    myge_desktop_application(BilliardGame)
    install(TARGETS BilliardGame RUNTIME BUNDLE DESTINATION bin)
endif()
