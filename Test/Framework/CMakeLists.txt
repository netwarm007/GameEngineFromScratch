set(FRAMEWORK_TEST_CASES 
    AnimationTest
    AssetLoaderTest 
    ComputeStageTest
    GeomMathTest
    GlbParserTest
    GuiSubPassLayoutTest
    ImageTest
    SceneGraphTest
    SceneLoadingTest 
    SceneObjectTest
    SceneObjectWaterTest
    SelectionServiceTest
)

foreach(TEST_CASE IN LISTS FRAMEWORK_TEST_CASES)
    add_executable(${TEST_CASE} ${TEST_CASE}.cpp)
    target_link_libraries(${TEST_CASE} Framework PlatformInterface)
    add_test(NAME TEST_${TEST_CASE} COMMAND ${TEST_CASE})
endforeach()

target_link_libraries(SceneGraphTest ImageDecoders)

add_executable(SceneObjectTextureTest SceneObjectTextureTest.cpp)
target_link_libraries(SceneObjectTextureTest PRIVATE
    SceneResources AssetIO PlatformAssetIO)
add_test(NAME TEST_SceneObjectTextureTest COMMAND SceneObjectTextureTest)

add_executable(SceneServicesTest SceneServicesTest.cpp)
target_link_libraries(SceneServicesTest PRIVATE SceneServices)
add_test(NAME TEST_SceneServicesTest COMMAND SceneServicesTest)

add_executable(SceneCameraTest SceneCameraTest.cpp)
target_link_libraries(SceneCameraTest PRIVATE SceneCamera)
add_test(NAME TEST_SceneCameraTest COMMAND SceneCameraTest)

add_executable(SceneLightingTest SceneLightingTest.cpp)
target_link_libraries(SceneLightingTest PRIVATE SceneLighting)
add_test(NAME TEST_SceneLightingTest COMMAND SceneLightingTest)

add_executable(RenderServicesTest RenderServicesTest.cpp
    ${PROJECT_SOURCE_DIR}/Framework/Manager/PipelineStateManager.cpp)
target_link_libraries(RenderServicesTest PRIVATE
    RenderServices PlatformAssetIO ImageDecoders)
add_test(NAME TEST_RenderServicesTest COMMAND RenderServicesTest)

add_executable(ApplicationLifetimeTest ApplicationLifetimeTest.cpp)
target_link_libraries(ApplicationLifetimeTest PRIVATE Manager)
add_test(NAME TEST_ApplicationLifetimeTest COMMAND ApplicationLifetimeTest)

add_executable(InputManagerTest InputManagerTest.cpp
    ${PROJECT_SOURCE_DIR}/Framework/System/Input/InputManager.cpp)
add_test(NAME TEST_InputManagerTest COMMAND InputManagerTest)

add_executable(ViewerLogicTest ViewerLogicTest.cpp
    ${PROJECT_SOURCE_DIR}/Viewer/ViewerLogic.cpp)
target_link_libraries(ViewerLogicTest PRIVATE SceneGraph)
add_test(NAME TEST_ViewerLogicTest COMMAND ViewerLogicTest)

add_executable(VegetationSystemTest VegetationSystemTest.cpp)
target_link_libraries(VegetationSystemTest PRIVATE Vegetation SceneServices)
add_test(NAME TEST_VegetationSystemTest COMMAND VegetationSystemTest)

add_executable(GuiIconLoaderTest GuiIconLoaderTest.cpp)
target_link_libraries(GuiIconLoaderTest PRIVATE Framework PlatformAssetIO)
add_test(NAME TEST_GuiIconLoaderTest COMMAND GuiIconLoaderTest)
set_tests_properties(TEST_GuiIconLoaderTest PROPERTIES
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})

add_executable(BilliardGameLogicTest BilliardGameLogicTest.cpp
    ${PROJECT_SOURCE_DIR}/Game/Billiard/BilliardGameLogic.cpp)
target_link_libraries(BilliardGameLogicTest PRIVATE SceneGraph)
add_test(NAME TEST_BilliardGameLogicTest COMMAND BilliardGameLogicTest)

add_executable(PhysicsSceneIntegrationTest PhysicsSceneIntegrationTest.cpp)
target_link_libraries(PhysicsSceneIntegrationTest PRIVATE
    BulletPhysics MyPhysics Parser AssetIO PlatformAssetIO SplashSequence)
add_test(NAME TEST_PhysicsSceneIntegrationTest COMMAND PhysicsSceneIntegrationTest)

# K-39 (#165) pairing assertion: BeginPass/EndPass stay paired when a pass throws.
# The test needs no window, no GPU and no engine class - only Frame, the two pass
# interfaces and the ScopedPass header - but it links the Framework aggregate the
# same way GuiSubPassLayoutTest does, which is the shape proven on all three
# platforms and supplies the Guid symbols Frame's members reference.
add_executable(DrawPassPairingTest DrawPassPairingTest.cpp)
target_link_libraries(DrawPassPairingTest PRIVATE Framework PlatformInterface)
add_test(NAME TEST_DrawPassPairingTest COMMAND DrawPassPairingTest)

# K-49 S1 measurement harness: tone curve and exposure numbers against a CPU
# reference. Deliberately links nothing - the whole point is that the curve
# arithmetic is checkable without a window, a GPU or the Framework target.
add_executable(ToneMapParityTest ToneMapParityTest.cpp)
add_test(NAME TEST_ToneMapParityTest COMMAND ToneMapParityTest)
