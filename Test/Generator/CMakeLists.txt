set(GENERATOR_TEST_CASES 
    CodeGeneratorTest
    WaveGeneratorTest
)

foreach(TEST_CASE IN LISTS GENERATOR_TEST_CASES)
    add_executable(${TEST_CASE} ${TEST_CASE}.cpp)
    target_link_libraries(${TEST_CASE} Framework PlatformInterface)
    add_test(NAME TEST_${TEST_CASE} COMMAND ${TEST_CASE})
endforeach()
target_include_directories(CodeGeneratorTest PRIVATE ${PROJECT_BINARY_DIR}/Framework/Parser)

if(NOT CMAKE_CROSSCOMPILING)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME CheckCityBuilding_Layout
            COMMAND Python3::Interpreter -B -m unittest discover
                -s "${CMAKE_CURRENT_SOURCE_DIR}" -p CityBuildingLayoutTest.py
            WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}/scripts")
        add_test(NAME CheckCityBuilding_School
            COMMAND Python3::Interpreter -B -m unittest discover
                -s "${CMAKE_CURRENT_SOURCE_DIR}" -p CityBuildingSchoolTest.py
            WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}/scripts")
    endif()

    add_executable(CityBuildingWalk CityBuildingWalk.cpp)
    target_link_libraries(CityBuildingWalk PRIVATE CityBuildingStream)
    if(Python3_Interpreter_FOUND)
        set(city_school "${CMAKE_CURRENT_BINARY_DIR}/city-school")
        add_test(NAME GenerateCityBuilding_SchoolHeadless
            COMMAND Python3::Interpreter -B "${PROJECT_SOURCE_DIR}/scripts/generate_city_building.py"
                --building-type school --out "${city_school}"
            WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}/scripts")
        set_tests_properties(GenerateCityBuilding_SchoolHeadless
            PROPERTIES FIXTURES_SETUP city_school)
        add_test(NAME CheckCityBuilding_SchoolWalk
            COMMAND CityBuildingWalk "${city_school}" --check-school)
        set_tests_properties(CheckCityBuilding_SchoolWalk
            PROPERTIES FIXTURES_REQUIRED city_school)
    endif()
    add_executable(CityBuildingVisibilityTest CityBuildingVisibilityTest.cpp)
    target_link_libraries(CityBuildingVisibilityTest PRIVATE CityBuildingStream)
    add_test(NAME CheckCityBuilding_Visibility COMMAND CityBuildingVisibilityTest)

    find_program(GEFS_CITY_BLENDER_EXECUTABLE NAMES blender
        DOC "Blender executable for the generated-building integration tests")
    if(GEFS_CITY_BLENDER_EXECUTABLE)
        set(city_closed "${CMAKE_CURRENT_BINARY_DIR}/city-closed-doors")
        add_test(NAME GenerateCityBuilding_ClosedDoors
            COMMAND "${GEFS_CITY_BLENDER_EXECUTABLE}" --background --factory-startup
                --python-exit-code 1 --python "${PROJECT_SOURCE_DIR}/scripts/generate_city_building.py"
                -- --street-doors closed --out "${city_closed}")
        set_tests_properties(GenerateCityBuilding_ClosedDoors PROPERTIES FIXTURES_SETUP city_closed)
        add_test(NAME CheckCityBuilding_InteractiveDoors
            COMMAND CityBuildingWalk "${city_closed}" --check-interactive-doors)
        set_tests_properties(CheckCityBuilding_InteractiveDoors PROPERTIES FIXTURES_REQUIRED city_closed)
        add_test(NAME CheckCityBuilding_Instances
            COMMAND CityBuildingWalk "${city_closed}" --check-building-instances)
        set_tests_properties(CheckCityBuilding_Instances PROPERTIES FIXTURES_REQUIRED city_closed)

        option(GEFS_CITY_D3D12_PANEL_REVIEW "Run the interactive D3D12 panel-light regression" OFF)
        if(WIN32 AND GEFS_CITY_D3D12_PANEL_REVIEW AND Python3_Interpreter_FOUND)
            add_test(NAME CheckCityBuilding_D3d12Panels
                COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/CityBuildingPanelReview.py"
                    "$<TARGET_FILE:Viewer>" "${city_closed}"
                    "${CMAKE_CURRENT_BINARY_DIR}/panel-review")
            set_tests_properties(CheckCityBuilding_D3d12Panels PROPERTIES
                FIXTURES_REQUIRED city_closed RUN_SERIAL TRUE TIMEOUT 240)
        endif()

        set(city_walkup "${CMAKE_CURRENT_BINARY_DIR}/city-walkup")
        add_test(NAME GenerateCityBuilding_Walkup
            COMMAND "${GEFS_CITY_BLENDER_EXECUTABLE}" --background --factory-startup
                --python-exit-code 1 --python "${PROJECT_SOURCE_DIR}/scripts/generate_city_building.py"
                -- --building-type walkup --floors 4 --out "${city_walkup}")
        set_tests_properties(GenerateCityBuilding_Walkup PROPERTIES FIXTURES_SETUP city_walkup)
        add_test(NAME WalkCityBuilding_Walkup COMMAND CityBuildingWalk "${city_walkup}" 25)
        set_tests_properties(WalkCityBuilding_Walkup PROPERTIES FIXTURES_REQUIRED city_walkup)
        add_test(NAME CheckCityBuilding_MixedBuildings
            COMMAND CityBuildingWalk "${city_closed}" --check-mixed-buildings "${city_walkup}")
        set_tests_properties(CheckCityBuilding_MixedBuildings
            PROPERTIES FIXTURES_REQUIRED "city_closed;city_walkup")
        add_test(NAME CheckCityBuilding_GeneratedVisibility
            COMMAND CityBuildingVisibilityTest "${city_closed}" "${city_walkup}")
        set_tests_properties(CheckCityBuilding_GeneratedVisibility
            PROPERTIES FIXTURES_REQUIRED "city_closed;city_walkup")

        foreach(profile masonry concrete)
            set(city_shop_units "${CMAKE_CURRENT_BINARY_DIR}/city-shop-units-${profile}")
            add_test(NAME GenerateCityBuilding_ShopUnits_${profile}
                COMMAND "${GEFS_CITY_BLENDER_EXECUTABLE}" --background --factory-startup
                    --python-exit-code 1 --python "${PROJECT_SOURCE_DIR}/scripts/generate_city_building.py"
                    -- --building-type mixed-use --profile ${profile}
                        --shop-trades produce books --street-doors open --out "${city_shop_units}")
            set_tests_properties(GenerateCityBuilding_ShopUnits_${profile}
                PROPERTIES FIXTURES_SETUP city_shop_units_${profile})
            add_test(NAME WalkCityBuilding_ShopUnits_${profile}
                COMMAND CityBuildingWalk "${city_shop_units}" 25)
            set_tests_properties(WalkCityBuilding_ShopUnits_${profile}
                PROPERTIES FIXTURES_REQUIRED city_shop_units_${profile})
            set(city_market "${CMAKE_CURRENT_BINARY_DIR}/city-market-${profile}")
            add_test(NAME GenerateCityBuilding_Market_${profile}
                COMMAND "${GEFS_CITY_BLENDER_EXECUTABLE}" --background --factory-startup
                    --python-exit-code 1 --python "${PROJECT_SOURCE_DIR}/scripts/generate_city_building.py"
                    -- --building-type market-hall --profile ${profile} --floors 2 --seed 17
                        --out "${city_market}")
            set_tests_properties(GenerateCityBuilding_Market_${profile}
                PROPERTIES FIXTURES_SETUP city_market_${profile})
            add_test(NAME CheckCityBuilding_MarketStream_${profile}
                COMMAND CityBuildingWalk "${city_market}" --check-two-floor-market-hall)
            add_test(NAME CheckCityBuilding_MarketRoute_${profile}
                COMMAND CityBuildingWalk "${city_market}" --check-market-route)
            set_tests_properties(CheckCityBuilding_MarketStream_${profile}
                CheckCityBuilding_MarketRoute_${profile}
                PROPERTIES FIXTURES_REQUIRED city_market_${profile})
            set(city_linear_market "${CMAKE_CURRENT_BINARY_DIR}/city-linear-market-${profile}")
            add_test(NAME GenerateCityBuilding_LinearMarket_${profile}
                COMMAND "${GEFS_CITY_BLENDER_EXECUTABLE}" --background --factory-startup
                    --python-exit-code 1 --python "${PROJECT_SOURCE_DIR}/scripts/generate_city_building.py"
                    -- --building-type market-hall --market-form linear --profile ${profile}
                        --floors 2 --seed 17 --street-doors closed --out "${city_linear_market}")
            set_tests_properties(GenerateCityBuilding_LinearMarket_${profile}
                PROPERTIES FIXTURES_SETUP city_linear_market_${profile})
            add_test(NAME CheckCityBuilding_LinearMarket_${profile}
                COMMAND CityBuildingWalk "${city_linear_market}" --check-market-linear)
            set_tests_properties(CheckCityBuilding_LinearMarket_${profile}
                PROPERTIES FIXTURES_REQUIRED city_linear_market_${profile})
        endforeach()
        add_test(NAME CheckCityBuilding_LinearMarketInstances
            COMMAND CityBuildingWalk "${CMAKE_CURRENT_BINARY_DIR}/city-linear-market-masonry"
                --check-market-linear-instances)
        set_tests_properties(CheckCityBuilding_LinearMarketInstances
            PROPERTIES FIXTURES_REQUIRED city_linear_market_masonry)
        set(city_linear_market_open "${CMAKE_CURRENT_BINARY_DIR}/city-linear-market-open")
        add_test(NAME GenerateCityBuilding_LinearMarketOpen
            COMMAND "${GEFS_CITY_BLENDER_EXECUTABLE}" --background --factory-startup
                --python-exit-code 1 --python "${PROJECT_SOURCE_DIR}/scripts/generate_city_building.py"
                -- --building-type market-hall --market-form linear --profile masonry
                    --floors 2 --seed 17 --street-doors open --out "${city_linear_market_open}")
        set_tests_properties(GenerateCityBuilding_LinearMarketOpen
            PROPERTIES FIXTURES_SETUP city_linear_market_open)
        add_test(NAME CheckCityBuilding_LinearMarketOpen
            COMMAND CityBuildingWalk "${city_linear_market_open}" --check-market-linear-open)
        set_tests_properties(CheckCityBuilding_LinearMarketOpen
            PROPERTIES FIXTURES_REQUIRED city_linear_market_open)
        set(city_market_closed "${CMAKE_CURRENT_BINARY_DIR}/city-market-closed")
        add_test(NAME GenerateCityBuilding_MarketClosed
            COMMAND "${GEFS_CITY_BLENDER_EXECUTABLE}" --background --factory-startup
                --python-exit-code 1 --python "${PROJECT_SOURCE_DIR}/scripts/generate_city_building.py"
                -- --building-type market-hall --profile masonry --floors 2 --seed 17
                    --street-doors closed --out "${city_market_closed}")
        set_tests_properties(GenerateCityBuilding_MarketClosed PROPERTIES FIXTURES_SETUP city_market_closed)
        add_test(NAME CheckCityBuilding_MarketInteractiveDoors
            COMMAND CityBuildingWalk "${city_market_closed}" --check-interactive-doors)
        add_test(NAME CheckCityBuilding_MarketInstances
            COMMAND CityBuildingWalk "${city_market_closed}" --check-building-instances)
        set_tests_properties(CheckCityBuilding_MarketInteractiveDoors CheckCityBuilding_MarketInstances
            PROPERTIES FIXTURES_REQUIRED city_market_closed)

        foreach(form wing compact)
            foreach(profile masonry concrete)
                set(city_library "${CMAKE_CURRENT_BINARY_DIR}/city-independent-library-${form}-${profile}")
                add_test(NAME GenerateCityBuilding_Library_${form}_${profile}
                    COMMAND "${GEFS_CITY_BLENDER_EXECUTABLE}" --background --factory-startup
                        --python-exit-code 1 --python "${PROJECT_SOURCE_DIR}/scripts/generate_city_building.py"
                        -- --building-type library-hall --library-form ${form}
                            --profile ${profile} --floors 2 --seed 17 --out "${city_library}")
                set_tests_properties(GenerateCityBuilding_Library_${form}_${profile}
                    PROPERTIES FIXTURES_SETUP city_library_${form}_${profile})
                add_test(NAME CheckCityBuilding_LibraryRoute_${form}_${profile}
                    COMMAND CityBuildingWalk "${city_library}" --check-library-route)
                set_tests_properties(CheckCityBuilding_LibraryRoute_${form}_${profile}
                    PROPERTIES FIXTURES_REQUIRED city_library_${form}_${profile})
            endforeach()
        endforeach()
        foreach(variant narrow_wing wide_wing wide_compact)
            if(variant STREQUAL "narrow_wing")
                set(form wing)
                set(width 14.4)
            elseif(variant STREQUAL "wide_wing")
                set(form wing)
                set(width 28.8)
            else()
                set(form compact)
                set(width 28.8)
            endif()
            set(city_library "${CMAKE_CURRENT_BINARY_DIR}/city-library-width-${variant}")
            add_test(NAME GenerateCityBuilding_LibraryWidth_${variant}
                COMMAND "${GEFS_CITY_BLENDER_EXECUTABLE}" --background --factory-startup
                    --python-exit-code 1 --python "${PROJECT_SOURCE_DIR}/scripts/generate_city_building.py"
                    -- --building-type library-hall --library-form ${form}
                        --library-width ${width} --lot-width ${width}
                        --profile masonry --floors 2 --seed 17 --out "${city_library}")
            set_tests_properties(GenerateCityBuilding_LibraryWidth_${variant}
                PROPERTIES FIXTURES_SETUP city_library_width_${variant})
            add_test(NAME CheckCityBuilding_LibraryWidth_${variant}
                COMMAND CityBuildingWalk "${city_library}" --check-library-route)
            set_tests_properties(CheckCityBuilding_LibraryWidth_${variant}
                PROPERTIES FIXTURES_REQUIRED city_library_width_${variant})
        endforeach()
        foreach(seed 0 1)
            set(city_library "${CMAKE_CURRENT_BINARY_DIR}/city-library-auto-${seed}")
            add_test(NAME GenerateCityBuilding_LibraryAuto_${seed}
                COMMAND "${GEFS_CITY_BLENDER_EXECUTABLE}" --background --factory-startup
                    --python-exit-code 1 --python "${PROJECT_SOURCE_DIR}/scripts/generate_city_building.py"
                    -- --building-type library-hall --library-form auto --lot-width 20
                        --profile masonry --floors 2 --seed ${seed} --out "${city_library}")
            set_tests_properties(GenerateCityBuilding_LibraryAuto_${seed}
                PROPERTIES FIXTURES_SETUP city_library_auto_${seed})
            add_test(NAME CheckCityBuilding_LibraryAuto_${seed}
                COMMAND CityBuildingWalk "${city_library}" --check-library-route)
            set_tests_properties(CheckCityBuilding_LibraryAuto_${seed}
                PROPERTIES FIXTURES_REQUIRED city_library_auto_${seed})
        endforeach()
        set(city_library_closed "${CMAKE_CURRENT_BINARY_DIR}/city-independent-library-closed")
        add_test(NAME GenerateCityBuilding_LibraryClosed
            COMMAND "${GEFS_CITY_BLENDER_EXECUTABLE}" --background --factory-startup
                --python-exit-code 1 --python "${PROJECT_SOURCE_DIR}/scripts/generate_city_building.py"
                -- --building-type library-hall --profile masonry --floors 2 --seed 17
                    --street-doors closed --out "${city_library_closed}")
        set_tests_properties(GenerateCityBuilding_LibraryClosed PROPERTIES FIXTURES_SETUP city_library_closed)
        add_test(NAME CheckCityBuilding_LibraryInteractiveDoors
            COMMAND CityBuildingWalk "${city_library_closed}" --check-library-closed)
        add_test(NAME CheckCityBuilding_LibraryInstances
            COMMAND CityBuildingWalk "${city_library_closed}" --check-library-instances)
        set_tests_properties(CheckCityBuilding_LibraryInteractiveDoors CheckCityBuilding_LibraryInstances
            PROPERTIES FIXTURES_REQUIRED city_library_closed)
        add_test(NAME CheckCityBuilding_PublicBuildingPair
            COMMAND CityBuildingWalk "${city_market_closed}" --check-public-building-pair "${city_library_closed}")
        set_tests_properties(CheckCityBuilding_PublicBuildingPair
            PROPERTIES FIXTURES_REQUIRED "city_market_closed;city_library_closed")

        set(city_baked "${CMAKE_CURRENT_BINARY_DIR}/city-baked")
        add_test(NAME GenerateCityBuilding_BakedLighting
            COMMAND "${GEFS_CITY_BLENDER_EXECUTABLE}" --background --factory-startup
                --python-exit-code 1 --python "${PROJECT_SOURCE_DIR}/scripts/generate_city_building.py"
                -- --street-doors closed --bake-lighting --bake-door-window --lightmap-size 512
                    --lightmap-samples 4 --out "${city_baked}")
        set_tests_properties(GenerateCityBuilding_BakedLighting PROPERTIES FIXTURES_SETUP city_baked)
        add_test(NAME CheckCityBuilding_BakedLighting
            COMMAND CityBuildingWalk "${city_baked}" --check-baked-lighting)
        set_tests_properties(CheckCityBuilding_BakedLighting PROPERTIES FIXTURES_REQUIRED city_baked)
        add_test(NAME CheckCityBuilding_LightmapDenoise
            COMMAND "${GEFS_CITY_BLENDER_EXECUTABLE}" --background --factory-startup
                --python-exit-code 1 --python "${CMAKE_CURRENT_SOURCE_DIR}/CityBuildingLightmapTest.py")

        foreach(variant masonry concrete masonry-shafts concrete-shafts)
            string(REGEX REPLACE "-shafts$" "" profile "${variant}")
            set(walk_options)
            if(variant MATCHES "-shafts$")
                set(exhaust roof-shafts)
                set(walk_options --require-rear-escape)
            else()
                set(exhaust sidewall)
            endif()
            if(profile STREQUAL "masonry")
                set(floors 4)
            else()
                set(floors 6)
            endif()
            set(city_output "${CMAKE_CURRENT_BINARY_DIR}/city-${variant}")
            add_test(NAME GenerateCityBuilding_${variant}
                COMMAND "${GEFS_CITY_BLENDER_EXECUTABLE}" --background --factory-startup
                    --python-exit-code 1 --python "${PROJECT_SOURCE_DIR}/scripts/generate_city_building.py"
                    -- --profile ${profile} --floors ${floors} --exhaust ${exhaust} --out "${city_output}")
            set_tests_properties(GenerateCityBuilding_${variant} PROPERTIES
                FIXTURES_SETUP city_${variant})
            add_test(NAME WalkCityBuilding_${variant}
                COMMAND CityBuildingWalk "${city_output}" 25 ${walk_options})
            set_tests_properties(WalkCityBuilding_${variant} PROPERTIES
                FIXTURES_REQUIRED city_${variant})
        endforeach()
    endif()
endif()
