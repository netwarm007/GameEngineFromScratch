# CircleCI baseline — steps

Machine-readable copy of the measured data (CSV in a fenced block).
Source: CircleCI v2 `/workflow/{id}/job` + v1.1 legacy `steps[].actions[].run_time_millis`.

```csv
pipeline,revision,job_number,job,step,seconds,status
1243,ffa66cbe,5972,build_linux,Spin up environment,0.4,success
1243,ffa66cbe,5972,build_linux,Preparing environment variables,0.0,success
1243,ffa66cbe,5972,build_linux,Install Dependencies,78.2,success
1243,ffa66cbe,5972,build_linux,Compute cache period,0.2,success
1243,ffa66cbe,5972,build_linux,Restoring cache,1.6,success
1243,ffa66cbe,5972,build_linux,Restoring cache,13.5,success
1243,ffa66cbe,5972,build_linux,restore repo,3.0,success
1243,ffa66cbe,5972,build_linux,Checkout code,3.6,success
1243,ffa66cbe,5972,build_linux,init submodules,3.7,success
1243,ffa66cbe,5972,build_linux,git gc,0.8,success
1243,ffa66cbe,5972,build_linux,Saving cache,0.1,success
1243,ffa66cbe,5972,build_linux,ISPC and C++ math regression,14.2,success
1243,ffa66cbe,5972,build_linux,Uploading test results,0.2,success
1243,ffa66cbe,5972,build_linux,Build Dependencies,106.7,success
1243,ffa66cbe,5972,build_linux,Build Engine,96.8,success
1243,ffa66cbe,5972,build_linux,Saving cache,0.1,success
1243,ffa66cbe,5972,build_linux,Cook Asset,26.8,success
1243,ffa66cbe,5972,build_linux,Test,102.8,success
1243,ffa66cbe,5972,build_linux,Uploading test results,0.2,success
1243,ffa66cbe,5972,build_linux,RHI selection diagnostics smoke,0.2,success
1243,ffa66cbe,5972,build_linux,Capture Viewer screenshot,61.2,success
1243,ffa66cbe,5972,build_linux,Viewer scene replacement regression,72.1,success
1243,ffa66cbe,5972,build_linux,Billiard physics regression and screenshots,45.5,success
1243,ffa66cbe,5972,build_linux,Viewer startup matrix and capture comparison,110.7,success
1243,ffa66cbe,5972,build_linux,Billiard per-backend startup matrix,92.2,success
1243,ffa66cbe,5972,build_linux,Uploading artifacts,0.2,success
1243,ffa66cbe,5972,build_linux,Cross-backend switch matrix,395.5,success
1243,ffa66cbe,5972,build_linux,Uploading artifacts,0.1,success
1243,ffa66cbe,5972,build_linux,Uploading artifacts,0.1,success
1243,ffa66cbe,5972,build_linux,Window geometry preservation under WM,12.3,success
1243,ffa66cbe,5972,build_linux,Coverage (llvm-cov),368.2,success
1243,ffa66cbe,5972,build_linux,Uploading artifacts,1.4,success
1243,ffa66cbe,5972,build_linux,Uploading artifacts,0.1,success
1243,ffa66cbe,5972,build_linux,Uploading artifacts,0.1,success
1243,ffa66cbe,5972,build_linux,Package,193.2,success
1243,ffa66cbe,5972,build_linux,Persisting to workspace,96.8,success
1243,ffa66cbe,5972,build_linux,Uploading artifacts,2.3,success
1243,ffa66cbe,5972,build_linux,Uploading artifacts,2.7,success
1243,ffa66cbe,5972,build_linux,Uploading artifacts,2.8,success
1243,ffa66cbe,5972,build_linux,Prepare Release dependency cache key,0.5,success
1243,ffa66cbe,5972,build_linux,Restoring cache,0.4,success
1243,ffa66cbe,5972,build_linux,Build dependencies (Release),0.4,success
1243,ffa66cbe,5972,build_linux,Saving cache,0.1,success
1243,ffa66cbe,5972,build_linux,Build Engine (Release),191.6,success
1243,ffa66cbe,5972,build_linux,Test (Release),9.9,success
1243,ffa66cbe,5973,build_windows,Spin up environment,0.9,success
1243,ffa66cbe,5973,build_windows,Preparing environment variables,0.1,success
1243,ffa66cbe,5973,build_windows,systeminfo,6.2,success
1243,ffa66cbe,5973,build_windows,Install CMake, Ninja, Flex and Bison,133.1,success
1243,ffa66cbe,5973,build_windows,Compute cache period,6.4,success
1243,ffa66cbe,5973,build_windows,Restoring cache,27.8,success
1243,ffa66cbe,5973,build_windows,Restoring cache,6.1,success
1243,ffa66cbe,5973,build_windows,restore repo,23.4,success
1243,ffa66cbe,5973,build_windows,Checkout code,6.0,success
1243,ffa66cbe,5973,build_windows,init submodules,38.3,success
1243,ffa66cbe,5973,build_windows,git gc,5.3,success
1243,ffa66cbe,5973,build_windows,Saving cache,0.2,success
1243,ffa66cbe,5973,build_windows,ISPC and C++ math regression,43.8,success
1243,ffa66cbe,5973,build_windows,Uploading test results,0.7,success
1243,ffa66cbe,5973,build_windows,Prepare Windows dependency cache key,5.0,success
1243,ffa66cbe,5973,build_windows,Restoring cache,1.4,success
1243,ffa66cbe,5973,build_windows,Restore Windows dependency files,4.7,success
1243,ffa66cbe,5973,build_windows,Prepare ImGui backends,4.4,success
1243,ffa66cbe,5973,build_windows,Build crossguid,3.8,success
1243,ffa66cbe,5973,build_windows,Build OpenGEX,3.8,success
1243,ffa66cbe,5973,build_windows,Build zlib,3.8,success
1243,ffa66cbe,5973,build_windows,Build Bullet,4.1,success
1243,ffa66cbe,5973,build_windows,Build glslang,3.8,success
1243,ffa66cbe,5973,build_windows,Build SPIRV-Cross,3.8,success
1243,ffa66cbe,5973,build_windows,Build ISPC texture compressor,3.8,success
1243,ffa66cbe,5973,build_windows,Build OpenAL,3.8,success
1243,ffa66cbe,5973,build_windows,Prepare Windows dependency cache,4.0,success
1243,ffa66cbe,5973,build_windows,Saving cache,0.2,success
1243,ffa66cbe,5973,build_windows,Build Engine,298.8,success
1243,ffa66cbe,5973,build_windows,Cook Asset,121.8,success
1243,ffa66cbe,5973,build_windows,Package,931.0,success
1243,ffa66cbe,5973,build_windows,Persisting to workspace,126.0,success
1243,ffa66cbe,5973,build_windows,Uploading artifacts,3.6,success
1243,ffa66cbe,5973,build_windows,Restoring cache,1.2,success
1243,ffa66cbe,5973,build_windows,Build Windows dependencies (Release),4.3,success
1243,ffa66cbe,5973,build_windows,Saving cache,0.2,success
1243,ffa66cbe,5973,build_windows,Build Engine (Release),187.0,success
1243,ffa66cbe,5973,build_windows,Saving cache,0.4,success
1243,ffa66cbe,5973,build_windows,Capture Viewer baseline for matrix comparison,50.2,success
1243,ffa66cbe,5973,build_windows,Archive build (Debug) for workspace transfer,66.7,success
1243,ffa66cbe,5973,build_windows,Persisting to workspace,664.8,success
1243,ffa66cbe,5973,build_windows,Persisting to workspace,0.5,success
1243,ffa66cbe,5973,build_windows,Archive build-release for workspace transfer,12.9,success
1243,ffa66cbe,5973,build_windows,Persisting to workspace,169.4,success
1243,ffa66cbe,5974,windows_matrix_reconstruct_billiard-vulkan,Spin up environment,1.8,success
1243,ffa66cbe,5974,windows_matrix_reconstruct_billiard-vulkan,Preparing environment variables,0.1,success
1243,ffa66cbe,5974,windows_matrix_reconstruct_billiard-vulkan,Install CMake and Ninja,63.6,success
1243,ffa66cbe,5974,windows_matrix_reconstruct_billiard-vulkan,Compute cache period,4.1,success
1243,ffa66cbe,5974,windows_matrix_reconstruct_billiard-vulkan,Restoring cache,14.6,success
1243,ffa66cbe,5974,windows_matrix_reconstruct_billiard-vulkan,restore repo,13.3,success
1243,ffa66cbe,5974,windows_matrix_reconstruct_billiard-vulkan,Checkout code,6.5,success
1243,ffa66cbe,5974,windows_matrix_reconstruct_billiard-vulkan,init submodules,25.3,success
1243,ffa66cbe,5974,windows_matrix_reconstruct_billiard-vulkan,Attaching workspace,817.3,success
1243,ffa66cbe,5974,windows_matrix_reconstruct_billiard-vulkan,Unpack build archive when present,65.7,success
1243,ffa66cbe,5974,windows_matrix_reconstruct_billiard-vulkan,Restoring cache,2.3,success
1243,ffa66cbe,5974,windows_matrix_reconstruct_billiard-vulkan,Restore Windows dependency files,4.5,success
1243,ffa66cbe,5974,windows_matrix_reconstruct_billiard-vulkan,Install matrix tooling (retried),37.2,success
1243,ffa66cbe,5974,windows_matrix_reconstruct_billiard-vulkan,Restoring cache,2.5,success
1243,ffa66cbe,5974,windows_matrix_reconstruct_billiard-vulkan,Stage Mesa software drivers,3.4,success
1243,ffa66cbe,5974,windows_matrix_reconstruct_billiard-vulkan,Saving cache,0.2,success
1243,ffa66cbe,5974,windows_matrix_reconstruct_billiard-vulkan,Deploy Mesa drivers and lavapipe ICDs,4.0,success
1243,ffa66cbe,5974,windows_matrix_reconstruct_billiard-vulkan,Same-backend billiard reconstruction (vulkan),144.1,success
1243,ffa66cbe,5974,windows_matrix_reconstruct_billiard-vulkan,Uploading artifacts,0.7,success
1243,ffa66cbe,5975,windows_matrix_physics-vulkan,Spin up environment,1.9,success
1243,ffa66cbe,5975,windows_matrix_physics-vulkan,Preparing environment variables,0.1,success
1243,ffa66cbe,5975,windows_matrix_physics-vulkan,Install CMake and Ninja,63.6,success
1243,ffa66cbe,5975,windows_matrix_physics-vulkan,Compute cache period,4.1,success
1243,ffa66cbe,5975,windows_matrix_physics-vulkan,Restoring cache,12.3,success
1243,ffa66cbe,5975,windows_matrix_physics-vulkan,restore repo,13.9,success
1243,ffa66cbe,5975,windows_matrix_physics-vulkan,Checkout code,6.0,success
1243,ffa66cbe,5975,windows_matrix_physics-vulkan,init submodules,25.0,success
1243,ffa66cbe,5975,windows_matrix_physics-vulkan,Attaching workspace,824.0,success
1243,ffa66cbe,5975,windows_matrix_physics-vulkan,Unpack build archive when present,61.8,success
1243,ffa66cbe,5975,windows_matrix_physics-vulkan,Restoring cache,1.8,success
1243,ffa66cbe,5975,windows_matrix_physics-vulkan,Restore Windows dependency files,4.5,success
1243,ffa66cbe,5975,windows_matrix_physics-vulkan,Install matrix tooling (retried),41.5,success
1243,ffa66cbe,5975,windows_matrix_physics-vulkan,Restoring cache,2.4,success
1243,ffa66cbe,5975,windows_matrix_physics-vulkan,Stage Mesa software drivers,3.4,success
1243,ffa66cbe,5975,windows_matrix_physics-vulkan,Saving cache,0.2,success
1243,ffa66cbe,5975,windows_matrix_physics-vulkan,Deploy Mesa drivers and lavapipe ICDs,4.0,success
1243,ffa66cbe,5975,windows_matrix_physics-vulkan,Billiard startup matrix (vulkan),129.8,success
1243,ffa66cbe,5975,windows_matrix_physics-vulkan,Uploading artifacts,0.6,success
1243,ffa66cbe,5976,windows_matrix_physics-opengl,Spin up environment,1.8,success
1243,ffa66cbe,5976,windows_matrix_physics-opengl,Preparing environment variables,0.1,success
1243,ffa66cbe,5976,windows_matrix_physics-opengl,Install CMake and Ninja,63.4,success
1243,ffa66cbe,5976,windows_matrix_physics-opengl,Compute cache period,4.2,success
1243,ffa66cbe,5976,windows_matrix_physics-opengl,Restoring cache,12.5,success
1243,ffa66cbe,5976,windows_matrix_physics-opengl,restore repo,13.3,success
1243,ffa66cbe,5976,windows_matrix_physics-opengl,Checkout code,6.5,success
1243,ffa66cbe,5976,windows_matrix_physics-opengl,init submodules,26.0,success
1243,ffa66cbe,5976,windows_matrix_physics-opengl,Attaching workspace,828.4,success
1243,ffa66cbe,5976,windows_matrix_physics-opengl,Unpack build archive when present,63.3,success
1243,ffa66cbe,5976,windows_matrix_physics-opengl,Restoring cache,1.8,success
1243,ffa66cbe,5976,windows_matrix_physics-opengl,Restore Windows dependency files,4.5,success
1243,ffa66cbe,5976,windows_matrix_physics-opengl,Install matrix tooling (retried),40.4,success
1243,ffa66cbe,5976,windows_matrix_physics-opengl,Restoring cache,2.0,success
1243,ffa66cbe,5976,windows_matrix_physics-opengl,Stage Mesa software drivers,3.5,success
1243,ffa66cbe,5976,windows_matrix_physics-opengl,Saving cache,0.3,success
1243,ffa66cbe,5976,windows_matrix_physics-opengl,Deploy Mesa drivers and lavapipe ICDs,4.3,success
1243,ffa66cbe,5976,windows_matrix_physics-opengl,Billiard startup matrix (opengl),135.9,success
1243,ffa66cbe,5976,windows_matrix_physics-opengl,Uploading artifacts,0.7,success
1243,ffa66cbe,5977,windows_matrix_switch_billiard-d3d12-opengl,Spin up environment,1.7,success
1243,ffa66cbe,5977,windows_matrix_switch_billiard-d3d12-opengl,Preparing environment variables,0.1,success
1243,ffa66cbe,5977,windows_matrix_switch_billiard-d3d12-opengl,Install CMake and Ninja,63.1,success
1243,ffa66cbe,5977,windows_matrix_switch_billiard-d3d12-opengl,Compute cache period,4.1,success
1243,ffa66cbe,5977,windows_matrix_switch_billiard-d3d12-opengl,Restoring cache,16.4,success
1243,ffa66cbe,5977,windows_matrix_switch_billiard-d3d12-opengl,restore repo,13.3,success
1243,ffa66cbe,5977,windows_matrix_switch_billiard-d3d12-opengl,Checkout code,5.8,success
1243,ffa66cbe,5977,windows_matrix_switch_billiard-d3d12-opengl,init submodules,24.8,success
1243,ffa66cbe,5977,windows_matrix_switch_billiard-d3d12-opengl,Attaching workspace,816.9,success
1243,ffa66cbe,5977,windows_matrix_switch_billiard-d3d12-opengl,Unpack build archive when present,65.4,success
1243,ffa66cbe,5977,windows_matrix_switch_billiard-d3d12-opengl,Restoring cache,1.9,success
1243,ffa66cbe,5977,windows_matrix_switch_billiard-d3d12-opengl,Restore Windows dependency files,4.6,success
1243,ffa66cbe,5977,windows_matrix_switch_billiard-d3d12-opengl,Install matrix tooling (retried),36.3,success
1243,ffa66cbe,5977,windows_matrix_switch_billiard-d3d12-opengl,Restoring cache,2.5,success
1243,ffa66cbe,5977,windows_matrix_switch_billiard-d3d12-opengl,Stage Mesa software drivers,3.4,success
1243,ffa66cbe,5977,windows_matrix_switch_billiard-d3d12-opengl,Saving cache,0.2,success
1243,ffa66cbe,5977,windows_matrix_switch_billiard-d3d12-opengl,Deploy Mesa drivers and lavapipe ICDs,4.2,success
1243,ffa66cbe,5977,windows_matrix_switch_billiard-d3d12-opengl,Cross-backend billiard switch (d3d12-opengl),92.4,success
1243,ffa66cbe,5977,windows_matrix_switch_billiard-d3d12-opengl,Uploading artifacts,0.6,success
1243,ffa66cbe,5978,windows_matrix_switch_billiard-opengl-vulkan,Spin up environment,2.1,success
1243,ffa66cbe,5978,windows_matrix_switch_billiard-opengl-vulkan,Preparing environment variables,0.1,success
1243,ffa66cbe,5978,windows_matrix_switch_billiard-opengl-vulkan,Install CMake and Ninja,67.2,success
1243,ffa66cbe,5978,windows_matrix_switch_billiard-opengl-vulkan,Compute cache period,4.6,success
1243,ffa66cbe,5978,windows_matrix_switch_billiard-opengl-vulkan,Restoring cache,13.1,success
1243,ffa66cbe,5978,windows_matrix_switch_billiard-opengl-vulkan,restore repo,17.2,success
1243,ffa66cbe,5978,windows_matrix_switch_billiard-opengl-vulkan,Checkout code,3.7,success
1243,ffa66cbe,5978,windows_matrix_switch_billiard-opengl-vulkan,init submodules,29.7,success
1243,ffa66cbe,5978,windows_matrix_switch_billiard-opengl-vulkan,Attaching workspace,844.8,success
1243,ffa66cbe,5978,windows_matrix_switch_billiard-opengl-vulkan,Unpack build archive when present,67.6,success
1243,ffa66cbe,5978,windows_matrix_switch_billiard-opengl-vulkan,Restoring cache,2.0,success
1243,ffa66cbe,5978,windows_matrix_switch_billiard-opengl-vulkan,Restore Windows dependency files,4.8,success
1243,ffa66cbe,5978,windows_matrix_switch_billiard-opengl-vulkan,Install matrix tooling (retried),38.8,success
1243,ffa66cbe,5978,windows_matrix_switch_billiard-opengl-vulkan,Restoring cache,2.7,success
1243,ffa66cbe,5978,windows_matrix_switch_billiard-opengl-vulkan,Stage Mesa software drivers,3.8,success
1243,ffa66cbe,5978,windows_matrix_switch_billiard-opengl-vulkan,Saving cache,0.2,success
1243,ffa66cbe,5978,windows_matrix_switch_billiard-opengl-vulkan,Deploy Mesa drivers and lavapipe ICDs,4.5,success
1243,ffa66cbe,5978,windows_matrix_switch_billiard-opengl-vulkan,Cross-backend billiard switch (opengl-vulkan),204.9,success
1243,ffa66cbe,5978,windows_matrix_switch_billiard-opengl-vulkan,Uploading artifacts,0.7,success
1243,ffa66cbe,5979,windows_matrix_reconstruct_billiard-d3d12,Spin up environment,3.9,success
1243,ffa66cbe,5979,windows_matrix_reconstruct_billiard-d3d12,Preparing environment variables,0.1,success
1243,ffa66cbe,5979,windows_matrix_reconstruct_billiard-d3d12,Install CMake and Ninja,68.3,success
1243,ffa66cbe,5979,windows_matrix_reconstruct_billiard-d3d12,Compute cache period,4.8,success
1243,ffa66cbe,5979,windows_matrix_reconstruct_billiard-d3d12,Restoring cache,13.6,success
1243,ffa66cbe,5979,windows_matrix_reconstruct_billiard-d3d12,restore repo,16.6,success
1243,ffa66cbe,5979,windows_matrix_reconstruct_billiard-d3d12,Checkout code,3.4,success
1243,ffa66cbe,5979,windows_matrix_reconstruct_billiard-d3d12,init submodules,31.3,success
1243,ffa66cbe,5979,windows_matrix_reconstruct_billiard-d3d12,Attaching workspace,831.4,success
1243,ffa66cbe,5979,windows_matrix_reconstruct_billiard-d3d12,Unpack build archive when present,72.9,success
1243,ffa66cbe,5979,windows_matrix_reconstruct_billiard-d3d12,Restoring cache,3.9,success
1243,ffa66cbe,5979,windows_matrix_reconstruct_billiard-d3d12,Restore Windows dependency files,5.2,success
1243,ffa66cbe,5979,windows_matrix_reconstruct_billiard-d3d12,Install matrix tooling (retried),46.8,success
1243,ffa66cbe,5979,windows_matrix_reconstruct_billiard-d3d12,Restoring cache,2.7,success
1243,ffa66cbe,5979,windows_matrix_reconstruct_billiard-d3d12,Stage Mesa software drivers,3.9,success
1243,ffa66cbe,5979,windows_matrix_reconstruct_billiard-d3d12,Saving cache,0.2,success
1243,ffa66cbe,5979,windows_matrix_reconstruct_billiard-d3d12,Deploy Mesa drivers and lavapipe ICDs,4.8,success
1243,ffa66cbe,5979,windows_matrix_reconstruct_billiard-d3d12,Same-backend billiard reconstruction (d3d12),115.3,success
1243,ffa66cbe,5979,windows_matrix_reconstruct_billiard-d3d12,Uploading artifacts,0.6,success
1243,ffa66cbe,5980,windows_unit_debug,Spin up environment,3.8,success
1243,ffa66cbe,5980,windows_unit_debug,Preparing environment variables,0.1,success
1243,ffa66cbe,5980,windows_unit_debug,Install CMake and Ninja,67.3,success
1243,ffa66cbe,5980,windows_unit_debug,Compute cache period,4.6,success
1243,ffa66cbe,5980,windows_unit_debug,Restoring cache,14.0,success
1243,ffa66cbe,5980,windows_unit_debug,restore repo,17.6,success
1243,ffa66cbe,5980,windows_unit_debug,Checkout code,6.1,success
1243,ffa66cbe,5980,windows_unit_debug,init submodules,30.5,success
1243,ffa66cbe,5980,windows_unit_debug,Attaching workspace,863.4,success
1243,ffa66cbe,5980,windows_unit_debug,Unpack build archive when present,66.4,success
1243,ffa66cbe,5980,windows_unit_debug,Restoring cache,2.1,success
1243,ffa66cbe,5980,windows_unit_debug,Restore Windows dependency files,4.8,success
1243,ffa66cbe,5980,windows_unit_debug,Test (unit, Debug),155.5,success
1243,ffa66cbe,5980,windows_unit_debug,Uploading test results,0.4,success
1243,ffa66cbe,5981,windows_matrix_switch_viewer,Spin up environment,3.8,success
1243,ffa66cbe,5981,windows_matrix_switch_viewer,Preparing environment variables,0.1,success
1243,ffa66cbe,5981,windows_matrix_switch_viewer,Install CMake and Ninja,67.3,success
1243,ffa66cbe,5981,windows_matrix_switch_viewer,Compute cache period,4.7,success
1243,ffa66cbe,5981,windows_matrix_switch_viewer,Restoring cache,14.2,success
1243,ffa66cbe,5981,windows_matrix_switch_viewer,restore repo,17.6,success
1243,ffa66cbe,5981,windows_matrix_switch_viewer,Checkout code,3.2,success
1243,ffa66cbe,5981,windows_matrix_switch_viewer,init submodules,31.4,success
1243,ffa66cbe,5981,windows_matrix_switch_viewer,Attaching workspace,841.6,success
1243,ffa66cbe,5981,windows_matrix_switch_viewer,Unpack build archive when present,69.6,success
1243,ffa66cbe,5981,windows_matrix_switch_viewer,Restoring cache,1.9,success
1243,ffa66cbe,5981,windows_matrix_switch_viewer,Restore Windows dependency files,4.8,success
1243,ffa66cbe,5981,windows_matrix_switch_viewer,Install matrix tooling (retried),54.8,success
1243,ffa66cbe,5981,windows_matrix_switch_viewer,Restoring cache,2.6,success
1243,ffa66cbe,5981,windows_matrix_switch_viewer,Stage Mesa software drivers,3.8,success
1243,ffa66cbe,5981,windows_matrix_switch_viewer,Saving cache,0.2,success
1243,ffa66cbe,5981,windows_matrix_switch_viewer,Deploy Mesa drivers and lavapipe ICDs,4.6,success
1243,ffa66cbe,5981,windows_matrix_switch_viewer,Cross-backend switch matrix viewer and preflight,450.5,success
1243,ffa66cbe,5981,windows_matrix_switch_viewer,Uploading artifacts,0.8,success
1243,ffa66cbe,5982,windows_matrix_switch_billiard-d3d12-vulkan,Spin up environment,4.0,success
1243,ffa66cbe,5982,windows_matrix_switch_billiard-d3d12-vulkan,Preparing environment variables,0.1,success
1243,ffa66cbe,5982,windows_matrix_switch_billiard-d3d12-vulkan,Install CMake and Ninja,69.0,success
1243,ffa66cbe,5982,windows_matrix_switch_billiard-d3d12-vulkan,Compute cache period,4.8,success
1243,ffa66cbe,5982,windows_matrix_switch_billiard-d3d12-vulkan,Restoring cache,14.8,success
1243,ffa66cbe,5982,windows_matrix_switch_billiard-d3d12-vulkan,restore repo,16.4,success
1243,ffa66cbe,5982,windows_matrix_switch_billiard-d3d12-vulkan,Checkout code,2.7,success
1243,ffa66cbe,5982,windows_matrix_switch_billiard-d3d12-vulkan,init submodules,30.6,success
1243,ffa66cbe,5982,windows_matrix_switch_billiard-d3d12-vulkan,Attaching workspace,825.2,success
1243,ffa66cbe,5982,windows_matrix_switch_billiard-d3d12-vulkan,Unpack build archive when present,75.4,success
1243,ffa66cbe,5982,windows_matrix_switch_billiard-d3d12-vulkan,Restoring cache,2.6,success
1243,ffa66cbe,5982,windows_matrix_switch_billiard-d3d12-vulkan,Restore Windows dependency files,4.8,success
1243,ffa66cbe,5982,windows_matrix_switch_billiard-d3d12-vulkan,Install matrix tooling (retried),40.2,success
1243,ffa66cbe,5982,windows_matrix_switch_billiard-d3d12-vulkan,Restoring cache,3.4,success
1243,ffa66cbe,5982,windows_matrix_switch_billiard-d3d12-vulkan,Stage Mesa software drivers,3.9,success
1243,ffa66cbe,5982,windows_matrix_switch_billiard-d3d12-vulkan,Saving cache,0.3,success
1243,ffa66cbe,5982,windows_matrix_switch_billiard-d3d12-vulkan,Deploy Mesa drivers and lavapipe ICDs,4.6,success
1243,ffa66cbe,5982,windows_matrix_switch_billiard-d3d12-vulkan,Cross-backend billiard switch (d3d12-vulkan),151.0,success
1243,ffa66cbe,5982,windows_matrix_switch_billiard-d3d12-vulkan,Uploading artifacts,0.5,success
1243,ffa66cbe,5983,windows_matrix_startup,Spin up environment,3.8,success
1243,ffa66cbe,5983,windows_matrix_startup,Preparing environment variables,0.1,success
1243,ffa66cbe,5983,windows_matrix_startup,Install CMake and Ninja,66.7,success
1243,ffa66cbe,5983,windows_matrix_startup,Compute cache period,4.6,success
1243,ffa66cbe,5983,windows_matrix_startup,Restoring cache,12.9,success
1243,ffa66cbe,5983,windows_matrix_startup,restore repo,16.3,success
1243,ffa66cbe,5983,windows_matrix_startup,Checkout code,2.7,success
1243,ffa66cbe,5983,windows_matrix_startup,init submodules,29.2,success
1243,ffa66cbe,5983,windows_matrix_startup,Attaching workspace,836.0,success
1243,ffa66cbe,5983,windows_matrix_startup,Unpack build archive when present,69.8,success
1243,ffa66cbe,5983,windows_matrix_startup,Restoring cache,1.9,success
1243,ffa66cbe,5983,windows_matrix_startup,Restore Windows dependency files,4.8,success
1243,ffa66cbe,5983,windows_matrix_startup,Install matrix tooling (retried),38.5,success
1243,ffa66cbe,5983,windows_matrix_startup,Restoring cache,2.6,success
1243,ffa66cbe,5983,windows_matrix_startup,Stage Mesa software drivers,3.8,success
1243,ffa66cbe,5983,windows_matrix_startup,Saving cache,0.2,success
1243,ffa66cbe,5983,windows_matrix_startup,Deploy Mesa drivers and lavapipe ICDs,4.8,success
1243,ffa66cbe,5983,windows_matrix_startup,Viewer startup matrix and capture comparison,151.1,success
1243,ffa66cbe,5983,windows_matrix_startup,Uploading artifacts,0.8,success
1243,ffa66cbe,5984,windows_regression,Spin up environment,3.9,success
1243,ffa66cbe,5984,windows_regression,Preparing environment variables,0.1,success
1243,ffa66cbe,5984,windows_regression,Install CMake and Ninja,67.4,success
1243,ffa66cbe,5984,windows_regression,Compute cache period,4.5,success
1243,ffa66cbe,5984,windows_regression,Restoring cache,62.4,success
1243,ffa66cbe,5984,windows_regression,restore repo,14.3,success
1243,ffa66cbe,5984,windows_regression,Checkout code,6.2,success
1243,ffa66cbe,5984,windows_regression,init submodules,28.1,success
1243,ffa66cbe,5984,windows_regression,Attaching workspace,853.3,success
1243,ffa66cbe,5984,windows_regression,Unpack build archive when present,64.8,success
1243,ffa66cbe,5984,windows_regression,Restoring cache,2.0,success
1243,ffa66cbe,5984,windows_regression,Restore Windows dependency files,4.7,success
1243,ffa66cbe,5984,windows_regression,Unpack build-release archive,17.2,success
1243,ffa66cbe,5984,windows_regression,Test (Release),146.1,success
1243,ffa66cbe,5984,windows_regression,Uploading test results,0.5,success
1243,ffa66cbe,5984,windows_regression,Capture Viewer screenshot,49.9,success
1243,ffa66cbe,5984,windows_regression,Viewer scene replacement regression,72.1,success
1243,ffa66cbe,5984,windows_regression,Billiard physics regression and screenshots,97.7,success
1243,ffa66cbe,5984,windows_regression,RHI selection diagnostics smoke,4.0,success
1243,ffa66cbe,5984,windows_regression,Uploading artifacts,0.6,success
1243,ffa66cbe,5984,windows_regression,Uploading artifacts,0.4,success
1243,ffa66cbe,5985,windows_matrix_physics-d3d12,Spin up environment,1.7,success
1243,ffa66cbe,5985,windows_matrix_physics-d3d12,Preparing environment variables,0.1,success
1243,ffa66cbe,5985,windows_matrix_physics-d3d12,Install CMake and Ninja,63.1,success
1243,ffa66cbe,5985,windows_matrix_physics-d3d12,Compute cache period,4.1,success
1243,ffa66cbe,5985,windows_matrix_physics-d3d12,Restoring cache,14.1,success
1243,ffa66cbe,5985,windows_matrix_physics-d3d12,restore repo,13.2,success
1243,ffa66cbe,5985,windows_matrix_physics-d3d12,Checkout code,2.9,success
1243,ffa66cbe,5985,windows_matrix_physics-d3d12,init submodules,26.5,success
1243,ffa66cbe,5985,windows_matrix_physics-d3d12,Attaching workspace,823.0,success
1243,ffa66cbe,5985,windows_matrix_physics-d3d12,Unpack build archive when present,64.2,success
1243,ffa66cbe,5985,windows_matrix_physics-d3d12,Restoring cache,1.9,success
1243,ffa66cbe,5985,windows_matrix_physics-d3d12,Restore Windows dependency files,4.5,success
1243,ffa66cbe,5985,windows_matrix_physics-d3d12,Install matrix tooling (retried),39.1,success
1243,ffa66cbe,5985,windows_matrix_physics-d3d12,Restoring cache,2.2,success
1243,ffa66cbe,5985,windows_matrix_physics-d3d12,Stage Mesa software drivers,3.4,success
1243,ffa66cbe,5985,windows_matrix_physics-d3d12,Saving cache,0.2,success
1243,ffa66cbe,5985,windows_matrix_physics-d3d12,Deploy Mesa drivers and lavapipe ICDs,4.0,success
1243,ffa66cbe,5985,windows_matrix_physics-d3d12,Billiard startup matrix (d3d12),85.7,success
1243,ffa66cbe,5985,windows_matrix_physics-d3d12,Uploading artifacts,0.6,success
1243,ffa66cbe,5986,windows_matrix_reconstruct_viewer,Spin up environment,3.8,success
1243,ffa66cbe,5986,windows_matrix_reconstruct_viewer,Preparing environment variables,0.1,success
1243,ffa66cbe,5986,windows_matrix_reconstruct_viewer,Install CMake and Ninja,67.2,success
1243,ffa66cbe,5986,windows_matrix_reconstruct_viewer,Compute cache period,4.6,success
1243,ffa66cbe,5986,windows_matrix_reconstruct_viewer,Restoring cache,13.0,success
1243,ffa66cbe,5986,windows_matrix_reconstruct_viewer,restore repo,15.8,success
1243,ffa66cbe,5986,windows_matrix_reconstruct_viewer,Checkout code,3.7,success
1243,ffa66cbe,5986,windows_matrix_reconstruct_viewer,init submodules,31.3,success
1243,ffa66cbe,5986,windows_matrix_reconstruct_viewer,Attaching workspace,852.5,success
1243,ffa66cbe,5986,windows_matrix_reconstruct_viewer,Unpack build archive when present,68.3,success
1243,ffa66cbe,5986,windows_matrix_reconstruct_viewer,Restoring cache,2.5,success
1243,ffa66cbe,5986,windows_matrix_reconstruct_viewer,Restore Windows dependency files,4.8,success
1243,ffa66cbe,5986,windows_matrix_reconstruct_viewer,Install matrix tooling (retried),39.1,success
1243,ffa66cbe,5986,windows_matrix_reconstruct_viewer,Restoring cache,2.6,success
1243,ffa66cbe,5986,windows_matrix_reconstruct_viewer,Stage Mesa software drivers,3.7,success
1243,ffa66cbe,5986,windows_matrix_reconstruct_viewer,Saving cache,0.2,success
1243,ffa66cbe,5986,windows_matrix_reconstruct_viewer,Deploy Mesa drivers and lavapipe ICDs,4.7,success
1243,ffa66cbe,5986,windows_matrix_reconstruct_viewer,Same-backend viewer reconstruction matrix,168.4,success
1243,ffa66cbe,5986,windows_matrix_reconstruct_viewer,Uploading artifacts,0.7,success
1243,ffa66cbe,5987,windows_matrix_reconstruct_billiard-opengl,Spin up environment,2.2,success
1243,ffa66cbe,5987,windows_matrix_reconstruct_billiard-opengl,Preparing environment variables,0.1,success
1243,ffa66cbe,5987,windows_matrix_reconstruct_billiard-opengl,Install CMake and Ninja,64.4,success
1243,ffa66cbe,5987,windows_matrix_reconstruct_billiard-opengl,Compute cache period,4.2,success
1243,ffa66cbe,5987,windows_matrix_reconstruct_billiard-opengl,Restoring cache,11.3,success
1243,ffa66cbe,5987,windows_matrix_reconstruct_billiard-opengl,restore repo,15.6,success
1243,ffa66cbe,5987,windows_matrix_reconstruct_billiard-opengl,Checkout code,2.7,success
1243,ffa66cbe,5987,windows_matrix_reconstruct_billiard-opengl,init submodules,33.8,success
1243,ffa66cbe,5987,windows_matrix_reconstruct_billiard-opengl,Attaching workspace,819.1,success
1243,ffa66cbe,5987,windows_matrix_reconstruct_billiard-opengl,Unpack build archive when present,64.9,success
1243,ffa66cbe,5987,windows_matrix_reconstruct_billiard-opengl,Restoring cache,2.0,success
1243,ffa66cbe,5987,windows_matrix_reconstruct_billiard-opengl,Restore Windows dependency files,4.6,success
1243,ffa66cbe,5987,windows_matrix_reconstruct_billiard-opengl,Install matrix tooling (retried),41.0,success
1243,ffa66cbe,5987,windows_matrix_reconstruct_billiard-opengl,Restoring cache,2.3,success
1243,ffa66cbe,5987,windows_matrix_reconstruct_billiard-opengl,Stage Mesa software drivers,3.4,success
1243,ffa66cbe,5987,windows_matrix_reconstruct_billiard-opengl,Saving cache,0.2,success
1243,ffa66cbe,5987,windows_matrix_reconstruct_billiard-opengl,Deploy Mesa drivers and lavapipe ICDs,4.0,success
1243,ffa66cbe,5987,windows_matrix_reconstruct_billiard-opengl,Same-backend billiard reconstruction (opengl),144.9,success
1243,ffa66cbe,5987,windows_matrix_reconstruct_billiard-opengl,Uploading artifacts,0.5,success
1243,ffa66cbe,5988,build_macos,Spin up environment,1.5,success
1243,ffa66cbe,5988,build_macos,Preparing environment variables,0.1,success
1243,ffa66cbe,5988,build_macos,Compute cache period,0.4,success
1243,ffa66cbe,5988,build_macos,Restoring cache,32.8,success
1243,ffa66cbe,5988,build_macos,restore repo,2.3,success
1243,ffa66cbe,5988,build_macos,Checkout code,1.8,success
1243,ffa66cbe,5988,build_macos,init submodules,4.0,success
1243,ffa66cbe,5988,build_macos,git gc,0.6,success
1243,ffa66cbe,5988,build_macos,Saving cache,0.2,success
1243,ffa66cbe,5988,build_macos,Install Dependencies via Homebrew,13.9,success
1243,ffa66cbe,5988,build_macos,Restoring cache,4.3,success
1243,ffa66cbe,5988,build_macos,ISPC and C++ math regression,7.1,success
1243,ffa66cbe,5988,build_macos,Uploading test results,0.4,success
1243,ffa66cbe,5988,build_macos,Build Dependencies,29.6,success
1243,ffa66cbe,5988,build_macos,Build Engine,41.1,success
1243,ffa66cbe,5988,build_macos,Saving cache,0.2,success
1243,ffa66cbe,5988,build_macos,Cook Asset,29.2,success
1243,ffa66cbe,5988,build_macos,Test,29.2,success
1243,ffa66cbe,5988,build_macos,Uploading test results,0.4,success
1243,ffa66cbe,5988,build_macos,Capture Viewer screenshot,15.5,success
1243,ffa66cbe,5988,build_macos,Viewer scene replacement regression,15.5,success
1243,ffa66cbe,5988,build_macos,Billiard physics regression and screenshot,5.4,success
1243,ffa66cbe,5988,build_macos,Viewer startup matrix and capture comparison,98.9,success
1243,ffa66cbe,5988,build_macos,Billiard per-backend startup matrix,21.5,success
1243,ffa66cbe,5988,build_macos,Same-backend reconstruction matrix,124.8,success
1243,ffa66cbe,5988,build_macos,Uploading artifacts,0.6,success
1243,ffa66cbe,5988,build_macos,Uploading artifacts,0.3,success
1243,ffa66cbe,5988,build_macos,Cross-backend switch matrix,178.0,success
1243,ffa66cbe,5988,build_macos,Uploading artifacts,0.5,success
1243,ffa66cbe,5988,build_macos,Uploading artifacts,0.2,success
1243,ffa66cbe,5988,build_macos,RHI selection diagnostics smoke,0.5,success
1243,ffa66cbe,5988,build_macos,Uploading artifacts,0.5,success
1243,ffa66cbe,5988,build_macos,Uploading artifacts,0.2,success
1243,ffa66cbe,5988,build_macos,Uploading artifacts,0.5,success
1243,ffa66cbe,5988,build_macos,Package,276.5,success
1243,ffa66cbe,5988,build_macos,Persisting to workspace,116.9,success
1243,ffa66cbe,5988,build_macos,Uploading artifacts,21.5,success
1243,ffa66cbe,5988,build_macos,Uploading artifacts,21.3,success
1243,ffa66cbe,5988,build_macos,Compile opt-in Vulkan applications and verify bundle asset refresh,82.0,success
1243,ffa66cbe,5988,build_macos,Verify explicit MoltenVK rendering and native presentation,125.4,success
1243,ffa66cbe,5988,build_macos,Uploading test results,0.4,success
1243,ffa66cbe,5988,build_macos,Uploading artifacts,0.4,success
1243,ffa66cbe,5988,build_macos,Uploading artifacts,0.1,success
1243,ffa66cbe,5988,build_macos,Uploading artifacts,0.3,success
1243,ffa66cbe,5988,build_macos,Uploading artifacts,0.3,success
1243,ffa66cbe,5988,build_macos,Build dependencies (Release),33.4,success
1243,ffa66cbe,5988,build_macos,Build Engine (Release),43.2,success
1243,ffa66cbe,5988,build_macos,Test (Release),29.7,success
1239,44e2c001,5916,build_windows,Spin up environment,1.0,success
1239,44e2c001,5916,build_windows,Preparing environment variables,0.1,success
1239,44e2c001,5916,build_windows,systeminfo,6.4,success
1239,44e2c001,5916,build_windows,Install CMake, Ninja, Flex and Bison,136.7,success
1239,44e2c001,5916,build_windows,Compute cache period,4.8,success
1239,44e2c001,5916,build_windows,Restoring cache,18.8,success
1239,44e2c001,5916,build_windows,Restoring cache,2.6,success
1239,44e2c001,5916,build_windows,restore repo,15.3,success
1239,44e2c001,5916,build_windows,Checkout code,2.9,success
1239,44e2c001,5916,build_windows,init submodules,30.4,success
1239,44e2c001,5916,build_windows,git gc,5.8,success
1239,44e2c001,5916,build_windows,Saving cache,16.8,success
1239,44e2c001,5916,build_windows,ISPC and C++ math regression,44.7,success
1239,44e2c001,5916,build_windows,Uploading test results,0.4,success
1239,44e2c001,5916,build_windows,Prepare Windows dependency cache key,5.2,success
1239,44e2c001,5916,build_windows,Restoring cache,1.5,success
1239,44e2c001,5916,build_windows,Restore Windows dependency files,5.5,success
1239,44e2c001,5916,build_windows,Prepare ImGui backends,5.2,success
1239,44e2c001,5916,build_windows,Build crossguid,4.6,success
1239,44e2c001,5916,build_windows,Build OpenGEX,4.6,success
1239,44e2c001,5916,build_windows,Build zlib,4.7,success
1239,44e2c001,5916,build_windows,Build Bullet,4.6,success
1239,44e2c001,5916,build_windows,Build glslang,4.6,success
1239,44e2c001,5916,build_windows,Build SPIRV-Cross,4.6,success
1239,44e2c001,5916,build_windows,Build ISPC texture compressor,4.6,success
1239,44e2c001,5916,build_windows,Build OpenAL,4.6,success
1239,44e2c001,5916,build_windows,Prepare Windows dependency cache,4.9,success
1239,44e2c001,5916,build_windows,Saving cache,0.2,success
1239,44e2c001,5916,build_windows,Build Engine,437.6,success
1239,44e2c001,5916,build_windows,Cook Asset,115.1,success
1239,44e2c001,5916,build_windows,Package,1002.8,success
1239,44e2c001,5916,build_windows,Persisting to workspace,126.3,success
1239,44e2c001,5916,build_windows,Uploading artifacts,3.4,success
1239,44e2c001,5916,build_windows,Restoring cache,1.1,success
1239,44e2c001,5916,build_windows,Build Windows dependencies (Release),5.6,success
1239,44e2c001,5916,build_windows,Saving cache,0.2,success
1239,44e2c001,5916,build_windows,Build Engine (Release),419.1,success
1239,44e2c001,5916,build_windows,Saving cache,7.0,success
1239,44e2c001,5916,build_windows,Capture Viewer baseline for matrix comparison,51.2,success
1239,44e2c001,5916,build_windows,Archive build (Debug) for workspace transfer,79.6,success
1239,44e2c001,5916,build_windows,Persisting to workspace,664.4,success
1239,44e2c001,5916,build_windows,Persisting to workspace,0.7,success
1239,44e2c001,5916,build_windows,Archive build-release for workspace transfer,13.8,success
1239,44e2c001,5916,build_windows,Persisting to workspace,167.4,success
1239,44e2c001,5917,windows_matrix_switch_viewer,Spin up environment,2.1,success
1239,44e2c001,5917,windows_matrix_switch_viewer,Preparing environment variables,0.1,success
1239,44e2c001,5917,windows_matrix_switch_viewer,Install CMake and Ninja,68.6,success
1239,44e2c001,5917,windows_matrix_switch_viewer,Compute cache period,4.6,success
1239,44e2c001,5917,windows_matrix_switch_viewer,Restoring cache,14.5,success
1239,44e2c001,5917,windows_matrix_switch_viewer,restore repo,16.7,success
1239,44e2c001,5917,windows_matrix_switch_viewer,Checkout code,2.7,success
1239,44e2c001,5917,windows_matrix_switch_viewer,init submodules,30.5,success
1239,44e2c001,5917,windows_matrix_switch_viewer,Attaching workspace,847.0,success
1239,44e2c001,5917,windows_matrix_switch_viewer,Unpack build archive when present,69.2,success
1239,44e2c001,5917,windows_matrix_switch_viewer,Restoring cache,2.7,success
1239,44e2c001,5917,windows_matrix_switch_viewer,Restore Windows dependency files,4.6,success
1239,44e2c001,5917,windows_matrix_switch_viewer,Install matrix tooling (retried),38.3,success
1239,44e2c001,5917,windows_matrix_switch_viewer,Restoring cache,2.7,success
1239,44e2c001,5917,windows_matrix_switch_viewer,Stage Mesa software drivers,3.8,success
1239,44e2c001,5917,windows_matrix_switch_viewer,Saving cache,0.2,success
1239,44e2c001,5917,windows_matrix_switch_viewer,Deploy Mesa drivers and lavapipe ICDs,4.4,success
1239,44e2c001,5917,windows_matrix_switch_viewer,Cross-backend switch matrix viewer and preflight,447.1,success
1239,44e2c001,5917,windows_matrix_switch_viewer,Uploading artifacts,0.7,success
1239,44e2c001,5918,windows_unit_debug,Spin up environment,3.8,success
1239,44e2c001,5918,windows_unit_debug,Preparing environment variables,0.1,success
1239,44e2c001,5918,windows_unit_debug,Install CMake and Ninja,67.5,success
1239,44e2c001,5918,windows_unit_debug,Compute cache period,4.7,success
1239,44e2c001,5918,windows_unit_debug,Restoring cache,13.8,success
1239,44e2c001,5918,windows_unit_debug,restore repo,15.6,success
1239,44e2c001,5918,windows_unit_debug,Checkout code,2.0,success
1239,44e2c001,5918,windows_unit_debug,init submodules,30.7,success
1239,44e2c001,5918,windows_unit_debug,Attaching workspace,823.8,success
1239,44e2c001,5918,windows_unit_debug,Unpack build archive when present,89.1,success
1239,44e2c001,5918,windows_unit_debug,Restoring cache,1.9,success
1239,44e2c001,5918,windows_unit_debug,Restore Windows dependency files,4.8,success
1239,44e2c001,5918,windows_unit_debug,Test (unit, Debug),156.5,success
1239,44e2c001,5918,windows_unit_debug,Uploading test results,0.4,success
1239,44e2c001,5919,windows_matrix_reconstruct_billiard-opengl,Spin up environment,3.9,success
1239,44e2c001,5919,windows_matrix_reconstruct_billiard-opengl,Preparing environment variables,0.1,success
1239,44e2c001,5919,windows_matrix_reconstruct_billiard-opengl,Install CMake and Ninja,71.0,success
1239,44e2c001,5919,windows_matrix_reconstruct_billiard-opengl,Compute cache period,4.8,success
1239,44e2c001,5919,windows_matrix_reconstruct_billiard-opengl,Restoring cache,20.4,success
1239,44e2c001,5919,windows_matrix_reconstruct_billiard-opengl,restore repo,17.3,success
1239,44e2c001,5919,windows_matrix_reconstruct_billiard-opengl,Checkout code,2.2,success
1239,44e2c001,5919,windows_matrix_reconstruct_billiard-opengl,init submodules,32.9,success
1239,44e2c001,5919,windows_matrix_reconstruct_billiard-opengl,Attaching workspace,851.9,success
1239,44e2c001,5919,windows_matrix_reconstruct_billiard-opengl,Unpack build archive when present,68.8,success
1239,44e2c001,5919,windows_matrix_reconstruct_billiard-opengl,Restoring cache,2.6,success
1239,44e2c001,5919,windows_matrix_reconstruct_billiard-opengl,Restore Windows dependency files,5.2,success
1239,44e2c001,5919,windows_matrix_reconstruct_billiard-opengl,Install matrix tooling (retried),39.0,success
1239,44e2c001,5919,windows_matrix_reconstruct_billiard-opengl,Restoring cache,2.8,success
1239,44e2c001,5919,windows_matrix_reconstruct_billiard-opengl,Stage Mesa software drivers,3.8,success
1239,44e2c001,5919,windows_matrix_reconstruct_billiard-opengl,Saving cache,0.2,success
1239,44e2c001,5919,windows_matrix_reconstruct_billiard-opengl,Deploy Mesa drivers and lavapipe ICDs,4.5,success
1239,44e2c001,5919,windows_matrix_reconstruct_billiard-opengl,Same-backend billiard reconstruction (opengl),199.0,success
1239,44e2c001,5919,windows_matrix_reconstruct_billiard-opengl,Uploading artifacts,0.7,success
1239,44e2c001,5920,windows_matrix_switch_billiard-opengl-vulkan,Spin up environment,3.8,success
1239,44e2c001,5920,windows_matrix_switch_billiard-opengl-vulkan,Preparing environment variables,0.1,success
1239,44e2c001,5920,windows_matrix_switch_billiard-opengl-vulkan,Install CMake and Ninja,68.1,success
1239,44e2c001,5920,windows_matrix_switch_billiard-opengl-vulkan,Compute cache period,4.6,success
1239,44e2c001,5920,windows_matrix_switch_billiard-opengl-vulkan,Restoring cache,13.7,success
1239,44e2c001,5920,windows_matrix_switch_billiard-opengl-vulkan,restore repo,17.7,success
1239,44e2c001,5920,windows_matrix_switch_billiard-opengl-vulkan,Checkout code,2.7,success
1239,44e2c001,5920,windows_matrix_switch_billiard-opengl-vulkan,init submodules,31.3,success
1239,44e2c001,5920,windows_matrix_switch_billiard-opengl-vulkan,Attaching workspace,862.3,success
1239,44e2c001,5920,windows_matrix_switch_billiard-opengl-vulkan,Unpack build archive when present,68.9,success
1239,44e2c001,5920,windows_matrix_switch_billiard-opengl-vulkan,Restoring cache,2.2,success
1239,44e2c001,5920,windows_matrix_switch_billiard-opengl-vulkan,Restore Windows dependency files,5.2,success
1239,44e2c001,5920,windows_matrix_switch_billiard-opengl-vulkan,Install matrix tooling (retried),38.7,success
1239,44e2c001,5920,windows_matrix_switch_billiard-opengl-vulkan,Restoring cache,2.7,success
1239,44e2c001,5920,windows_matrix_switch_billiard-opengl-vulkan,Stage Mesa software drivers,3.8,success
1239,44e2c001,5920,windows_matrix_switch_billiard-opengl-vulkan,Saving cache,0.2,success
1239,44e2c001,5920,windows_matrix_switch_billiard-opengl-vulkan,Deploy Mesa drivers and lavapipe ICDs,4.5,success
1239,44e2c001,5920,windows_matrix_switch_billiard-opengl-vulkan,Cross-backend billiard switch (opengl-vulkan),209.6,success
1239,44e2c001,5920,windows_matrix_switch_billiard-opengl-vulkan,Uploading artifacts,0.7,success
1239,44e2c001,5921,windows_matrix_physics-vulkan,Spin up environment,3.8,success
1239,44e2c001,5921,windows_matrix_physics-vulkan,Preparing environment variables,0.1,success
1239,44e2c001,5921,windows_matrix_physics-vulkan,Install CMake and Ninja,66.9,success
1239,44e2c001,5921,windows_matrix_physics-vulkan,Compute cache period,4.6,success
1239,44e2c001,5921,windows_matrix_physics-vulkan,Restoring cache,16.8,success
1239,44e2c001,5921,windows_matrix_physics-vulkan,restore repo,16.0,success
1239,44e2c001,5921,windows_matrix_physics-vulkan,Checkout code,2.7,success
1239,44e2c001,5921,windows_matrix_physics-vulkan,init submodules,29.3,success
1239,44e2c001,5921,windows_matrix_physics-vulkan,Attaching workspace,838.9,success
1239,44e2c001,5921,windows_matrix_physics-vulkan,Unpack build archive when present,68.0,success
1239,44e2c001,5921,windows_matrix_physics-vulkan,Restoring cache,2.0,success
1239,44e2c001,5921,windows_matrix_physics-vulkan,Restore Windows dependency files,4.6,success
1239,44e2c001,5921,windows_matrix_physics-vulkan,Install matrix tooling (retried),37.8,success
1239,44e2c001,5921,windows_matrix_physics-vulkan,Restoring cache,2.8,success
1239,44e2c001,5921,windows_matrix_physics-vulkan,Stage Mesa software drivers,3.7,success
1239,44e2c001,5921,windows_matrix_physics-vulkan,Saving cache,0.2,success
1239,44e2c001,5921,windows_matrix_physics-vulkan,Deploy Mesa drivers and lavapipe ICDs,4.4,success
1239,44e2c001,5921,windows_matrix_physics-vulkan,Billiard startup matrix (vulkan),183.0,success
1239,44e2c001,5921,windows_matrix_physics-vulkan,Uploading artifacts,0.7,success
1239,44e2c001,5922,windows_matrix_switch_billiard-d3d12-opengl,Spin up environment,2.2,success
1239,44e2c001,5922,windows_matrix_switch_billiard-d3d12-opengl,Preparing environment variables,0.1,success
1239,44e2c001,5922,windows_matrix_switch_billiard-d3d12-opengl,Install CMake and Ninja,68.0,success
1239,44e2c001,5922,windows_matrix_switch_billiard-d3d12-opengl,Compute cache period,4.7,success
1239,44e2c001,5922,windows_matrix_switch_billiard-d3d12-opengl,Restoring cache,24.4,success
1239,44e2c001,5922,windows_matrix_switch_billiard-d3d12-opengl,restore repo,15.2,success
1239,44e2c001,5922,windows_matrix_switch_billiard-d3d12-opengl,Checkout code,2.0,success
1239,44e2c001,5922,windows_matrix_switch_billiard-d3d12-opengl,init submodules,29.9,success
1239,44e2c001,5922,windows_matrix_switch_billiard-d3d12-opengl,Attaching workspace,833.2,success
1239,44e2c001,5922,windows_matrix_switch_billiard-d3d12-opengl,Unpack build archive when present,68.6,success
1239,44e2c001,5922,windows_matrix_switch_billiard-d3d12-opengl,Restoring cache,2.5,success
1239,44e2c001,5922,windows_matrix_switch_billiard-d3d12-opengl,Restore Windows dependency files,5.4,success
1239,44e2c001,5922,windows_matrix_switch_billiard-d3d12-opengl,Install matrix tooling (retried),38.9,success
1239,44e2c001,5922,windows_matrix_switch_billiard-d3d12-opengl,Restoring cache,2.7,success
1239,44e2c001,5922,windows_matrix_switch_billiard-d3d12-opengl,Stage Mesa software drivers,3.8,success
1239,44e2c001,5922,windows_matrix_switch_billiard-d3d12-opengl,Saving cache,0.4,success
1239,44e2c001,5922,windows_matrix_switch_billiard-d3d12-opengl,Deploy Mesa drivers and lavapipe ICDs,4.9,success
1239,44e2c001,5922,windows_matrix_switch_billiard-d3d12-opengl,Cross-backend billiard switch (d3d12-opengl),118.2,success
1239,44e2c001,5922,windows_matrix_switch_billiard-d3d12-opengl,Uploading artifacts,0.7,success
1239,44e2c001,5923,windows_regression,Spin up environment,3.8,success
1239,44e2c001,5923,windows_regression,Preparing environment variables,0.1,success
1239,44e2c001,5923,windows_regression,Install CMake and Ninja,69.3,success
1239,44e2c001,5923,windows_regression,Compute cache period,4.8,success
1239,44e2c001,5923,windows_regression,Restoring cache,13.3,success
1239,44e2c001,5923,windows_regression,restore repo,17.2,success
1239,44e2c001,5923,windows_regression,Checkout code,3.7,success
1239,44e2c001,5923,windows_regression,init submodules,32.7,success
1239,44e2c001,5923,windows_regression,Attaching workspace,844.2,success
1239,44e2c001,5923,windows_regression,Unpack build archive when present,67.6,success
1239,44e2c001,5923,windows_regression,Restoring cache,2.6,success
1239,44e2c001,5923,windows_regression,Restore Windows dependency files,4.7,success
1239,44e2c001,5923,windows_regression,Unpack build-release archive,17.2,success
1239,44e2c001,5923,windows_regression,Test (Release),147.3,success
1239,44e2c001,5923,windows_regression,Uploading test results,0.5,success
1239,44e2c001,5923,windows_regression,Capture Viewer screenshot,50.0,success
1239,44e2c001,5923,windows_regression,Viewer scene replacement regression,71.5,success
1239,44e2c001,5923,windows_regression,Billiard physics regression and screenshots,98.3,success
1239,44e2c001,5923,windows_regression,RHI selection diagnostics smoke,4.1,success
1239,44e2c001,5923,windows_regression,Uploading artifacts,0.7,success
1239,44e2c001,5923,windows_regression,Uploading artifacts,0.4,success
1239,44e2c001,5924,windows_matrix_physics-d3d12,Spin up environment,3.9,success
1239,44e2c001,5924,windows_matrix_physics-d3d12,Preparing environment variables,0.1,success
1239,44e2c001,5924,windows_matrix_physics-d3d12,Install CMake and Ninja,67.5,success
1239,44e2c001,5924,windows_matrix_physics-d3d12,Compute cache period,4.6,success
1239,44e2c001,5924,windows_matrix_physics-d3d12,Restoring cache,14.5,success
1239,44e2c001,5924,windows_matrix_physics-d3d12,restore repo,16.7,success
1239,44e2c001,5924,windows_matrix_physics-d3d12,Checkout code,1.9,success
1239,44e2c001,5924,windows_matrix_physics-d3d12,init submodules,30.2,success
1239,44e2c001,5924,windows_matrix_physics-d3d12,Attaching workspace,855.0,success
1239,44e2c001,5924,windows_matrix_physics-d3d12,Unpack build archive when present,68.4,success
1239,44e2c001,5924,windows_matrix_physics-d3d12,Restoring cache,2.0,success
1239,44e2c001,5924,windows_matrix_physics-d3d12,Restore Windows dependency files,5.3,success
1239,44e2c001,5924,windows_matrix_physics-d3d12,Install matrix tooling (retried),38.6,success
1239,44e2c001,5924,windows_matrix_physics-d3d12,Restoring cache,2.6,success
1239,44e2c001,5924,windows_matrix_physics-d3d12,Stage Mesa software drivers,3.8,success
1239,44e2c001,5924,windows_matrix_physics-d3d12,Saving cache,0.3,success
1239,44e2c001,5924,windows_matrix_physics-d3d12,Deploy Mesa drivers and lavapipe ICDs,4.5,success
1239,44e2c001,5924,windows_matrix_physics-d3d12,Billiard startup matrix (d3d12),103.3,success
1239,44e2c001,5924,windows_matrix_physics-d3d12,Uploading artifacts,0.6,success
1239,44e2c001,5925,windows_matrix_switch_billiard-d3d12-vulkan,Spin up environment,4.1,success
1239,44e2c001,5925,windows_matrix_switch_billiard-d3d12-vulkan,Preparing environment variables,0.1,success
1239,44e2c001,5925,windows_matrix_switch_billiard-d3d12-vulkan,Install CMake and Ninja,66.7,success
1239,44e2c001,5925,windows_matrix_switch_billiard-d3d12-vulkan,Compute cache period,4.7,success
1239,44e2c001,5925,windows_matrix_switch_billiard-d3d12-vulkan,Restoring cache,14.9,success
1239,44e2c001,5925,windows_matrix_switch_billiard-d3d12-vulkan,restore repo,16.2,success
1239,44e2c001,5925,windows_matrix_switch_billiard-d3d12-vulkan,Checkout code,2.4,success
1239,44e2c001,5925,windows_matrix_switch_billiard-d3d12-vulkan,init submodules,31.4,success
1239,44e2c001,5925,windows_matrix_switch_billiard-d3d12-vulkan,Attaching workspace,852.8,success
1239,44e2c001,5925,windows_matrix_switch_billiard-d3d12-vulkan,Unpack build archive when present,69.8,success
1239,44e2c001,5925,windows_matrix_switch_billiard-d3d12-vulkan,Restoring cache,2.7,success
1239,44e2c001,5925,windows_matrix_switch_billiard-d3d12-vulkan,Restore Windows dependency files,5.4,success
1239,44e2c001,5925,windows_matrix_switch_billiard-d3d12-vulkan,Install matrix tooling (retried),38.7,success
1239,44e2c001,5925,windows_matrix_switch_billiard-d3d12-vulkan,Restoring cache,2.9,success
1239,44e2c001,5925,windows_matrix_switch_billiard-d3d12-vulkan,Stage Mesa software drivers,3.8,success
1239,44e2c001,5925,windows_matrix_switch_billiard-d3d12-vulkan,Saving cache,0.3,success
1239,44e2c001,5925,windows_matrix_switch_billiard-d3d12-vulkan,Deploy Mesa drivers and lavapipe ICDs,4.7,success
1239,44e2c001,5925,windows_matrix_switch_billiard-d3d12-vulkan,Cross-backend billiard switch (d3d12-vulkan),146.8,success
1239,44e2c001,5925,windows_matrix_switch_billiard-d3d12-vulkan,Uploading artifacts,0.9,success
1239,44e2c001,5926,windows_matrix_reconstruct_billiard-d3d12,Spin up environment,3.8,success
1239,44e2c001,5926,windows_matrix_reconstruct_billiard-d3d12,Preparing environment variables,0.1,success
1239,44e2c001,5926,windows_matrix_reconstruct_billiard-d3d12,Install CMake and Ninja,67.0,success
1239,44e2c001,5926,windows_matrix_reconstruct_billiard-d3d12,Compute cache period,4.6,success
1239,44e2c001,5926,windows_matrix_reconstruct_billiard-d3d12,Restoring cache,13.8,success
1239,44e2c001,5926,windows_matrix_reconstruct_billiard-d3d12,restore repo,16.7,success
1239,44e2c001,5926,windows_matrix_reconstruct_billiard-d3d12,Checkout code,2.2,success
1239,44e2c001,5926,windows_matrix_reconstruct_billiard-d3d12,init submodules,30.6,success
1239,44e2c001,5926,windows_matrix_reconstruct_billiard-d3d12,Attaching workspace,847.6,success
1239,44e2c001,5926,windows_matrix_reconstruct_billiard-d3d12,Unpack build archive when present,68.1,success
1239,44e2c001,5926,windows_matrix_reconstruct_billiard-d3d12,Restoring cache,2.2,success
1239,44e2c001,5926,windows_matrix_reconstruct_billiard-d3d12,Restore Windows dependency files,5.0,success
1239,44e2c001,5926,windows_matrix_reconstruct_billiard-d3d12,Install matrix tooling (retried),38.3,success
1239,44e2c001,5926,windows_matrix_reconstruct_billiard-d3d12,Restoring cache,2.5,success
1239,44e2c001,5926,windows_matrix_reconstruct_billiard-d3d12,Stage Mesa software drivers,3.8,success
1239,44e2c001,5926,windows_matrix_reconstruct_billiard-d3d12,Saving cache,0.2,success
1239,44e2c001,5926,windows_matrix_reconstruct_billiard-d3d12,Deploy Mesa drivers and lavapipe ICDs,4.6,success
1239,44e2c001,5926,windows_matrix_reconstruct_billiard-d3d12,Same-backend billiard reconstruction (d3d12),111.7,success
1239,44e2c001,5926,windows_matrix_reconstruct_billiard-d3d12,Uploading artifacts,0.6,success
1239,44e2c001,5927,build_macos,Spin up environment,1.3,success
1239,44e2c001,5927,build_macos,Preparing environment variables,0.1,success
1239,44e2c001,5927,build_macos,Compute cache period,0.3,success
1239,44e2c001,5927,build_macos,Restoring cache,29.5,success
1239,44e2c001,5927,build_macos,restore repo,2.2,success
1239,44e2c001,5927,build_macos,Checkout code,1.5,success
1239,44e2c001,5927,build_macos,init submodules,4.0,success
1239,44e2c001,5927,build_macos,git gc,0.6,success
1239,44e2c001,5927,build_macos,Saving cache,0.2,success
1239,44e2c001,5927,build_macos,Install Dependencies via Homebrew,11.3,success
1239,44e2c001,5927,build_macos,Restoring cache,4.2,success
1239,44e2c001,5927,build_macos,ISPC and C++ math regression,7.1,success
1239,44e2c001,5927,build_macos,Uploading test results,0.4,success
1239,44e2c001,5927,build_macos,Build Dependencies,29.7,success
1239,44e2c001,5927,build_macos,Build Engine,47.0,success
1239,44e2c001,5927,build_macos,Saving cache,4.3,success
1239,44e2c001,5927,build_macos,Cook Asset,28.0,success
1239,44e2c001,5927,build_macos,Test,29.4,success
1239,44e2c001,5927,build_macos,Uploading test results,0.4,success
1239,44e2c001,5927,build_macos,Capture Viewer screenshot,15.5,success
1239,44e2c001,5927,build_macos,Viewer scene replacement regression,20.5,success
1239,44e2c001,5927,build_macos,Billiard physics regression and screenshot,5.4,success
1239,44e2c001,5927,build_macos,Viewer startup matrix and capture comparison,98.7,success
1239,44e2c001,5927,build_macos,Billiard per-backend startup matrix,21.6,success
1239,44e2c001,5927,build_macos,Same-backend reconstruction matrix,129.9,success
1239,44e2c001,5927,build_macos,Uploading artifacts,0.6,success
1239,44e2c001,5927,build_macos,Uploading artifacts,0.2,success
1239,44e2c001,5927,build_macos,Cross-backend switch matrix,178.0,success
1239,44e2c001,5927,build_macos,Uploading artifacts,0.4,success
1239,44e2c001,5927,build_macos,Uploading artifacts,0.2,success
1239,44e2c001,5927,build_macos,RHI selection diagnostics smoke,0.5,success
1239,44e2c001,5927,build_macos,Uploading artifacts,0.3,success
1239,44e2c001,5927,build_macos,Uploading artifacts,0.2,success
1239,44e2c001,5927,build_macos,Uploading artifacts,0.4,success
1239,44e2c001,5927,build_macos,Package,275.2,success
1239,44e2c001,5927,build_macos,Persisting to workspace,116.7,success
1239,44e2c001,5927,build_macos,Uploading artifacts,21.0,success
1239,44e2c001,5927,build_macos,Uploading artifacts,21.1,success
1239,44e2c001,5927,build_macos,Compile opt-in Vulkan applications and verify bundle asset refresh,83.0,success
1239,44e2c001,5927,build_macos,Verify explicit MoltenVK rendering and native presentation,125.5,success
1239,44e2c001,5927,build_macos,Uploading test results,0.4,success
1239,44e2c001,5927,build_macos,Uploading artifacts,0.5,success
1239,44e2c001,5927,build_macos,Uploading artifacts,0.1,success
1239,44e2c001,5927,build_macos,Uploading artifacts,0.3,success
1239,44e2c001,5927,build_macos,Uploading artifacts,0.3,success
1239,44e2c001,5927,build_macos,Build dependencies (Release),33.3,success
1239,44e2c001,5927,build_macos,Build Engine (Release),43.2,success
1239,44e2c001,5927,build_macos,Test (Release),31.6,success
1239,44e2c001,5928,windows_matrix_reconstruct_billiard-vulkan,Spin up environment,3.9,success
1239,44e2c001,5928,windows_matrix_reconstruct_billiard-vulkan,Preparing environment variables,0.1,success
1239,44e2c001,5928,windows_matrix_reconstruct_billiard-vulkan,Install CMake and Ninja,70.3,success
1239,44e2c001,5928,windows_matrix_reconstruct_billiard-vulkan,Compute cache period,4.6,success
1239,44e2c001,5928,windows_matrix_reconstruct_billiard-vulkan,Restoring cache,13.9,success
1239,44e2c001,5928,windows_matrix_reconstruct_billiard-vulkan,restore repo,18.1,success
1239,44e2c001,5928,windows_matrix_reconstruct_billiard-vulkan,Checkout code,3.0,success
1239,44e2c001,5928,windows_matrix_reconstruct_billiard-vulkan,init submodules,31.1,success
1239,44e2c001,5928,windows_matrix_reconstruct_billiard-vulkan,Attaching workspace,876.6,success
1239,44e2c001,5928,windows_matrix_reconstruct_billiard-vulkan,Unpack build archive when present,71.7,success
1239,44e2c001,5928,windows_matrix_reconstruct_billiard-vulkan,Restoring cache,2.3,success
1239,44e2c001,5928,windows_matrix_reconstruct_billiard-vulkan,Restore Windows dependency files,5.0,success
1239,44e2c001,5928,windows_matrix_reconstruct_billiard-vulkan,Install matrix tooling (retried),38.4,success
1239,44e2c001,5928,windows_matrix_reconstruct_billiard-vulkan,Restoring cache,2.6,success
1239,44e2c001,5928,windows_matrix_reconstruct_billiard-vulkan,Stage Mesa software drivers,3.8,success
1239,44e2c001,5928,windows_matrix_reconstruct_billiard-vulkan,Saving cache,0.3,success
1239,44e2c001,5928,windows_matrix_reconstruct_billiard-vulkan,Deploy Mesa drivers and lavapipe ICDs,4.5,success
1239,44e2c001,5928,windows_matrix_reconstruct_billiard-vulkan,Same-backend billiard reconstruction (vulkan),191.5,success
1239,44e2c001,5928,windows_matrix_reconstruct_billiard-vulkan,Uploading artifacts,0.7,success
1239,44e2c001,5929,windows_matrix_startup,Spin up environment,2.1,success
1239,44e2c001,5929,windows_matrix_startup,Preparing environment variables,0.1,success
1239,44e2c001,5929,windows_matrix_startup,Install CMake and Ninja,67.6,success
1239,44e2c001,5929,windows_matrix_startup,Compute cache period,4.5,success
1239,44e2c001,5929,windows_matrix_startup,Restoring cache,15.2,success
1239,44e2c001,5929,windows_matrix_startup,restore repo,16.9,success
1239,44e2c001,5929,windows_matrix_startup,Checkout code,2.2,success
1239,44e2c001,5929,windows_matrix_startup,init submodules,29.5,success
1239,44e2c001,5929,windows_matrix_startup,Attaching workspace,843.2,success
1239,44e2c001,5929,windows_matrix_startup,Unpack build archive when present,68.0,success
1239,44e2c001,5929,windows_matrix_startup,Restoring cache,2.0,success
1239,44e2c001,5929,windows_matrix_startup,Restore Windows dependency files,4.7,success
1239,44e2c001,5929,windows_matrix_startup,Install matrix tooling (retried),38.3,success
1239,44e2c001,5929,windows_matrix_startup,Restoring cache,2.6,success
1239,44e2c001,5929,windows_matrix_startup,Stage Mesa software drivers,3.7,success
1239,44e2c001,5929,windows_matrix_startup,Saving cache,0.2,success
1239,44e2c001,5929,windows_matrix_startup,Deploy Mesa drivers and lavapipe ICDs,4.4,success
1239,44e2c001,5929,windows_matrix_startup,Viewer startup matrix and capture comparison,151.4,success
1239,44e2c001,5929,windows_matrix_startup,Uploading artifacts,0.6,success
1239,44e2c001,5930,build_linux,Spin up environment,0.4,success
1239,44e2c001,5930,build_linux,Preparing environment variables,0.0,success
1239,44e2c001,5930,build_linux,Install Dependencies,88.3,success
1239,44e2c001,5930,build_linux,Compute cache period,0.2,success
1239,44e2c001,5930,build_linux,Restoring cache,1.6,success
1239,44e2c001,5930,build_linux,Restoring cache,13.3,success
1239,44e2c001,5930,build_linux,restore repo,3.1,success
1239,44e2c001,5930,build_linux,Checkout code,3.6,success
1239,44e2c001,5930,build_linux,init submodules,3.7,success
1239,44e2c001,5930,build_linux,git gc,0.8,success
1239,44e2c001,5930,build_linux,Saving cache,0.1,success
1239,44e2c001,5930,build_linux,ISPC and C++ math regression,14.2,success
1239,44e2c001,5930,build_linux,Uploading test results,0.2,success
1239,44e2c001,5930,build_linux,Build Dependencies,108.0,success
1239,44e2c001,5930,build_linux,Build Engine,145.9,success
1239,44e2c001,5930,build_linux,Saving cache,1.1,success
1239,44e2c001,5930,build_linux,Cook Asset,27.0,success
1239,44e2c001,5930,build_linux,Test,101.7,success
1239,44e2c001,5930,build_linux,Uploading test results,0.2,success
1239,44e2c001,5930,build_linux,RHI selection diagnostics smoke,0.2,success
1239,44e2c001,5930,build_linux,Capture Viewer screenshot,61.0,success
1239,44e2c001,5930,build_linux,Viewer scene replacement regression,72.1,success
1239,44e2c001,5930,build_linux,Billiard physics regression and screenshots,45.5,success
1239,44e2c001,5930,build_linux,Viewer startup matrix and capture comparison,110.6,success
1239,44e2c001,5930,build_linux,Billiard per-backend startup matrix,92.4,success
1239,44e2c001,5930,build_linux,Uploading artifacts,0.2,success
1239,44e2c001,5930,build_linux,Cross-backend switch matrix,397.0,success
1239,44e2c001,5930,build_linux,Uploading artifacts,0.1,success
1239,44e2c001,5930,build_linux,Uploading artifacts,0.1,success
1239,44e2c001,5930,build_linux,Window geometry preservation under WM,12.5,success
1239,44e2c001,5930,build_linux,Coverage (llvm-cov),416.3,success
1239,44e2c001,5930,build_linux,Uploading artifacts,1.4,success
1239,44e2c001,5930,build_linux,Uploading artifacts,0.1,success
1239,44e2c001,5930,build_linux,Uploading artifacts,0.1,success
1239,44e2c001,5930,build_linux,Package,192.9,success
1239,44e2c001,5930,build_linux,Persisting to workspace,97.3,success
1239,44e2c001,5930,build_linux,Uploading artifacts,2.2,success
1239,44e2c001,5930,build_linux,Uploading artifacts,2.7,success
1239,44e2c001,5930,build_linux,Uploading artifacts,2.8,success
1239,44e2c001,5930,build_linux,Prepare Release dependency cache key,0.5,success
1239,44e2c001,5930,build_linux,Restoring cache,0.4,success
1239,44e2c001,5930,build_linux,Build dependencies (Release),0.4,success
1239,44e2c001,5930,build_linux,Saving cache,0.1,success
1239,44e2c001,5930,build_linux,Build Engine (Release),194.3,success
1239,44e2c001,5930,build_linux,Test (Release),9.9,success
1239,44e2c001,5931,windows_matrix_reconstruct_viewer,Spin up environment,2.1,success
1239,44e2c001,5931,windows_matrix_reconstruct_viewer,Preparing environment variables,0.1,success
1239,44e2c001,5931,windows_matrix_reconstruct_viewer,Install CMake and Ninja,67.5,success
1239,44e2c001,5931,windows_matrix_reconstruct_viewer,Compute cache period,4.6,success
1239,44e2c001,5931,windows_matrix_reconstruct_viewer,Restoring cache,17.7,success
1239,44e2c001,5931,windows_matrix_reconstruct_viewer,restore repo,15.1,success
1239,44e2c001,5931,windows_matrix_reconstruct_viewer,Checkout code,2.8,success
1239,44e2c001,5931,windows_matrix_reconstruct_viewer,init submodules,32.3,success
1239,44e2c001,5931,windows_matrix_reconstruct_viewer,Attaching workspace,848.0,success
1239,44e2c001,5931,windows_matrix_reconstruct_viewer,Unpack build archive when present,67.6,success
1239,44e2c001,5931,windows_matrix_reconstruct_viewer,Restoring cache,1.9,success
1239,44e2c001,5931,windows_matrix_reconstruct_viewer,Restore Windows dependency files,4.8,success
1239,44e2c001,5931,windows_matrix_reconstruct_viewer,Install matrix tooling (retried),37.7,success
1239,44e2c001,5931,windows_matrix_reconstruct_viewer,Restoring cache,2.6,success
1239,44e2c001,5931,windows_matrix_reconstruct_viewer,Stage Mesa software drivers,3.7,success
1239,44e2c001,5931,windows_matrix_reconstruct_viewer,Saving cache,0.2,success
1239,44e2c001,5931,windows_matrix_reconstruct_viewer,Deploy Mesa drivers and lavapipe ICDs,4.4,success
1239,44e2c001,5931,windows_matrix_reconstruct_viewer,Same-backend viewer reconstruction matrix,168.3,success
1239,44e2c001,5931,windows_matrix_reconstruct_viewer,Uploading artifacts,0.6,success
1239,44e2c001,5932,windows_matrix_physics-opengl,Spin up environment,3.9,success
1239,44e2c001,5932,windows_matrix_physics-opengl,Preparing environment variables,0.1,success
1239,44e2c001,5932,windows_matrix_physics-opengl,Install CMake and Ninja,69.3,success
1239,44e2c001,5932,windows_matrix_physics-opengl,Compute cache period,4.7,success
1239,44e2c001,5932,windows_matrix_physics-opengl,Restoring cache,13.8,success
1239,44e2c001,5932,windows_matrix_physics-opengl,restore repo,17.7,success
1239,44e2c001,5932,windows_matrix_physics-opengl,Checkout code,2.7,success
1239,44e2c001,5932,windows_matrix_physics-opengl,init submodules,31.5,success
1239,44e2c001,5932,windows_matrix_physics-opengl,Attaching workspace,832.2,success
1239,44e2c001,5932,windows_matrix_physics-opengl,Unpack build archive when present,89.9,success
1239,44e2c001,5932,windows_matrix_physics-opengl,Restoring cache,2.0,success
1239,44e2c001,5932,windows_matrix_physics-opengl,Restore Windows dependency files,4.7,success
1239,44e2c001,5932,windows_matrix_physics-opengl,Install matrix tooling (retried),41.4,success
1239,44e2c001,5932,windows_matrix_physics-opengl,Restoring cache,2.6,success
1239,44e2c001,5932,windows_matrix_physics-opengl,Stage Mesa software drivers,3.8,success
1239,44e2c001,5932,windows_matrix_physics-opengl,Saving cache,0.4,success
1239,44e2c001,5932,windows_matrix_physics-opengl,Deploy Mesa drivers and lavapipe ICDs,4.8,success
1239,44e2c001,5932,windows_matrix_physics-opengl,Billiard startup matrix (opengl),194.9,success
1239,44e2c001,5932,windows_matrix_physics-opengl,Uploading artifacts,0.6,success
```
