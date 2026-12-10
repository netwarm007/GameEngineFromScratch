# CircleCI baseline — jobs

Machine-readable copy of the measured data (CSV in a fenced block).
Source: CircleCI v2 `/workflow/{id}/job` + v1.1 legacy `steps[].actions[].run_time_millis`.

```csv
pipeline,revision,job_number,job,total_min,install_steps_s,attach_workspace_s,persist_workspace_s,status
1243,ffa66cbe,5972,build_linux,35.27,78.2,0.0,96.8,success
1243,ffa66cbe,5973,build_windows,49.87,133.1,0.0,960.7,success
1243,ffa66cbe,5974,windows_matrix_reconstruct_billiard-vulkan,20.21,100.8,817.3,0.0,success
1243,ffa66cbe,5975,windows_matrix_physics-vulkan,20.03,105.1,824.0,0.0,success
1243,ffa66cbe,5976,windows_matrix_physics-opengl,20.24,103.8,828.4,0.0,success
1243,ffa66cbe,5977,windows_matrix_switch_billiard-d3d12-opengl,19.32,99.4,816.9,0.0,success
1243,ffa66cbe,5978,windows_matrix_switch_billiard-opengl-vulkan,21.9,106.0,844.8,0.0,success
1243,ffa66cbe,5979,windows_matrix_reconstruct_billiard-d3d12,20.48,115.1,831.4,0.0,success
1243,ffa66cbe,5980,windows_unit_debug,20.58,67.3,863.4,0.0,success
1243,ffa66cbe,5981,windows_matrix_switch_viewer,26.28,122.1,841.6,0.0,success
1243,ffa66cbe,5982,windows_matrix_switch_billiard-d3d12-vulkan,20.89,109.2,825.2,0.0,success
1243,ffa66cbe,5983,windows_matrix_startup,20.83,105.2,836.0,0.0,success
1243,ffa66cbe,5984,windows_regression,24.98,67.4,853.3,0.0,success
1243,ffa66cbe,5985,windows_matrix_physics-d3d12,19.27,102.2,823.0,0.0,success
1243,ffa66cbe,5986,windows_matrix_reconstruct_viewer,21.43,106.3,852.5,0.0,success
1243,ffa66cbe,5987,windows_matrix_reconstruct_billiard-opengl,20.37,105.5,819.1,0.0,success
1243,ffa66cbe,5988,build_macos,23.6,13.9,0.0,116.9,success
1239,44e2c001,5916,build_windows,57.44,136.7,0.0,958.9,success
1239,44e2c001,5917,windows_matrix_switch_viewer,26.02,106.9,847.0,0.0,success
1239,44e2c001,5918,windows_unit_debug,20.22,67.5,823.8,0.0,success
1239,44e2c001,5919,windows_matrix_reconstruct_billiard-opengl,22.17,110.0,851.9,0.0,success
1239,44e2c001,5920,windows_matrix_switch_billiard-opengl-vulkan,22.34,106.9,862.3,0.0,success
1239,44e2c001,5921,windows_matrix_physics-vulkan,21.42,104.7,838.9,0.0,success
1239,44e2c001,5922,windows_matrix_switch_billiard-d3d12-opengl,20.44,106.9,833.2,0.0,success
1239,44e2c001,5923,windows_regression,24.21,69.3,844.2,0.0,success
1239,44e2c001,5924,windows_matrix_physics-d3d12,20.38,106.2,855.0,0.0,success
1239,44e2c001,5925,windows_matrix_switch_billiard-d3d12-vulkan,21.15,105.4,852.8,0.0,success
1239,44e2c001,5926,windows_matrix_reconstruct_billiard-d3d12,20.38,105.2,847.6,0.0,success
1239,44e2c001,5927,build_macos,23.81,11.3,0.0,116.7,success
1239,44e2c001,5928,windows_matrix_reconstruct_billiard-vulkan,22.36,108.7,876.6,0.0,success
1239,44e2c001,5929,windows_matrix_startup,20.96,105.9,843.2,0.0,success
1239,44e2c001,5930,build_linux,37.15,88.3,0.0,97.3,success
1239,44e2c001,5931,windows_matrix_reconstruct_viewer,21.38,105.2,848.0,0.0,success
1239,44e2c001,5932,windows_matrix_physics-opengl,22.01,110.7,832.2,0.0,success
```
