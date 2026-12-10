# Verification record — ffa66cbefe9fbd3cd4fe69c1e222a1f42e6356af

Pipeline: https://app.circleci.com/pipelines/gh/netwarm007/GameEngineFromScratch/1243
Workflow: `build-and-test` d11bfe29-bac7-465d-8ad3-12145ebd89e7 (trigger webhook)

## Result: all 17 jobs success

| job | number |
|---|---|
| build_linux | 5972 |
| build_windows | 5973 |
| windows_matrix_reconstruct_billiard-vulkan | 5974 |
| windows_matrix_physics-vulkan | 5975 |
| windows_matrix_physics-opengl | 5976 |
| windows_matrix_switch_billiard-d3d12-opengl | 5977 |
| windows_matrix_switch_billiard-opengl-vulkan | 5978 |
| windows_matrix_reconstruct_billiard-d3d12 | 5979 |
| windows_unit_debug | 5980 |
| windows_matrix_switch_viewer | 5981 |
| windows_matrix_switch_billiard-d3d12-vulkan | 5982 |
| windows_matrix_startup | 5983 |
| windows_regression | 5984 |
| windows_matrix_physics-d3d12 | 5985 |
| windows_matrix_reconstruct_viewer | 5986 |
| windows_matrix_reconstruct_billiard-opengl | 5987 |
| build_macos | 5988 |

## Scope

Post-merge validation of `ffa66cbe` — merge of PR #102
`refactor(framework): move Memory/Input/IO services into Framework/System`
(head `58f6ee5d`, code commit `6f056f54`).

Pure structural move, verified at review time: eight files renamed with zero line
changes (`Framework/Manager/{MemoryManager,MemorySystem}.* -> Framework/System/Memory/`,
`InputManager.* -> Framework/System/Input/`, `AssetLoader.* -> Framework/System/IO/`);
no residual references to the old paths (`git grep`); only CMake include paths, one
fully-qualified include in `Runtime/RhiFrameDriver.cpp`, test project paths and docs
changed. Pre-merge pipeline 1242 on `6f056f54` was also 17/17 success (its first run
had two install-step failures — Ubuntu mirror 404 and a choco vulkan-sdk timeout —
neither compile-related; the same revision passed on rerun).

## Notes

- Local compilation is not possible on this host (no C++ compiler, no SDL2/Vulkan/OpenAL
  headers); equivalence rests on the CI matrix plus byte-identical moved files.
- `Framework/System/CMakeLists.txt` defines the `AssetIO` target as before; it is added
  before `Manager` so target definition and link order are unchanged.
- Allocator stack, SceneManager/PhysicsManager/PipelineStateManager remain in
  `Framework/Manager/`; moving the allocator stack is a separate open segment.
