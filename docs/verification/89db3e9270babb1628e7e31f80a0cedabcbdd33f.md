# Verification record — 89db3e9270babb1628e7e31f80a0cedabcbdd33f

Branch: `feat/k39-p1-3-buffers` (stacked on `feat/k39-p1-2-vulkan`, PR #166)
Pipeline: https://app.circleci.com/pipelines/gh/netwarm007/GameEngineFromScratch/1405
Workflow: `build-and-test` 61098b71-72ca-4ca1-af2d-209ea6e8e73f
Supersedes: the 1404 attempt on `d7901f54`, which was red (recorded below).

## Result: build-and-test green; 20 checks all success

`build-and-test` ran 17 jobs, **all success**; `classify-and-continue` succeeded, and
the two codecov check-runs (`codecov/patch`, `codecov/project`) concluded `SUCCESS`,
so PR #166's check surface is 20/20 green with `mergeStateStatus = CLEAN`.

| job | number |
|---|---|
| build_linux | 8301 |
| build_macos | 8313 |
| build_windows | 8302 |
| windows_matrix_physics-d3d12 | 8309 |
| windows_matrix_physics-opengl | 8317 |
| windows_matrix_physics-vulkan | 8304 |
| windows_matrix_reconstruct_billiard-d3d12 | 8311 |
| windows_matrix_reconstruct_billiard-opengl | 8306 |
| windows_matrix_reconstruct_billiard-vulkan | 8312 |
| windows_matrix_reconstruct_viewer | 8314 |
| windows_matrix_startup | 8308 |
| windows_matrix_switch_billiard-d3d12-opengl | 8307 |
| windows_matrix_switch_billiard-d3d12-vulkan | 8305 |
| windows_matrix_switch_billiard-opengl-vulkan | 8315 |
| windows_matrix_switch_viewer | 8310 |
| windows_regression | 8316 |
| windows_unit_debug | 8303 |

## Scope

K-39 P1.3: typed storage-buffer bindings plus the slot-rule tightening from the
review of P1.1/P1.2.

- `ComputeBuffer` (typed `handle/stride/count/size`, validated before any backend is
  asked) and `CreateStorageBuffer` / `ReleaseStorageBuffer` / `BindBufferForAccess`
  join the shared compute surface; D3D12 allocates an `ALLOW_UNORDERED_ACCESS`
  buffer and binds it as a structured UAV through the same per-region slot table
  that textures use.
- Group limits are the conservative 65535 on every axis; backends that can query
  the device tighten per dispatch (Vulkan checks `maxComputeWorkGroupCount`).
- One resource may not occupy two storage slots of a pass, and a slot may not change
  kind or element type between stages; the pass-wide table enforces both.
- The single-resource `EndCompute(ID3D12Resource*)` overload is removed (not
  deprecated); both call sites use the tracked `EndCompute()`.
- `GenerateTextureForWrite` / `BindTextureForAccess` throw explicitly instead of
  relying on whether `assert` was compiled in.

## Iterations this revision took, and what each one was

Pipeline **1404** on `d7901f54` failed `build_linux` and `build_macos`, both in the
`Test` step, with `infrastructure_fail = false` — so unlike the 1402 Linux failure
(`Install Dependencies`, infrastructure), this was a real assertion:

> `FAILED: buffer and texture slots may coexist across stages` (1 compute-stage check)

The case was this branch's own new test: it bound the **same** `ComputeBuffer` to
slot 0 of one stage and slot 3 of the next, which the one-resource-one-slot rule the
same branch introduces refuses by design. Tightening a validation rule requires
re-running the existing and new cases against it, not only the production code.
`89db3e9` gives the coexistence case a second buffer and adds the complementary case
that pins the refusal (same buffer on two slots across stages must be rejected), so
the rule now has both a positive and a negative assertion.

## Notes and limitations

- **Storage buffers are not GPU-exercised by this revision.** No shared HLSL stage in
  the build writes a `RWStructuredBuffer`, so no device evidence is claimed here; the
  first one is P2's, and `docs/architecture/fft-water-roadmap.md` now states that as
  an explicit P2 entry condition rather than a footnote.
- Vulkan and OpenGL accept texture slots only; a buffer binding reaches them in their
  own increments. OpenGL and Metal still report `SupportsComputeStages() == false`.
- **Correction to the API note in the P1.2 record**: per-test results are reachable,
  via `GET /api/v2/project/gh/netwarm007/GameEngineFromScratch/{build_num}/tests`,
  which returned the exact failing assertion above for jobs 8283 and 8284. Raw console
  output is still not exposed (`/api/v1.1/.../{build_num}/output`,
  `/api/v2/job/{uuid}/output`, `/api/v2/metadata/{uuid}` all 404), so test durations
  are not quoted.
- **Trigger behaviour recorded**: creating a pull request generates a webhook pipeline
  on the head revision (1405 here); pushing a new branch or force-pushing does not,
  so those still need a manual `POST /api/v2/project/.../pipeline`.
- Compute cost remains unmeasured, so no P5 budget exists.
