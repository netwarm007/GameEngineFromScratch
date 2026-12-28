# Source verification: D53 Vulkan switch self-diagnostics (`feat/k53-switch-selfdiagnostics`)

Tested source revision: `2f92edbf1a865d7eee5da25a46cefaf1cea87423`
(card D53, user ruling 2026-12-26 via Siju; branch
`feat/k53-switch-selfdiagnostics`, base master `20fb24d`; two commits:
feature `481d92c` + signature fix `2f92edb`).

## Exact-revision full CI

[CircleCI pipeline 1366](https://app.circleci.com/pipelines/github/netwarm007/GameEngineFromScratch/1366),
pipeline ID `1677f0b1-4c2d-4dc0-a142-1c487091b237`, workflow
`63ed8622-5f71-40d6-9854-5edfce860188` (`build-and-test`) = **success,
17/17 jobs** on Windows, Linux (OpenGL llvmpipe + Vulkan) and macOS
(Metal + MoltenVK), including the switch/reconstruct matrix jobs.

## Attempt history

Pipeline 1365 (revision `481d92c`) failed all three platform builds in
compile: `vkEnumerateInstanceLayerProperties` takes two arguments
(`pLayerCount, pProperties`); the new code had copied the three-argument
shape of `vkEnumerateInstanceExtensionProperties`. Fixed in `2f92edb`
(signature-only change) and re-verified as 1366 above. This is recorded per
the card rule that a red attempt is never silently replaced.

## Local and native evidence

- Local MSVC: `Runtime/RhiSwitch.cpp` compiled clean both with and without
  `HAS_VULKAN` forced (`/DHAS_VULKAN`), so the guarded call site and the
  interface declaration are syntax-verified on this machine; the Vulkan TU
  has no local toolchain (no SDK here) and is compiled by all three CI
  platforms instead — including the Windows/D3D12 build that still links
  `RhiCompositionVulkan.cpp` under `HAS_VULKAN`.
- Behavioral scope: the dump only executes on the settle-exhausted
  (deadlock-attribution) path when the active backend is Vulkan. The full
  CI matrix passing means the normal switch flows (windows_matrix_switch_*,
  reconstruct_*) are unchanged — the added code never runs on green
  switches; on Linux/mac Vulkan switch legs the function may run at
  timeout, and the workflow shows no regression from it (never-throw by
  construction).
- Artifacts: switch-run logs from the matrix jobs remain the place where a
  future unsettled switch will carry the `[RhiSwitch][vulkan-diag]` line
  (layers = ICD view; devices = names/types/api/driver), which is the
  K-37 field-attribution deliverable of this card.

## Limitations

The diagnostics create an extension-free instance; on a driver where that
instance creation itself fails, the line degrades to the failure code
instead, which is still attribution data but without the device list.
No surface-support probing is performed (would require the live window);
recorded as the accepted scope boundary of D53.
