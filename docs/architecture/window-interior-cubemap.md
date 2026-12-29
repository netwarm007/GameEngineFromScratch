# Window/interior cubemap support

## Purpose

Add one reusable cubemap provider to the RHI/scene pipeline. The same capture
asset may serve two consumers:

1. Indoor PBR/IBL: apartment or room-specific cubemap lighting.
2. Exterior window rendering: the cubemap supplies a realistic or stylized
   interior view in glazed window surfaces.

Cubemap support is independent of vegetation and K-41. It must not alter
K-41 growth structure or appearance parameters.

## Required behavior

- Capture or author six cubemap faces for an interior room type.
- Resolve a cubemap name by room type/building instance.
- Expose cubemap sampling to PBR shaders and window/glass materials.
- Support D3D12, OpenGL and Vulkan without backend-specific shader copies.
- Preserve alpha, glass roughness and existing window transmittance behavior.
- Cache and lifetime-manage cubemap resources with the scene.
- Interior PBR is isolated from the outdoor skybox IBL by default. The room
  probe/cubemap is only a local interior illumination/reflection source.
- Exterior light transmitted through doors/windows is modeled separately,
  preferably through window-light proxy meshes or portal/proxy lights. It must
  not be automatically coupled to the skybox IBL used by the exterior.
- Default indoor lighting, window-open daylight transmission and window-closed
  baselines must be configurable and tested independently.
- Add interior probes only after room geometry, interior finishes and furniture
  placement are stable. Probe positions must not alter or move furniture.
- A probe captures a complete room interior cubemap, stored with room provenance
  and object/equipment state. It must be excluded from the visible scene.
- Octahedral cubemap-face compression is an optional implementation mode:
  preserve standard cubemap support as the fallback and report storage/quality
  tradeoffs before enabling it as default.
- Existing K-40 skybox support is reused only when already merged and available;
  otherwise it is a non-blocking follow-up.

## Acceptance

- Interior PBR: representative room capture visible through IBL in Viewer.
- Exterior window: a window shows the selected interior cubemap with no
  opaque-card, missing-texture or black-face artifact.
- 82 or newer layout tests remain passing.
- RHI tests cover cubemap upload, sampling, lifetime and backend parity.
- Real Viewer checks cover at least one apartment interior and one street-front
  window.
- No change to locked building geometry, routes, collision chunks or furniture
  room bounds.

## Implementation

- Shared CPU provider: `Framework/SceneGraph/InteriorCubemap.hpp` authors or
  accepts six captured faces (`+X,-X,+Y,-Y,+Z,-Z`, the existing skybox face
  order), validates square linear RGBA16F faces with a complete box-filtered
  mip chain, and preserves alpha. `InteriorCubemapCache` is scene-owned and
  resolves by `roomType` or `roomType@buildingInstance` with LRU eviction,
  stable insertion-order slice indices, hit/miss/eviction counters and explicit
  `Clear()` lifetime release.
- Asset source reuse: the existing skybox naming/location convention
  (`<prefix>_<face>.<ext>`) and `IAssetReader` search path are reused through
  `InteriorCubemapFaceNames` and `SceneResourceLoader`. Missing assets fall
  back to the authored procedural room cubemap; no missing-texture card or
  black face is produced. PNG/8-bit assets are linearised and converted to
  RGBA16F.
- Rendering: `interiorCubemaps` is an independent cube-array binding (`t12`)
  separate from the exterior `skybox` (`t10`), so both sources can be active
  in one scene. D3D12, OpenGL and Vulkan upload/interleave the cube array with
  shared shader code; Metal keeps the shared skybox path. Materials opt in via
  `interior_cubemap_mode` (bit 0 interior IBL, bit 1 window/glass interior
  view), optional `interior_cubemap` name and `interior_cubemap_intensity`.
  Interior IBL replaces ambient irradiance/reflection with the interior
  cubemap and does not mix skybox IBL. Window materials sample the interior
  cubemap through the pane using glass roughness and transmittance while
  retaining authored alpha.
- Scene selection: `Scene::SetActiveInteriorCubemap(room, instance)` and
  `GEFS_INTERIOR_CUBEMAP=room[@instance]` select the scene default;
  `GEFS_INTERIOR_CUBEMAP_SOURCE` + `GEFS_INTERIOR_CUBEMAP_EXT` select an
  explicit asset prefix. `GEFS_INTERIOR_CUBEMAP_SOURCE` is optional.
- Room provenance: the shipped fallback faces are deterministic authored
  cubemaps (`apartment`, `shop`, `stockroom`), not captured from procedural-city
  geometry/furniture, which is absent from this branch. No geometry, room
  bounds, furniture, K-41 or appearance parameters are modified.
- Optional follow-ups (not blockers): octahedral cubemap compression
  (standard cube array remains the fallback), captured real-room probes once
  geometry/furniture are stable, Metal interior array upload, and the K-40
  skybox selection UI if/when merged.
- Local device note: this Windows machine's AMD Vulkan driver lacks
  `VK_KHR_surface_maintenance1`/`VK_EXT_surface_maintenance1`, so native Vulkan
  windowed Viewer initialization is unavailable locally; Vulkan resources,
  pipelines, shader ABI and offscreen graphics tests run headless.

## Non-goals

- No building-room geometry redesign.
- No K-41 species morphology or appearance changes.
- No seasonal or weather simulation.
- No external network/API dependence.
