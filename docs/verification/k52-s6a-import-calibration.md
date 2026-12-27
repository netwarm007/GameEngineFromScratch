# K-52 S6a — p01 character import calibration (Viewer / D3D12)

Task: import the deterministic `p01.glb` (VRM-55 bone rig + embedded PBR) into the
engine as OpenGEX, load it in the Viewer with CPU skinning, and produce a qualified
first-frame render of the character in view. This record documents the import
contract, the root causes fixed, the evidence, and the known limitations carried to
S6b / S4.5.

- Branch: `agents/k52-s6a`
- Source asset: `Asset/Characters/p01/mesh/p01.glb` (tracked, deterministic)
- Export script: `scripts/export_p01_ogex.py` (system Python + numpy + Pillow)
- Generated asset: `Asset/Characters/p01/mesh/p01.ogex` (+ `p01_noanim.ogex`)
- Extracted textures: `Asset/Characters/p01/mesh/textures/{Color,Normal,MetallicRoughness}.png`

## Export contract

`export_p01_ogex.py` reads the GLB binary directly (no Blender 2.7x dependency):

- Z-up, distance metric 1.0. OGEX row-vector `float[16]` = column-vector matrix
  column-major flatten; bone `Skeleton Transform` stores the forward bind world
  (engine inverts the inverse-bind matrices).
- 55 joints, 9394 vertices, 14529 triangles, 2 clips (idle / walk).
- Vertex streams: `position` (float3), `normal` (float3), `texcoord` (float2),
  `tangent` (float3). `COLOR_1` is written unless `--no-color1` but is not consumed
  by the engine (see below).
- Triangle winding flipped `[:, [0, 2, 1]]` (glTF CCW -> engine CW front,
  `FrontCounterClockwise = FALSE`).
- Camera node `p01_camera` at `(3.5, 0, 0.9)` targeting `(0, 0, 0.85)`, fov 0.5,
  near 0.1, far 100 — frames the full 1.65 m character (~85-90% viewport height).
- Flags: `--no-color1`, `--no-anim` (static pose, used for render determinism),
  `--debug-cube` (unskinned reference cube).

## Root causes fixed

1. **Character invisible (alpha cutout).** The export originally wrote
   `Texture (attrib = "baseColor")` / `"metallicRoughness"`. The engine
   `SceneObjectMaterial::SetTexture` only recognizes
   `diffuse` / `normal` / `metallic` / `roughness` / `ao` / `height`; the glTF-style
   attribs were silently dropped, leaving `m_BaseColor` at its default
   `{0,0,0,0}`. The solid fallback diffuse then had alpha 0 and `pbr.frag`
   (`if (alpha < 0.5) discard`) discarded every fragment. Fix: export uses
   `diffuse` (Color.png), `normal` (Normal.png), `metallic` (MetallicRoughness.png).
   Color.png is forced to RGBA alpha = 255; MetallicRoughness.png is repacked from
   the glTF layout (G = roughness, B = metallic) to the engine `metallicMap` layout
   (R = metallic, G = roughness, B = AO = 1) that `pbr.frag` samples.

2. **Texture mapped upside-down ("mosaic").** The shared `pbr.vert` / `npr.vert`
   sample with `uv.y = 1 - inputUV.y` (GL bottom-left origin). glTF `TEXCOORD_0` is
   top-left origin, so the export pre-flips V (`texcoord.y = 1 - glTF_v`). Without
   this the face / cloth atlas islands land on the wrong body parts. Verified by
   A/B: diffuse-only without flip = scrambled islands; with flip = face skin,
   navy uniform + white shirt + gold trim, legs, black boots all on the correct
   regions.

3. **Camera too close.** Original camera at 0.8 m showed an extreme close-up of the
   torso; pulled back to 3.5 m for a full-body first frame.

4. **COLOR_1 stalls DrawBatch (engine).** `Framework/Parser/OGEX.cpp` `ParseMesh`
   skips `attrib == "color"`: the D3D12 input layout consumes only
   position / normal / texcoord / tangent (<= 4 streams); importing COLOR_1 as a 5th
   stream stalls DrawBatch. The channel is retained in the OGEX data for S6b (npr
   line width) but not consumed yet.

5. **Thin-shell back-face culling.** The default PBR pipeline culls
   `CULL_FACE_MODE::BACK` (required by the planar-shadow contract asserted in
   `RenderServicesTest`: main pass BACK, shadow passes FRONT). The character's
   skirt / hair cards are thin shells with mixed winding / inward face normals, so
   single-sided culling leaves black holes (face, skirt sides). Fix: a dedicated
   `"PBR Double Sided"` pipeline (`CULL_FACE_MODE::NONE`, same PBR shaders whose
   `pbr.frag` already shades back faces with two-sided lighting) is registered, and
   `GeometrySubPass::Draw` selects it when any scene material sets the new
   `double_sided` param (`SceneObjectMaterial::GetDoubleSided`). The export marks the
   character material `double_sided = 1`. The default `"PBR"` pipeline stays BACK,
   so the planar-shadow test is unchanged. Per-batch pipeline selection within a
   mixed scene is a follow-up (the whole geometry pass currently switches together).

## Evidence

- Engine PNG decode of Color.png is byte-identical to a reference Pillow decode
  (2048x2048 RGBA, pitch 8192, 16777216 bytes; raw dump compared, max diff 0).
- Vertex buffer strides confirmed: slot0/1/3 = 12 bytes (position/normal/tangent),
  slot2 = 8 bytes (texcoord); SRV binding matches `MyRS1` (CBV b12/b13 then t0-t11).
- First-frame screenshot `build-nprcheck/s6a_firstframe.png` (vision, qwen4-max):
  complete character head-to-boots, texture aligned to body regions, no missing
  faces / abnormal black patches, stable ~56 FPS — qualified first-frame evidence.
  (Vision JSON: `build-nprcheck/s6a_firstframe_vision.json`.)

## Determinism (two runs)

- OGEX export SHA-256 (run 1 == run 2):
  `F4F712A655778A3E858E34070CD77D9AFB4F726165F6E3EEDB739CB37074670C`
- Static-pose render (`p01_noanim.ogex`, two runs): the 3D character pixels are
  bit-identical; the only differing pixels (1915 of 772160, ~0.25%) are the live
  FPS / frame-time readout in the bottom debug bar (y 633-654). The animated
  (`p01.ogex`) capture differs only by animation phase at the 45 s screenshot gate.

## Known limitations / follow-ups

- **Tangent handedness (S6b / S4.5).** glTF `TANGENT` is VEC4 (w = bitangent sign);
  the engine input layout consumes only xyz (`R32G32B32_FLOAT`), so mirrored-UV
  islands lose handedness. Symmetric parts (e.g. hair) show a shading tint (hair
  reads silver-white rather than the authored dark). Fix requires a float4 tangent
  layout + `bitangent = cross(N, T) * w` in the shared shader; out of S6a scope.
- **COLOR_1 consumption (S6b).** Retained in OGEX, not consumed; npr line-width
  wiring is S6b.
- **Per-batch double-sided selection (S6b).** `GeometrySubPass` switches the whole
  geometry pass to `"PBR Double Sided"` when any material is double-sided; a mixed
  single/double-sided scene currently renders double-sided throughout. Per-batch
  pipeline selection is the follow-up.
- **Verification gate.** Local Windows D3D12 build + render verified here; the
  per-revision CircleCI result (Windows / Linux / macOS) is the verification gate
  and is recorded separately once the pipeline completes for the exact head SHA.