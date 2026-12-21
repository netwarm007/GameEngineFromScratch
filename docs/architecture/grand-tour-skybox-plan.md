# Grand Tour static HDR sky integration

Status: proposed. The goal is to display the authored sky and use it for
image-based lighting (IBL) in the GEFS Viewer. This does not depend on FFT
water, and does not add dynamic clouds, a day/night cycle or an atmosphere
renderer. A small scene is sufficient for the first implementation and
verification; the full continuous Grand Tour scene is a downstream consumer.

## Input and existing support

- The authored assets are `GEFS_Regional_Sky.exr` (4096 × 2048 linear HDR
  panorama) and `Skybox/{px,nx,py,ny,pz,nz}.exr` (1024 × 1024 per face).
  They contain the static clouds, sun disk and halo. The matching Blender
  directional light uses the same sun vector, at azimuth 38° from +X toward
  +Y and elevation 26° in the Z-up scene. The panorama, faces and reference
  renders currently live outside this repository; arrange access before baking
  the final asset. Use existing repo assets for loader tests before then.
- [SceneResourceLoader](../../Framework/Manager/SceneResourceLoader.cpp)
  supports DDS and Radiance HDR, not OpenEXR. The existing
  [cmft recipe](../../hdr_skybox.bat) is a starting point for offline baking,
  not an EXR importer.
- [Scene](../../Framework/SceneGraph/Scene.hpp) defaults to
  `Textures/hdr/spruit_sunrise`. The
  [skybox object](../../Framework/SceneGraph/SceneObjectSkyBox.hpp) already
  describes all three face sets. The
  [skybox shader](../../Asset/Shaders/HLSL/skybox.frag.hlsl) draws the visible
  sky and the [PBR shader](../../Asset/Shaders/HLSL/pbr.frag.hlsl) samples
  its IBL. The [OGEX parser](../../Framework/Parser/OGEX.cpp) already supports
  directional lights; it does not bind this environment to the scene.

## Work and acceptance

| Step | Work and completion evidence |
| --- | --- |
| Asset bake | Convert the linear source offline; use the existing half-float DDS convention. Produce 18 files: six visible faces, six diffuse irradiance faces and six prefiltered specular radiance faces with a consistent mip chain. Check face order, row orientation, format, dimensions and mip counts. Match the existing packing: irradiance faces fit mip 1 of the visible cube (512 × 512 for 1024 × 1024 sky faces); radiance starts at the same size as the visible faces. Record the input hash and reproducible baking steps. Do not bake Blender's display transform into IBL. |
| Per-scene selection | Provide a scene-scoped reference to the complete environment set using the asset-loading conventions. Test that a fixture scene can select it, a scene without an explicit environment keeps its existing default, and an explicitly configured incomplete set produces a clear error instead of mixing skies or silently substituting the default. Do not replace the global `spruit_sunrise` files. |
| Viewer verification | Use a Z-up fixture with a shadow caster and both diffuse and glossy material samples. Capture actual Viewer output looking around all six faces: test horizon and seam continuity, sun position versus shadow direction, diffuse illumination and reflections at more than one roughness. Calibrate direct light and exposure separately from the IBL so the disk does not imply a second sun. Compare against the Blender reference without requiring identical tone mapping. Verify the exact implementation revision on enabled Windows, Linux and macOS CI, with visual evidence for the supported backends. |

Asset baking and scene selection can start in parallel. The fixture
verification needs both; the verified sky/IBL set can then be reused by Grand
Tour and the FFT water shading milestone.
