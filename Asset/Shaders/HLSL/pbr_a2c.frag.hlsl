// pbr_a2c.frag - alpha-to-coverage permutation of pbr.frag (K-41 quality
// round 4, SpeedTree roadmap step 2 completion).
//
// Every RHI enables alpha-to-coverage on the "PBR" pipeline whenever the
// framebuffer is multisampled (GPU Gems 3, section 4.6). A hard `discard`
// below alpha 0.5 defeats that mechanism: every surviving edge fragment then
// enters the coverage converter with alpha clamped away from 0, so leaf
// silhouettes stay binary per pixel instead of resolving through the MSAA
// coverage mask. This permutation drives coverage from the full smooth
// texture alpha, so partially transparent texels become dithered partial
// coverage that the MSAA resolve blends into soft, wind-stable edges.
//
// Implementation note: the permutation is produced textually so the two
// variants cannot drift apart. The `discard` statement of the shared source
// is neutralized through the preprocessor (verified to compile through dxc,
// glslang and SPIRV-Cross), and the entry-point rename gives CMake's
// per-name shader pipeline (cso/spv/glsl/metal, entry pbr_a2c_frag_main) a
// distinct program to load. Changes to pbr.frag.hlsl apply here
// automatically; no second copy of the lighting model exists.
#define pbr_frag_main pbr_a2c_frag_main
#define discard ;
#include "pbr.frag.hlsl"
