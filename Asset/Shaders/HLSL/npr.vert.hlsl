#include "cbuffer.h"
#include "vsoutput.h.hlsl"

// K-47 NPR (anime-stylized) vertex stage — S1 scaffold.
// Mirrors pbr.vert.hlsl's transform path so the character batch keeps the
// shared a2v layout and the CPU-skinning contract (the engine blends the
// bone palette before this stage; see Framework/SceneGraph/SceneSkinning.cpp
// and ai-character-workflow-plan.md §3.2 item 6). The tangent-space matrix
// (MATRIX0) and the tangent attributes are deliberately absent: matrix
// interpolation is the riskiest SPIRV-Cross Metal output (§3.2 item 2), and
// the ramp shading only consumes the world-space normal and UV. The UV V
// flip matches pbr.vert.hlsl so character textures keep the glTF V-up
// convention without a second flip in the exporter.
npr_vert_output npr_vert_main(a2v a)
{
    npr_vert_output o;
    Matrix4X4f worldMatrix = mul(GetInstanceTransform(a), modelMatrix);
    o.v_world = mul(float4(a.inputPosition, 1.0f), worldMatrix);
    o.v = mul(o.v_world, viewMatrix);
    o.pos = mul(o.v, projectionMatrix);
    o.normal_world = normalize(mul(float4(a.inputNormal, 0.0f), worldMatrix));
    o.normal = normalize(mul(o.normal_world, viewMatrix));
    o.uv.x = a.inputUV.x;
    o.uv.y = 1.0f - a.inputUV.y;

    return o;
}
