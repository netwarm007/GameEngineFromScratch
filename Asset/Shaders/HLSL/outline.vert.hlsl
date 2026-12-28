#include "cbuffer.h"
#include "vsoutput.h.hlsl"

// K-47 NPR inverted-hull outline vertex stage (k52-s6b). Extrudes the silhouette
// along the screen-space normal; the "NPR Outline" pipeline culls FRONT so only
// the expanded back faces survive as a continuous outline band (the boot-line
// shard acceptance baseline: a continuous band, not Freestyle-style fragments).
//
// The width is a placeholder constant for now. COLOR_1.R per-vertex modulation
// (face R=0 -> no line), camera-distance clamp tuning and hair-tip/corner taper
// arrive with the NPRConstants buffer (b14, D44-gated) in S6b WP4; this stage
// already keeps the width roughly screen-space constant by scaling with view
// distance.
outline_vert_output outline_vert_main(a2v a)
{
    outline_vert_output o;
    Matrix4X4f worldMatrix = mul(GetInstanceTransform(a), modelMatrix);
    float3 worldPos = mul(float4(a.inputPosition, 1.0f), worldMatrix).xyz;
    float3 normalWorld =
        normalize(mul(float4(a.inputNormal, 0.0f), worldMatrix).xyz);

    // Extrude the shell OUTWARD along the world normal (a real 3D offset, not a
    // screen-space xy shift): on the character's thin-shell geometry a pure
    // clip-space xy offset leaves the hull back faces coincident in depth with
    // the base front faces and z-fights. The world-space offset separates them in
    // depth so the base pass overwrites the interior and the hull survives only as
    // a silhouette band. Width scales with view distance to stay roughly constant
    // on screen (placeholder; NPRConstants + COLOR_1.R author it in WP4).
    const float4 viewPos0 = mul(float4(worldPos, 1.0f), viewMatrix);
    const float dist = max(length(viewPos0.xyz), 0.1f);
    const float outlineWidth = 0.0016f * dist;
    worldPos += normalWorld * outlineWidth;

    o.pos = mul(mul(float4(worldPos, 1.0f), viewMatrix), projectionMatrix);
    return o;
}