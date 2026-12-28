#include "cbuffer.h"
#include "vsoutput.h.hlsl"

// K-47 NPR inverted-hull outline vertex stage (k52-s6b). Extrudes the silhouette
// along the screen-space normal; the "NPR Outline" pipeline culls FRONT so only
// the expanded back faces survive as a continuous outline band (the boot-line
// shard acceptance baseline: a continuous band, not Freestyle-style fragments).
//
// Line weight is authored, not uniform: the character carries a glTF COLOR_1
// "LineControl" vertex colour (s15 manifest: face/eye = 0, crease >= 40deg = 1,
// hair = 1, soft = 0.5) which the importer exposes as a 5th vertex stream
// (a2v_full_color::inputLineColor). The R channel scales the extrusion per vertex,
// so hair keeps its full band, face regions fall to the floor, and hair tips /
// region borders taper with the interpolated channel (NetEase shell line-width
// control, docs/architecture/k47-s6-preparation.md §7). The floor keeps the outer
// band closed: a fully zeroed vertex would pinch the silhouette open, which reads
// as a missing line rather than as line weight. Interior lines are out of scope —
// the hull pass cannot emit them and the texture already carries hand-painted ones.
//
// All of this is per-vertex data: no constant buffer, root signature or descriptor
// range is added, so the pass is independent of the k48/D44 resource-layout table.
// The ink tone and any further authoring arrive with NPRConstants (b14) later.
outline_vert_output outline_vert_main(a2v_full_color a)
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
    // a silhouette band.
    const float4 viewPos0 = mul(float4(worldPos, 1.0f), viewMatrix);
    const float dist = max(length(viewPos0.xyz), 0.1f);
    // Screen-space width clamp: below kNearWidthDist the band stops shrinking,
    // above kFarWidthDist it stops growing, so close-ups neither fatten nor do
    // distant shots thin out.
    const float kNearWidthDist = 2.0f;
    const float kFarWidthDist = 6.0f;
    const float kBaseLineWidth = 0.0016f;
    const float kAuthoredLineFloor = 0.25f;

    const float authored = saturate(a.inputLineColor.r);
    const float lineWeight = max(authored, kAuthoredLineFloor);
    const float outlineWidth =
        kBaseLineWidth * lineWeight * clamp(dist, kNearWidthDist, kFarWidthDist);
    worldPos += normalWorld * outlineWidth;

    o.pos = mul(mul(float4(worldPos, 1.0f), viewMatrix), projectionMatrix);
    return o;
}