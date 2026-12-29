#include "cbuffer.h"
#include "vegetation-wind.hlsl"
#include "vsoutput.h.hlsl"

pbr_vert_output pbr_vert_main(a2v a)
{
    pbr_vert_output o;
    Matrix4X4f worldMatrix = mul(GetInstanceTransform(a), modelMatrix);
    float3 windPosition = ApplyVegetationWind(
        a.inputPosition, float3(0.0f, 0.0f, 0.0f),
        vegetationWindDirection, vegetationWindStrength,
        vegetationWindPhase, vegetationWindMode);

    o.v_world = mul(float4(windPosition, 1.0f), worldMatrix);
    o.v = mul(o.v_world, viewMatrix);
    o.pos = mul(o.v, projectionMatrix);
    o.normal_world = normalize(mul(float4(a.inputNormal, 0.0f), worldMatrix));
    o.normal = normalize(mul(o.normal_world, viewMatrix));
    float3 tangent = mul(float4(a.inputTangent.xyz, 0.0f), worldMatrix).xyz;
    tangent = tangent - (o.normal_world.xyz * dot(tangent, o.normal_world.xyz));
    // Meshes without a tangent stream (for example the procedural vegetation
    // packages) leave the attribute at zero; normalize(0) is NaN on DXC and
    // SPIR-V, so fall back to an orthonormal basis derived from the normal.
    const float tangentLengthSq = dot(tangent, tangent);
    if (tangentLengthSq > 1e-12f) {
        tangent = tangent * rsqrt(tangentLengthSq);
    } else {
        const float3 helper =
            abs(o.normal_world.z) < 0.999f ? float3(0.0f, 0.0f, 1.0f)
                                           : float3(1.0f, 0.0f, 0.0f);
        tangent = normalize(cross(helper, o.normal_world.xyz));
    }
    // glTF tangent.w carries the bitangent sign (mirrored-UV handedness); legacy
    // float3 tangents are padded to w=+1 by the importer, and a zero tangent
    // (no stream) falls back to w=+1 so the generated basis is unchanged
    // (k52-s6b).
    const float handedness = a.inputTangent.w == 0.0f ? 1.0f : sign(a.inputTangent.w);
    float3 bitangent = cross(o.normal_world.xyz, tangent) * handedness;
    o.TBN = float3x3(float3(tangent), float3(bitangent), float3(o.normal_world.xyz));
    float3x3 TBN_trans = transpose(o.TBN);
    o.v_tangent = mul(o.v_world.xyz, TBN_trans);
    o.camPos_tangent = mul(camPos.xyz, TBN_trans);
    o.uv.x = a.inputUV.x;
    o.uv.y = 1.0f - a.inputUV.y;

    return o;
}
