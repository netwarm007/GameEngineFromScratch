#include "cbuffer.h"
#include "vegetation-wind.hlsl"
#include "vsoutput.h.hlsl"

struct pbr_a2v {
    float3 inputPosition : POSITION;
    float3 inputNormal : NORMAL;
    float4 inputUV : TEXCOORD0;
    float3 inputTangent : TANGENT;
    MYGE_INSTANCE_LOCATION(4) float4 instanceTransformRow0 : TEXCOORD4;
    MYGE_INSTANCE_LOCATION(5) float4 instanceTransformRow1 : TEXCOORD5;
    MYGE_INSTANCE_LOCATION(6) float4 instanceTransformRow2 : TEXCOORD6;
    MYGE_INSTANCE_LOCATION(7) float4 instanceTransformRow3 : TEXCOORD7;
};

pbr_vert_output pbr_vert_main(pbr_a2v a)
{
    pbr_vert_output o;
    Matrix4X4f pbr_instance_transform;
    pbr_instance_transform[0] = a.instanceTransformRow0;
    pbr_instance_transform[1] = a.instanceTransformRow1;
    pbr_instance_transform[2] = a.instanceTransformRow2;
    pbr_instance_transform[3] = a.instanceTransformRow3;
    Matrix4X4f worldMatrix = mul(pbr_instance_transform, modelMatrix);
    float3 windPosition = ApplyVegetationWind(
        a.inputPosition, float3(0.0f, 0.0f, 0.0f),
        vegetationWindDirection, vegetationWindStrength,
        vegetationWindPhase, vegetationWindMode);

    o.v_world = mul(float4(windPosition, 1.0f), worldMatrix);
    o.v = mul(o.v_world, viewMatrix);
    o.pos = mul(o.v, projectionMatrix);
    o.normal_world = normalize(mul(float4(a.inputNormal, 0.0f), worldMatrix));
    o.normal = normalize(mul(o.normal_world, viewMatrix));
    float3 tangent = mul(float4(a.inputTangent, 0.0f), worldMatrix).xyz;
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
    float3 bitangent = cross(o.normal_world.xyz, tangent);
    o.TBN = float3x3(float3(tangent), float3(bitangent), float3(o.normal_world.xyz));
    float3x3 TBN_trans = transpose(o.TBN);
    o.v_tangent = mul(o.v_world.xyz, TBN_trans);
    o.camPos_tangent = mul(camPos.xyz, TBN_trans);
    o.uv.x = a.inputUV.x;
    o.uv.y = 1.0f - a.inputUV.y;
    o.bakedUV = float2(a.inputUV.z, 1.0f - a.inputUV.w);

    return o;
}
