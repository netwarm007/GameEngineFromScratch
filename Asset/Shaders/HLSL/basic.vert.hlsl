#include "cbuffer.h"
#include "vegetation-wind.hlsl"
#include "vsoutput.h.hlsl"

basic_vert_output basic_vert_main(a2v a)
{
    basic_vert_output o;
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
    o.uv.x = a.inputUV.x;
    o.uv.y = 1.0f - a.inputUV.y;

    return o;
}
