#include "cbuffer.h"
#include "vegetation-wind.hlsl"

struct point_shadow_output
{
    float4 pos : SV_POSITION;
    float3 worldPos : TEXCOORD0;
    uint slice : SV_RENDERTARGETARRAYINDEX;
};

point_shadow_output shadowmap_omni_metal_vert_main(a2v_pos_only a, uint face : SV_InstanceID)
{
    point_shadow_output o;
    face %= 6;
    float3 windPosition = ApplyVegetationWind(
        a.inputPosition, float3(0.0f, 0.0f, 0.0f),
        vegetationWindDirection, vegetationWindStrength,
        vegetationWindPhase, vegetationWindMode);
    float4 world = mul(mul(float4(windPosition, 1.0f),
                           GetInstanceTransform(a)), modelMatrix);
    o.pos = mul(world, shadowMatrices[face]);
    o.worldPos = world.xyz;
    o.slice = face;
    return o;
}
