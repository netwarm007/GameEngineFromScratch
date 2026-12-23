#include "cbuffer.h"
#include "vegetation-wind.hlsl"
#include "vsoutput.h.hlsl"

////////////////////////////////////////////////////////////////////////////////
// Vertex Shader
////////////////////////////////////////////////////////////////////////////////
pos_only_vert_output shadowmap_vert_main(a2v_pos_only a)
{
    pos_only_vert_output o;
    float3 windPosition = ApplyVegetationWind(
        a.inputPosition, float3(0.0f, 0.0f, 0.0f),
        vegetationWindDirection, vegetationWindStrength,
        vegetationWindPhase, vegetationWindMode);
	// Calculate the position of the vertex against the world, view, and projection matrices.
	float4 v = float4(windPosition.xyz, 1.0f);
	v = mul(mul(v, GetInstanceTransform(a)), modelMatrix);
	v = mul(v, lights[light_index].lightViewMatrix);
	o.pos = mul(v, lights[light_index].lightProjectionMatrix);

    return o;
}
