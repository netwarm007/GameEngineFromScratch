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
	// Leaf self-shadow (GPU Gems 3, section 4.3.1): push vegetation
	// casters half a card toward the light so planar leaf cards do not
	// shadow themselves. Authored wind mode 0 (none) and non-vegetation
	// batches (wind mode 0) stay unchanged.
	if (vegetationWindMode != 0) {
		float3 toLight;
		if (lights[light_index].lightType == 2) {
			// Directional light: lightDirection points along propagation.
			toLight = -normalize(lights[light_index].lightDirection.xyz);
		} else {
			toLight = normalize(lights[light_index].lightPosition.xyz - v.xyz);
		}
		v.xyz += toLight * 0.1f;
	}
	v = mul(v, lights[light_index].lightViewMatrix);
	o.pos = mul(v, lights[light_index].lightProjectionMatrix);

    return o;
}
