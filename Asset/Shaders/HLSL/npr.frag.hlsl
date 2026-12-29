#include "functions.h.hlsl"
#include "vsoutput.h.hlsl"

// K-47 NPR fragment stage — S1 scaffold of the stylized ramp line
// (ai-character-workflow-plan.md §3.3): band-quantized diffuse instead of
// the Cook-Torrance loop, a shadow *tint* rather than darkening, an alpha
// cutout at 0.5 matching the PBR line's discard rule, and no tone map so
// the authored ramp colours survive (gamma is kept). The tuning knobs
// (band colours from the approved colour key, outline width, ramp count)
// arrive with the NPRConstants buffer in S6 — they need a MyRS1 and
// descriptor-shift extension that is a cross-backend change (§7.4 item 4).
// Until then the band edges and the tint are placeholder constants.
MYGE_ROOT_SIGNATURE(MyRS1) float4 npr_frag_main(npr_vert_output _entryPointOutput)
    : SV_Target {
  float2 texCoords = _entryPointOutput.uv;
  float3 albedo =
      inverse_gamma_correction(diffuseMap.Sample(samp0, texCoords).rgb);
  float alpha = diffuseMap.Sample(samp0, texCoords).a;
  // Alpha cutout parity with pbr.frag.hlsl (and §1.6: threshold 0.5).
  if (alpha < 0.5f) discard;

  const float3 N = normalize(_entryPointOutput.normal_world.xyz);

  // Accumulate the diffuse-light term; NPR bands quantize it, so only the
  // lambert factor and attenuation are needed here.
  float ndl = 0.0f;
  for (int i = 0; i < numLights; i++) {
    Light light = lights[i];
    float3 toLight = light.lightPosition.xyz - _entryPointOutput.v_world.xyz;
    float dist = max(length(toLight), 1e-4f);
    float3 L = toLight / dist;
    float atten = apply_atten_curve(dist, light.lightDistAttenCurveType,
                                    light.lightDistAttenCurveParams);
    ndl += max(dot(N, L), 0.0f) * atten;
  }

  // Three bands (shadow / base / highlight) with a soft edge parameter.
  const float softEdge = 0.05f;
  float shadeMix = smoothstep(0.35f - softEdge, 0.35f + softEdge, ndl);
  float highMix = smoothstep(0.85f - softEdge, 0.85f + softEdge, ndl);
  const float3 shadowTint = float3(0.70f, 0.74f, 0.88f);
  float3 bandColor = lerp(shadowTint, float3(1.0f, 1.0f, 1.0f), shadeMix);
  bandColor = lerp(bandColor, float3(1.12f, 1.12f, 1.12f), highMix);

  float3 linearColor = albedo * bandColor;

  // No tone map on the character line (§3.3); gamma kept.
  linearColor = gamma_correction(linearColor);

  return float4(linearColor, alpha);
}
