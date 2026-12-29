#include "functions.h.hlsl"
#include "vsoutput.h.hlsl"

// K-33 deferred lighting resolve (design: deferred-rendering-and-gfx-config-plan.md).
// Consumes the G-buffer written by gbuffer.frag.hlsl:
//   G0 = linear albedo RGB + material alpha
//   G1 = octahedral normal (rg), roughness (b), metallic (a)
// and lights the scene into the final color target with the same
// DirectLighting/ImageBasedAmbient stages the forward path uses.
//
// The pass re-renders the scene geometry instead of covering the screen with a
// triangle: the replayed interpolants give the exact world position and view
// vector, so the resolve never needs the depth attachment as a shader resource
// (which every backend would have to bind differently), and the depth-equal
// test rejects both the background and the fragments the G-buffer pass
// discarded for alpha cutout.
//
// G0/G1 arrive through the aoMap/heightMap slots (see the gbuffer0/gbuffer1
// aliases in cbuffer.h); no material texture is read here.

// Octahedral decode: inverse of PackOctahedral in gbuffer.frag.hlsl.
float3 UnpackOctahedral(float2 p) {
  p = p * 2.0f - 1.0f;
  float3 n = float3(p.x, p.y, 1.0f - abs(p.x) - abs(p.y));
  const float2 t = 1.0f - abs(n.yx);
  if (n.z < 0.0f) {
    n.x = n.x >= 0.0f ? t.x : -t.x;
    n.y = n.y >= 0.0f ? t.y : -t.y;
  }
  return normalize(n);
}

MYGE_ROOT_SIGNATURE(MyRS1)
float4 deferredlight_frag_main(pbr_vert_output _entryPointOutput) : SV_Target {
  // SV_Position in a pixel shader is the pixel center, and the G-buffer is
  // exactly framebuffer-sized, so dividing by the target's own dimensions
  // lands on this pixel's texel center on every backend; no viewport constant
  // is needed.
  uint gbWidth, gbHeight;
  gbuffer0.GetDimensions(gbWidth, gbHeight);
  const float2 screenUV = float2(_entryPointOutput.pos.x / (float)gbWidth,
                                 _entryPointOutput.pos.y / (float)gbHeight);
  const float4 albedoAlpha = gbuffer0.SampleLevel(samp0, screenUV, 0.0f);
  const float4 normalRoughMetal = gbuffer1.SampleLevel(samp0, screenUV, 0.0f);

  const float3 albedo = albedoAlpha.rgb;
  const float alpha = albedoAlpha.a;
  const float rough = normalRoughMetal.b;
  const float meta = normalRoughMetal.a;
  float3 N = UnpackOctahedral(normalRoughMetal.rg);

  const float3 worldPos = _entryPointOutput.v_world.xyz;
  const float camDistance = length(camPos.xyz - worldPos);
  const float3 V = normalize(camPos.xyz - worldPos);
  // Two-sided leaf cards: flip the shading normal toward the viewer and drop
  // the specular lobe, exactly as the forward path does.
  const bool backFace = dot(N, V) < 0.0f;
  if (backFace) N = -N;
  const float3 R = reflect(-V, N);
  const float3 F0 = lerp(0.04f.xxx, albedo, meta);

  const float3 Lo = DirectLighting(N, V, albedo, rough, meta, F0, backFace,
                                   worldPos, camDistance);
  // Ambient occlusion is not in the two-target G-buffer (its slot carries G0
  // while this pass runs), so the ambient term assumes full occlusion.
  const float3 ambient =
      ImageBasedAmbient(N, V, R, albedo, rough, meta, F0, 1.0f);

  float3 linearColor = ambient + Lo;

  // tone mapping
  linearColor = reinhard_tone_mapping(linearColor);

  // gamma correction
  linearColor = gamma_correction(linearColor);

  return float4(linearColor, alpha);
}
