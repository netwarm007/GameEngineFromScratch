#include "functions.h.hlsl"
#include "vsoutput.h.hlsl"

// K-33 deferred geometry pass (design: deferred-rendering-and-gfx-config-plan.md).
// Fills the G-buffer instead of lighting:
//   G0 = linear albedo RGB + material alpha
//   G1 = octahedral view-facing normal (rg, [0,1]), roughness (b), metallic (a)
// The lighting resolve pass consumes these; no light evaluation happens here.
// Sampling and normal conventions mirror pbr.frag.hlsl (same textures, same
// 2.0f - 1.00392f UNORM decode and TBN space) so forward and deferred produce
// matching materials.
struct GBufferOutput {
  float4 albedoAlpha : SV_Target0;
  float4 normalRoughMetal : SV_Target1;
};

// Octahedral encoding (Karis, PBR course): unit direction -> [0,1]^2.
float2 PackOctahedral(float3 n) {
  n /= (abs(n.x) + abs(n.y) + abs(n.z));
  float2 p = n.xy;
  if (n.z < 0.0f) {
    const float2 ap = abs(p);
    p.x = p.x >= 0.0f ? 1.0f - ap.y : ap.y - 1.0f;
    p.y = p.y >= 0.0f ? 1.0f - ap.x : ap.x - 1.0f;
  }
  return p * 0.5f + 0.5f;
}

MYGE_ROOT_SIGNATURE(MyRS1)
GBufferOutput gbuffer_frag_main(pbr_vert_output _entryPointOutput) {
  const float2 texCoords = _entryPointOutput.uv;

  float3 albedo =
      inverse_gamma_correction(diffuseMap.Sample(samp0, texCoords).rgb);
  const float alpha = diffuseMap.Sample(samp0, texCoords).a;
  // Same alpha cutout policy as the forward path (leaf-card atlases).
  if (alpha < 0.5f) discard;
  const float meta = metallicMap.Sample(samp0, texCoords).r;
  const float rough = metallicMap.Sample(samp0, texCoords).g;

  float3 tangent_normal;
  tangent_normal.xy = normalMap
                          .Sample(samp0, texCoords)
                          .xy;  // UNORM; decoded below
  tangent_normal = tangent_normal * 2.0f - 1.00392f;
  tangent_normal.z = sqrt(clamp(1.0f - tangent_normal.x * tangent_normal.x -
                                    tangent_normal.y * tangent_normal.y,
                                0.0f, 1.0f));
  const float3 N = normalize(mul(tangent_normal, _entryPointOutput.TBN));

  GBufferOutput gbuffer;
  gbuffer.albedoAlpha = float4(albedo, alpha);
  gbuffer.normalRoughMetal = float4(PackOctahedral(N), rough, meta);
  return gbuffer;
}
