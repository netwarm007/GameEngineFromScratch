#include "functions.h.hlsl"
#include "vsoutput.h.hlsl"

MYGE_ROOT_SIGNATURE(MyRS1) float4 pbr_frag_main(pbr_vert_output _entryPointOutput)
    : SV_Target {
  // offset texture coordinates with Parallax Mapping
  // float3 viewDir   = normalize(_entryPointOutput.camPos_tangent -
  // input.v_tangent); float2 texCoords = ParallaxMapping(_entryPointOutput.uv,
  // viewDir);
  float2 texCoords = _entryPointOutput.uv;
  const float camDistance =
      length(camPos.xyz - _entryPointOutput.v_world.xyz);

  float3 albedo =
      inverse_gamma_correction(diffuseMap.Sample(samp0, texCoords).rgb);
  float alpha = diffuseMap.Sample(samp0, texCoords).a;
  // Alpha cutout: leaf-card atlases encode their silhouette in alpha while
  // colour-only materials stay fully opaque (solid fallback alpha = 1).
  if (alpha < 0.5f) discard;
  float meta = metallicMap.Sample(samp0, texCoords).r;
  float rough = metallicMap.Sample(samp0, texCoords).g;
  float3 tangent_normal;
  // Specular stability (GPU Gems 3, section 4.4.2): bias the normal-map
  // mip level with distance so distant leaf detail stops shimmering.
  tangent_normal.xy = normalMap
                          .SampleBias(samp0, texCoords,
                                      saturate((camDistance - 10.0f) / 90.0f) *
                                          3.0f)
                          .rg;
  tangent_normal = tangent_normal * 2.0f - 1.00392f;
  tangent_normal.z = sqrt(clamp(1.0f - tangent_normal.x * tangent_normal.x -
    tangent_normal.y * tangent_normal.y, 0.0f, 1.0f));
  float3 N = mul(tangent_normal, _entryPointOutput.TBN);

  float3 V = normalize(camPos.xyz - _entryPointOutput.v_world.xyz);
  // Two-sided lighting for leaf cards (GPU Gems 3, section 4.4.1): flip the
  // shading normal toward the viewer on back faces, suppress their specular
  // and add the light transmitted through the leaf in the light loop.
  const bool backFace = dot(N, V) < 0.0f;
  if (backFace) N = -N;
  float3 R = reflect(-V, N);

  float3 F0 = 0.04f.xxx;
  F0 = lerp(F0, albedo, meta);

  // reflectance equation (K-33: shared with the deferred resolve through
  // functions.h.hlsl so both paths keep one lighting implementation)
  float3 Lo = DirectLighting(N, V, albedo, rough, meta, F0, backFace,
                             _entryPointOutput.v_world.xyz, camDistance);

  // ambient diffuse
  float ambientOcc = metallicMap.Sample(samp0, texCoords).b;
  float3 ambient =
      ImageBasedAmbient(N, V, R, albedo, rough, meta, F0, ambientOcc);

  float3 linearColor = ambient + Lo;

  // tone mapping
  linearColor = reinhard_tone_mapping(linearColor);

  // gamma correction
  linearColor = gamma_correction(linearColor);

  return float4(linearColor, alpha);
}