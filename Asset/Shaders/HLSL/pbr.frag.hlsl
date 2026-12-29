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
  // Window/glass materials keep their authored alpha (thin-pane blend) and
  // must not be discarded by the foliage alpha-cutout rule.
  const uint interiorMode = interiorCubemapMode;
  const bool windowInterior =
      (interiorMode & INTERIOR_CUBEMAP_MODE_WINDOW) != 0;
#if defined(OS_WEBASSEMBLY)
  const bool useInteriorCubemap = false;
#else
  const bool useInteriorCubemap =
      (interiorMode &
       (INTERIOR_CUBEMAP_MODE_IBL | INTERIOR_CUBEMAP_MODE_WINDOW)) != 0 &&
      interiorCubemapSlice >= 0;
#endif
  // Alpha cutout: leaf-card atlases encode their silhouette in alpha while
  // colour-only materials stay fully opaque (solid fallback alpha = 1).
  if (alpha < 0.5f && !windowInterior) discard;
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

  // reflectance equation
  float3 Lo = 0.0f.xxx;
  for (int i = 0; i < numLights; i++) {
    Light light = lights[i];

    // calculate per-light radiance
    float3 L =
        normalize(light.lightPosition.xyz - _entryPointOutput.v_world.xyz);
    float3 H = normalize(V + L);

    float NdotL = max(dot(N, L), 0.0f);

    // shadow test; Leaf self-shadow streak reduction (GPU Gems 3,
    // section 4.3.1): shift the lookup along the view vector so planar
    // leaf cards do not correlate with their own caster depth. A per-leaf
    // coefficient texture is a follow-up; a small shared shift is used.
    const float4 shadowLookup =
        float4(_entryPointOutput.v_world.xyz +
                   normalize(camPos.xyz - _entryPointOutput.v_world.xyz) *
                       0.02f,
               1.0f);
    float visibility = shadow_test(shadowLookup, light, NdotL, clip_space_type);

    float lightToSurfDist = length(L);
    float lightToSurfAngle = acos(dot(-L, light.lightDirection.xyz));

    // angle attenuation
    float atten =
        apply_atten_curve(lightToSurfAngle, light.lightAngleAttenCurveType,
                          light.lightAngleAttenCurveParams);

    // distance attenuation
    atten *= apply_atten_curve(lightToSurfDist, light.lightDistAttenCurveType,
                               light.lightDistAttenCurveParams);

    float3 radiance = light.lightIntensity * atten * light.lightColor.rgb;

    // cook-torrance brdf
    float NDF = DistributionGGX(N, H, rough);
    float G = GeometrySmithDirect(N, V, L, rough);
    float3 F = fresnelSchlick(max(dot(H, V), 0.0f), F0);

    float3 kS = F;
    float3 kD = 1.0f.xxx - kS;
    kD *= (1.0f - meta).xxx;

    float3 numerator = NDF * G * F;
    float denominator = 4.0f * max(dot(N, V), 0.0f) * NdotL;
    float3 specular = numerator / max(denominator, 0.001f);
    if (backFace) specular = 0.0f.xxx;
    // Specular stability (GPU Gems 3, section 4.4.2): fade direct
    // specular with distance so distant highlights stop shimmering.
    specular *= 1.0f - saturate((camDistance - 25.0f) / 75.0f);

    // add to outgoing radiance Lo
    Lo += (kD * albedo + kS * specular) / PI * radiance * NdotL * visibility;

    // Transmission (GPU Gems 3, section 4.4.1): light entering from behind
    // glows through the leaf toward the viewer on whichever side is visible,
    // so it is not gated on the back-face test.
    const float transmittance = pow(saturate(dot(V, -L)), 3.0f);
    Lo += radiance * albedo * float3(1.0f, 1.0f, 0.55f) * 0.35f *
          transmittance * visibility;
  }

  float3 ambient;
  {
    // ambient diffuse
    float ambientOcc = metallicMap.Sample(samp0, texCoords).b;

    float3 F = fresnelSchlickRoughness(max(dot(N, V), 0.0f), F0, rough);
    float3 kS = F;
    float3 kD = 1.0f - kS;
    kD *= 1.0f - meta;

    float3 irradiance;
#if defined(OS_WEBASSEMBLY)
    {
      float3 uvw = convert_xyz_to_cube_uv(N);
      irradiance = skybox.SampleLevel(samp0, uvw, 1.0f).rgb;
    }
#else
    irradiance = skybox.SampleLevel(samp0, float4(N, 0.0f), 1.0f).rgb;
#endif
    float3 diffuse = irradiance * albedo;

    // ambient reflect
    const float MAX_REFLECTION_LOD = 9.0f;
    float3 prefilteredColor;
#if defined(OS_WEBASSEMBLY)
    {
      float3 uvw = convert_xyz_to_cube_uv(R);
      prefilteredColor =
          skybox.SampleLevel(samp0, uvw, rough * MAX_REFLECTION_LOD).rgb;
    }
#else
    prefilteredColor =
        skybox.SampleLevel(samp0, float4(R, 1.0f), rough * MAX_REFLECTION_LOD)
            .rgb;
#endif
    float2 envBRDF =
        brdfLUT.Sample(samp0, float2(max(dot(N, V), 0.0f), rough)).rg;
    float3 specular = prefilteredColor * (F * envBRDF.x + envBRDF.y);

    ambient = (kD * diffuse + kS * specular) * ambientOcc;
  }

  float3 interiorViewContribution = 0.0f.xxx;
#if !defined(OS_WEBASSEMBLY)
  if (useInteriorCubemap) {
    const float slice = (float)interiorCubemapSlice;
    const float interiorLod = 6.0f;
    // Interior PBR/IBL: diffuse irradiance and rough specular from the
    // room cubemap instead of the outdoor environment.
    float3 interiorIrradiance =
        interiorCubemaps
            .SampleLevel(samp0, float4(N, slice), min(1.0f, interiorLod))
            .rgb;
    float3 interiorSpecular =
        interiorCubemaps
            .SampleLevel(samp0, float4(R, slice),
                         clamp(rough * interiorLod, 0.0f, interiorLod))
            .rgb;
    float3 F = fresnelSchlickRoughness(max(dot(N, V), 0.0f), F0, rough);
    float3 kS = F;
    float3 kD = 1.0f - kS;
    kD *= 1.0f - meta;
    float ambientOcc = metallicMap.Sample(samp0, texCoords).b;
    float3 diffuse = interiorIrradiance * albedo;
    float2 envBRDF =
        brdfLUT.Sample(samp0, float2(max(dot(N, V), 0.0f), rough)).rg;
    float3 specular = interiorSpecular * (F * envBRDF.x + envBRDF.y);
    ambient = (kD * diffuse + kS * specular) * ambientOcc *
              interiorCubemapIntensity;

    if (windowInterior) {
      // Exterior window: look through the glazed pane into the room cubemap,
      // preserving glass roughness and alpha/transmittance.
      float3 through = normalize(-V);
      float3 interiorView =
          interiorCubemaps
              .SampleLevel(samp0, float4(through, slice),
                           clamp(rough * interiorLod, 0.0f, interiorLod))
              .rgb;
      float3 glassF = fresnelSchlickRoughness(max(dot(N, V), 0.0f), F0,
                                              rough);
      float transmittance = 1.0f - saturate(dot(glassF, 1.0f.xxx) / 3.0f);
      interiorViewContribution =
          interiorView * albedo * interiorCubemapIntensity *
          transmittance * (0.35f + 0.65f * (1.0f - rough));
    }
  }
#endif

  float3 linearColor = ambient + Lo + interiorViewContribution;

  // tone mapping
  linearColor = reinhard_tone_mapping(linearColor);

  // gamma correction
  linearColor = gamma_correction(linearColor);

  return float4(linearColor, alpha);
}