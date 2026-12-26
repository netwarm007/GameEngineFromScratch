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

  // reflectance equation
  float3 Lo = 0.0f.xxx;
  for (int i = 0; i < numLights; i++) {
    Light light = lights[i];
    // Cascaded sun shadows (K-41 round 5): caster entries only render depth
    // into their global shadow map slice and never contribute radiance.
    if (light.lightShadowOnly != 0) continue;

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
    // Cascaded shadow maps (GPU Gems 3, section 4.3.2): a sun configured
    // with cascades delegates depth to its caster entries; select the
    // cascade covering this fragment's camera view depth. With
    // csmCascadeCount = 0 the original single global shadow map is used.
    // Near a split plane blend toward the next cascade so the texel-density
    // change does not read as a hard seam.
    float visibility = 1.0f;
    if (light.csmCascadeCount > 0) {
        const float viewDepth =
            -mul(float4(_entryPointOutput.v_world.xyz, 1.0f), viewMatrix).z;
        int cascade = light.csmCascadeCount - 1;
        for (int c = 0; c < light.csmCascadeCount; c++) {
            if (viewDepth <=
                lights[light.csmFirstCasterEntry + c].csmParams.x) {
                cascade = c;
                break;
            }
        }
        Light shadowCaster = lights[light.csmFirstCasterEntry + cascade];
        visibility =
            shadow_test(shadowLookup, shadowCaster, NdotL, clip_space_type);
        const float split = shadowCaster.csmParams.x;
        const float fade = split * 0.15f;
        if (cascade + 1 < light.csmCascadeCount && viewDepth > split - fade) {
            Light nextCaster =
                lights[light.csmFirstCasterEntry + cascade + 1];
            const float t =
                saturate((viewDepth - (split - fade)) / max(fade, 1e-3f)) *
                0.5f;
            visibility = lerp(
                visibility,
                shadow_test(shadowLookup, nextCaster, NdotL, clip_space_type),
                t);
        }
    } else {
        visibility = shadow_test(shadowLookup, light, NdotL, clip_space_type);
    }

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

  float3 linearColor = ambient + Lo;

  // tone mapping
  linearColor = reinhard_tone_mapping(linearColor);

  // gamma correction
  linearColor = gamma_correction(linearColor);

  return float4(linearColor, alpha);
}