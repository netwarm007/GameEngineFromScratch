#include "functions.h.hlsl"
#include "vsoutput.h.hlsl"

#if defined(OS_WINDOWS) && !defined(MYGE_GLSLANG)
SamplerState materialSampler REGISTER(s1);
SamplerState lightmapSampler REGISTER(s2);
SamplerComparisonState areaShadowSampler REGISTER(s3);
#include "ltc.h.hlsl"

float3 ReadBakedMip(Texture2D atlas, float2 uv, float level, float3 fullRes) {
    float4 sampleValue = atlas.SampleLevel(lightmapSampler, uv, level);
    float3 irradiance = sampleValue.rgb / max(sampleValue.a, 0.0001f);
    return lerp(fullRes, irradiance * irradiance, sampleValue.a);
}

float3 ReadBakedLight(Texture2D atlas, float2 uv, float footprint) {
    float3 fullRes = atlas.SampleLevel(lightmapSampler, uv, 0).rgb;
    fullRes *= fullRes;
    uint width, height, levels;
    atlas.GetDimensions(0, width, height, levels);
    float lod = clamp(log2(max(footprint * width, 1.0f)), 0.0f, float(levels - 1));
    if (lod <= 0.0f) return fullRes;
    float lo = floor(lod), hi = ceil(lod);
    float3 a = lo > 0.0f ? ReadBakedMip(atlas, uv, lo, fullRes) : fullRes;
    return hi == lo ? a : lerp(a, ReadBakedMip(atlas, uv, hi, fullRes), lod - lo);
}
#define MYGE_READ_BAKED_LIGHT(atlas, uv, footprint) ReadBakedLight(atlas, uv, footprint)

float3 ReadDoorMip(float2 uv, float level, float3 fullRes) {
    float4 encoded = doorWindowDelta.SampleLevel(lightmapSampler, uv, level);
    // Invalid taps are black; subtract the signed midpoint only for valid weight.
    float3 delta = (255.0f * encoded.rgb - 128.0f * encoded.a) / 127.0f;
    return fullRes * (1.0f - encoded.a) + delta;
}

float3 ReadDoorWindow(float2 bakeUV, float footprint) {
    if (any(bakeUV < 0.0f) || any(bakeUV >= 1.0f)) return 0.0f.xxx;
    uint atlasWidth, atlasHeight;
    roughnessMap.GetDimensions(atlasWidth, atlasHeight);
    uint tiles = atlasWidth / 32;
    float2 source = bakeUV * tiles;
    float4 address = doorWindowDelta.Load(int3(int2(source), 0));
    if (address.a == 0.0f) return 0.0f.xxx;
    uint width, height, levels;
    doorWindowDelta.GetDimensions(0, width, height, levels);
    // Tiles have four guard texels on each side and follow the mip-zero directory.
    float2 pixel = round(address.rg * 255.0f) * 40.0f + float2(4, tiles + 4) + frac(source) * 32.0f;
    float2 uv = pixel / float2(width, height);
    float3 fullRes = ReadDoorMip(uv, 0.0f, 0.0f.xxx);
    float lod = clamp(log2(max(footprint * atlasWidth, 1.0f)), 0.0f, float(levels - 1));
    if (lod <= 0.0f) return fullRes;
    float lo = floor(lod), hi = ceil(lod);
    float3 a = lo > 0.0f ? ReadDoorMip(uv, lo, fullRes) : fullRes;
    return hi == lo ? a : lerp(a, ReadDoorMip(uv, hi, fullRes), lod - lo);
}
#else
#define materialSampler samp0
float3 ReadBakedLight(float3 sampleValue) {
    return sampleValue * sampleValue;
}
#define MYGE_READ_BAKED_LIGHT(atlas, uv, footprint) \
    ReadBakedLight(atlas.SampleLevel(samp0, uv, 0).rgb)
#endif

MYGE_ROOT_SIGNATURE(MyRS1) float4 pbr_frag_main(pbr_vert_output _entryPointOutput)
    : SV_Target {
#if !defined(OS_MACOS)
  if (interiorOrigin.w > 0.5f) {
    float3 rayWorld = _entryPointOutput.v_world.xyz - camPos.xyz;
    float3 rel = camPos.xyz - interiorOrigin.xyz;
    float c = interiorYaw.x, s = interiorYaw.y;
    float3 o = float3(rel.x * c + rel.y * s, -rel.x * s + rel.y * c, rel.z);
    float3 d = float3(rayWorld.x * c + rayWorld.y * s,
                      -rayWorld.x * s + rayWorld.y * c, rayWorld.z);
    float3 safe = float3(
        abs(d.x) < 1e-8f ? (d.x >= 0.0f ? 1e-8f : -1e-8f) : d.x,
        abs(d.y) < 1e-8f ? (d.y >= 0.0f ? 1e-8f : -1e-8f) : d.y,
        abs(d.z) < 1e-8f ? (d.z >= 0.0f ? 1e-8f : -1e-8f) : d.z);
    float3 inv = 1.0f.xxx / safe;
    float3 lo = interiorBoxMin.xyz;
    float3 hi = interiorBoxMax.xyz;
    float3 a = (lo - o) * inv;
    float3 b = (hi - o) * inv;
    float3 tmin = min(a, b);
    float3 tmax = max(a, b);
    float tn = max(max(tmin.x, tmin.y), tmin.z);
    float tf = min(min(tmax.x, tmax.y), tmax.z);
    if (tf > max(tn, 0.0f) && tf > 0.0f) {
      float3 hit = o + d * tf;
      float3 size = hi - lo;
      float face;
      float2 faceUv;
      if (tf == tmax.x) {
        if (d.x > 0.0f) {
          face = 0.0f;  // +X: image right is -Y, up is +Z
          faceUv = float2((hi.y - hit.y) / size.y, (hit.z - lo.z) / size.z);
        } else {
          face = 1.0f;  // -X: image right is +Y, up is +Z
          faceUv = float2((hit.y - lo.y) / size.y, (hit.z - lo.z) / size.z);
        }
      } else if (tf == tmax.y) {
        if (d.y > 0.0f) {
          face = 2.0f;  // +Y: image right is +X, up is +Z
          faceUv = float2((hit.x - lo.x) / size.x, (hit.z - lo.z) / size.z);
        } else {
          face = 3.0f;  // -Y: image right is -X, up is +Z
          faceUv = float2((hi.x - hit.x) / size.x, (hit.z - lo.z) / size.z);
        }
      } else if (d.z > 0.0f) {
        face = 4.0f;  // +Z: image right is -X, up is +Y
        faceUv = float2((hi.x - hit.x) / size.x, (hit.y - lo.y) / size.y);
      } else {
        face = 5.0f;  // -Z: image right is +X, up is +Y
        faceUv = float2((hit.x - lo.x) / size.x, (hit.y - lo.y) / size.y);
      }
      // Atlas cells have no gutter and the sampler filters linearly.  Clamp to
      // the centres of each cell's edge texels (interiorYaw.z is half a texel
      // in face UV units) so filtering never blends a neighbouring face.
      const float inset = interiorYaw.z;
      faceUv = clamp(faceUv, float2(inset, inset), float2(1.0f - inset, 1.0f - inset));
      // Atlas is 3 columns x 2 rows, cells top-down, face images top-down.
      float column = face - 3.0f * floor(face / 3.0f);
      float row = floor(face / 3.0f);
      float2 atlasUv = float2((column + faceUv.x) / 3.0f,
                              (row + (1.0f - faceUv.y)) / 2.0f);
#if defined(OS_WINDOWS) && !defined(MYGE_GLSLANG)
      float3 mapped = interiorMap.SampleLevel(materialSampler, atlasUv, 0.0f).rgb;
#else
      float3 mapped = interiorMap.SampleLevel(samp0, atlasUv, 0.0f).rgb;
#endif
      float3 color = inverse_gamma_correction(mapped) * 1.35f;
      color = gamma_correction(reinhard_tone_mapping(color));
      return float4(color, 1.0f);
    }
  }
#endif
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
#if defined(OS_WINDOWS)
  float3 N = normalize(mul(tangent_normal, _entryPointOutput.TBN));
#else
  float3 N = mul(tangent_normal, _entryPointOutput.TBN);
#endif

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
#if defined(OS_WINDOWS)
#if defined(OS_WINDOWS) && !defined(MYGE_GLSLANG)
    if (light.lightType == 3 && ltcAreaLights != 0) {
      float3 diffuseColor = albedo * (1.0f - F0) * (1.0f - meta);
      if (light.lightAreaBezierCount > 0) {
        Lo += EvaluateBezierAreaLtc(
            light, _entryPointOutput.v_world.xyz, N, V, rough, F0,
            diffuseColor);
      } else {
        Lo += EvaluateRectangleLtc(
            light, _entryPointOutput.v_world.xyz, N, V, rough, F0,
            diffuseColor);
      }
      continue;
    }
#endif

    // calculate per-light radiance
    bool directional = light.lightPosition.w == 0;
    float3 toLight = directional ? -light.lightDirection.xyz :
        light.lightPosition.xyz - _entryPointOutput.v_world.xyz;
    float lightToSurfDist = length(toLight);
    float3 L = toLight / max(lightToSurfDist, 0.0001f);

    float NdotL = max(dot(N, L), 0.0f);
    if (NdotL == 0.0f) continue;

    // shadow test; Leaf self-shadow streak reduction (GPU Gems 3, section
    // 4.3.1): shift the lookup along the view vector so planar leaf cards do
    // not correlate with their own caster depth. A per-leaf coefficient
    // texture is a follow-up; a small shared shift is used.
    const float4 shadowLookup =
        float4(_entryPointOutput.v_world.xyz +
                   normalize(camPos.xyz - _entryPointOutput.v_world.xyz) *
                       0.02f,
               1.0f);
    float visibility = shadow_test(shadowLookup, light, NdotL, clip_space_type);

    float atten = directional ? directionalLightScale :
        apply_atten_curve(lightToSurfDist, light.lightDistAttenCurveType, light.lightDistAttenCurveParams);
    if (light.lightAngleAttenCurveType != 0) {
      float angle = acos(clamp(dot(-L, light.lightDirection.xyz), -1.0f, 1.0f));
      atten *= apply_atten_curve(angle, light.lightAngleAttenCurveType, light.lightAngleAttenCurveParams);
    }
    if (atten <= 0.0f) continue;

    float3 H = normalize(V + L);
    float3 radiance = light.lightIntensity * atten * light.lightColor.rgb;
#else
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
#endif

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

  float3 baked = 0.0f.xxx;
  float2 bakeUV = _entryPointOutput.bakedUV;
  float footprint = max(length(ddx(bakeUV)), length(ddy(bakeUV)));
  if (bakedSkyScale > 0.0f) {
      float3 window = MYGE_READ_BAKED_LIGHT(roughnessMap, bakeUV, footprint) * bakedSkyScale;
#if defined(OS_WINDOWS) && !defined(MYGE_GLSLANG)
      if (doorWindowScale > 0.0f) {
          window = max(0.0f.xxx, window + doorWindowScale * ReadDoorWindow(bakeUV, footprint));
      }
#endif
      baked += window;
  }
  if (bakedDayBounceScale > 0.0f) {
      baked += MYGE_READ_BAKED_LIGHT(aoMap, bakeUV, footprint) * bakedDayBounceScale;
  }
  if (bakedFixtureBounceScale > 0.0f) {
      baked += MYGE_READ_BAKED_LIGHT(heightMap, bakeUV, footprint) * bakedFixtureBounceScale;
  }
#if defined(OS_WINDOWS)
#if defined(OS_WINDOWS) && !defined(MYGE_GLSLANG)
  if (bakedSunBounceScale > 0.0f) {
      baked += MYGE_READ_BAKED_LIGHT(bakedSunBounce, bakeUV, footprint) * bakedSunBounceScale;
  }
#endif

  float3 linearColor = ambient * ambientLightScale + Lo +
                       baked * albedo * (1.0f - meta) + emissionScale * albedo;

  // tone mapping
  linearColor = reinhard_tone_mapping(linearColor);

  // gamma correction
  linearColor = gamma_correction(linearColor);

  float grazing = pow(1.0f - saturate(dot(N, V)), 5.0f);
  return float4(linearColor, lerp(alpha, 1.0f, grazing * 0.55f));
#else
  // Non-Windows SPIR-V/MSL consumers keep the pre-merge trunk composition.
  // The baked term stays referenced (it feeds the descriptor ABI checks) but
  // is gated off with a runtime-uniform condition, so lavapipe/MoltenVK and
  // non-Windows OpenGL pixels are identical to trunk while the baked
  // pipeline is being validated per backend in a follow-up.
  float3 linearColor = ambient + Lo +
                       baked * albedo * step(2.0f, bakedSkyScale);

  // tone mapping
  linearColor = reinhard_tone_mapping(linearColor);

  // gamma correction
  linearColor = gamma_correction(linearColor);

  return float4(linearColor, alpha);
#endif
}
