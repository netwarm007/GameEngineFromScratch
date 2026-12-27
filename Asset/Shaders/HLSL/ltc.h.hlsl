// Heitz et al., Real-Time Polygonal-Light Shading with Linearly Transformed
// Cosines (SIGGRAPH 2016). See Textures/LTC/LICENSE for the GGX fit tables.
#include "ltc_integrate.h.hlsl"

float AreaShadowVisibility(Light light, float3 position) {
    float4 projected = mul(mul(float4(position, 1.0f), light.lightViewMatrix),
                           light.lightProjectionMatrix);
    if (projected.w <= 0.0f) return 1.0f;
    float3 uvz = shadow_map_coordinates(projected / projected.w, clip_space_type).xyz;
    if (any(uvz < 0.0f) || any(uvz >= 1.0f)) return 1.0f;
    return shadowMap.SampleCmpLevelZero(areaShadowSampler,
        float3(uvz.xy, float(light.lightShadowMapIndex)), uvz.z - 0.00015f);
}

float3 EvaluateRectangleLtc(Light light, float3 position, float3 N, float3 V,
                            float roughness, float3 F0, float3 diffuseColor) {
    float3 toLight = light.lightPosition.xyz - position;
    float3 direction = light.lightDirection.xyz;
    if (!(dot(toLight, direction) < -1e-5f) || !all(light.lightSize > 0.0f))
        return 0.0f;

    // The projected solid angle already supplies geometric distance falloff.
    float fade = 1.0f;
    if (light.lightDistAttenCurveType == 1 || light.lightDistAttenCurveType == 2) {
        fade = apply_atten_curve(length(toLight), light.lightDistAttenCurveType,
                                 light.lightDistAttenCurveParams);
        if (fade <= 0.0f) return 0.0f;
    }
    if (light.lightCastShadow) {
        fade *= AreaShadowVisibility(light, position);
        if (fade <= 0.0f) return 0.0f;
    }

    float3 right = light.lightAreaRight.xyz;
    float3 x = right * (0.5f * light.lightSize.x);
    float3 y = cross(right, direction) * (0.5f * light.lightSize.y);
    float3 corners[4] = {toLight - x - y, toLight + x - y,
                         toLight + x + y, toLight - x + y};

    float ndv = dot(N, V);
    float3 tangent = V - N * ndv;
    if (dot(tangent, tangent) < 1e-8f)
        tangent = cross(abs(N.z) < 0.99f ? float3(0, 0, 1) : float3(0, 1, 0), N);
    tangent = normalize(tangent);
    float3 bitangent = cross(N, tangent);

    float2 uv = float2(saturate(roughness), sqrt(1.0f - saturate(ndv)));
    uv = (uv * 63.0f + 0.5f) / 64.0f;
    float4 coeff = ltcMatrix.SampleLevel(lightmapSampler, uv, 0);
    float2 energy = ltcMagnitude.SampleLevel(lightmapSampler, uv, 0).rg;
    float3 local[4], warped[4];
    [unroll]
    for (int i = 0; i < 4; ++i) {
        float3 p = float3(dot(corners[i], tangent), dot(corners[i], bitangent),
                          dot(corners[i], N));
        local[i] = p;
        warped[i] = float3(coeff.x * p.x + coeff.z * p.z, p.y,
                           coeff.y * p.x + coeff.w * p.z);
    }
    float3 diffuse = diffuseColor * IntegrateClippedCosine(local);
    float3 specular = (F0 * energy.x + (1.0f - F0) * energy.y)
                    * IntegrateClippedCosine(warped);
    float radiance = light.lightIntensity * light.lightAreaRight.w * fade;
    return (diffuse + specular) * light.lightColor.rgb * radiance;
}

float3 EvaluateBezierAreaLtc(Light light, float3 position, float3 N, float3 V,
                             float roughness, float3 F0,
                             float3 diffuseColor) {
    float3 toLight = light.lightPosition.xyz - position;
    float3 direction = light.lightDirection.xyz;
    if (!(dot(toLight, direction) < -1e-5f) ||
        light.lightAreaBezierStart < 0 ||
        light.lightAreaBezierCount <= 0 ||
        light.lightAreaBezierStart + light.lightAreaBezierCount >
            MAX_AREA_LIGHT_BEZIER_SEGMENTS) {
        return 0.0f;
    }

    float fade = 1.0f;
    if (light.lightDistAttenCurveType == 1 ||
        light.lightDistAttenCurveType == 2) {
        fade = apply_atten_curve(length(toLight),
                                 light.lightDistAttenCurveType,
                                 light.lightDistAttenCurveParams);
        if (fade <= 0.0f) return 0.0f;
    }
    if (light.lightCastShadow) {
        fade *= AreaShadowVisibility(light, position);
        if (fade <= 0.0f) return 0.0f;
    }

    float ndv = dot(N, V);
    float3 tangent = V - N * ndv;
    if (dot(tangent, tangent) < 1e-8f) {
        tangent = cross(
            abs(N.z) < 0.99f ? float3(0, 0, 1) : float3(0, 1, 0), N);
    }
    tangent = normalize(tangent);
    float3 bitangent = cross(N, tangent);

    float2 uv = float2(saturate(roughness), sqrt(1.0f - saturate(ndv)));
    uv = (uv * 63.0f + 0.5f) / 64.0f;
    float4 coeff = ltcMatrix.SampleLevel(lightmapSampler, uv, 0);
    float2 energy = ltcMagnitude.SampleLevel(lightmapSampler, uv, 0).rg;

    float diffuseIntegral = IntegrateAreaBezierLtc(
        light, position, tangent, bitangent, N, float4(1, 0, 0, 1),
        1000.0f);
    float specularIntegral = IntegrateAreaBezierLtc(
        light, position, tangent, bitangent, N, coeff,
        max(1e-5f, 0.1f * roughness * roughness));
    float3 diffuse = diffuseColor * diffuseIntegral;
    float3 specular =
        (F0 * energy.x + (1.0f - F0) * energy.y) * specularIntegral;
    float radiance =
        light.lightIntensity * light.lightAreaRight.w * fade;
    return (diffuse + specular) * light.lightColor.rgb * radiance;
}
