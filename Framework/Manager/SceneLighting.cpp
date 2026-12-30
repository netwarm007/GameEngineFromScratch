#include "SceneLighting.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>

#include "GfxConfiguration.hpp"
#include "Scene.hpp"

using namespace My;

namespace {
void BuildLightPerspective(Matrix4X4f& projection, float fieldOfView,
                           bool openGLProjection) {
    if (openGLProjection) {
        BuildOpenglPerspectiveFovRHMatrix(projection, fieldOfView, 1.0f, 1.0f,
                                          POINT_SHADOW_FAR_PLANE);
    } else {
        BuildPerspectiveFovRHMatrix(projection, fieldOfView, 1.0f, 1.0f,
                                    POINT_SHADOW_FAR_PLANE);
    }
}

void AllocateShadowMap(Light& light, uint32_t& count, uint32_t capacity) {
    if (count < capacity) {
        light.lightShadowMapIndex = static_cast<int32_t>(count++);
    } else {
        light.lightCastShadow = false;
        std::cerr << "[SceneLighting] Shadow map capacity exceeded for light "
                  << light.lightGuid << "; rendering without shadows\n";
    }
}

bool IsValidBezierContour(
    const std::vector<AreaLightBezierSegment2D>& contour) {
    if (contour.empty() || contour.size() > 256) return false;
    float coordinateScale = 1.0f;
    for (const auto& curve : contour) {
        for (const auto& point : curve.controlPoints) {
            if (!std::isfinite(point[0]) || !std::isfinite(point[1])) {
                return false;
            }
            coordinateScale =
                (std::max)(coordinateScale,
                           (std::max)(std::abs(point[0]), std::abs(point[1])));
        }
    }
    const float tolerance = coordinateScale * 1.0e-4f;
    auto matches = [tolerance](const Vector2f& a, const Vector2f& b) {
        return std::hypot(a[0] - b[0], a[1] - b[1]) <= tolerance;
    };
    for (size_t i = 1; i < contour.size(); ++i) {
        if (!matches(contour[i - 1].controlPoints[3],
                     contour[i].controlPoints[0])) {
            return false;
        }
    }
    return matches(contour.back().controlPoints[3],
                   contour.front().controlPoints[0]);
}
}  // namespace

bool My::PrepareSceneLights(const Scene& scene, bool openGLProjection,
                            LightingFrame& lighting) {
    // Value-initialize: trailing Light fields (directionalGlazing for
    // regionless suns, area-LTC data for non-area lights, shadow indices
    // when a light casts no shadow) are only assigned for the light types
    // that own them; stack residue there feeds the all-platform glazing
    // branch of shadow_test and produced driver/run-dependent darkened
    // captures in the Viewer matrix comparisons.
    LightingFrame result{};
    result.clipSpaceType = openGLProjection ? 0 : 1;
    uint32_t shadowmapCount = 0;
    uint32_t globalShadowmapCount = 0;
    uint32_t cubeShadowmapCount = 0;
    for (const auto& entry : scene.LightNodes) {
        const auto node = entry.second.lock();
        if (!node || !node->Enabled()) continue;
        if (result.numLights == MAX_LIGHTS) {
            std::cerr
                << "[SceneLighting] Scene exceeds light buffer capacity\n";
            return false;
        }
        const auto source = scene.GetLight(node->GetSceneObjectRef());
        if (!source) {
            std::cerr << "[SceneLighting] Unresolved light reference: "
                      << node->GetSceneObjectRef() << '\n';
            return false;
        }

        Light& light = result.lightInfo.lights[result.numLights];
        const auto transform = *node->GetCalculatedTransform();
        light.lightPosition = {0.0f, 0.0f, 0.0f, 1.0f};
        light.lightDirection = {0.0f, 0.0f, -1.0f, 0.0f};
        Transform(light.lightPosition, transform);
        Transform(light.lightDirection, transform);
        Normalize(light.lightDirection);

        light.lightGuid = source->GetGuid();
        light.lightColor = source->GetColor().Value;
        light.lightIntensity = source->GetIntensity();
        light.lightCastShadow = node->CastShadowWithDefault(source->GetIfCastShadow());
        const auto& distance = source->GetDistanceAttenuation();
        light.lightDistAttenCurveType = distance.type;
        if (distance.type != AttenCurveType::kNone) {
            std::memcpy(light.lightDistAttenCurveParams, &distance.u,
                        sizeof(distance.u));
        }
        light.lightAngleAttenCurveType = AttenCurveType::kNone;
        BuildIdentityMatrix(light.lightProjectionMatrix);

        float nearClip = 1.0f;
        float farClip = POINT_SHADOW_FAR_PLANE;
        Vector4f target = light.lightPosition + light.lightDirection;
        Vector3f up = {0.0f, 0.0f, 1.0f};

        if (source->GetType() == SceneObjectType::kSceneObjectTypeLightInfi) {
            light.lightType = LightType::Infinity;
            target = {0.0f, 0.0f, 0.0f, 1.0f};
            const auto& region = node->GetDirectionalShadowRegion();
            if (region) {
                target = {region->center[0], region->center[1], region->center[2], 1.f};
                nearClip = .5f;
                farClip = region->halfExtent * 4.f;
                light.directionalGlazing = {1.f, std::clamp(region->glazingTransmission, 0.f, 1.f),
                                            float(GfxConfiguration::kMaxGlobalShadowMapCount), 0.f};
            } else if (const auto cameraNode = scene.GetFirstCameraNode()) {
                const auto camera =
                    scene.GetCamera(cameraNode->GetSceneObjectRef());
                if (!camera) {
                    std::cerr << "[SceneLighting] Unresolved shadow camera\n";
                    return false;
                }
                nearClip = camera->GetNearClipDistance();
                farClip = camera->GetFarClipDistance();
                if (!std::isfinite(nearClip) || !std::isfinite(farClip) ||
                    nearClip <= 0.0f || farClip <= nearClip) {
                    std::cerr
                        << "[SceneLighting] Invalid shadow camera clips\n";
                    return false;
                }
                target[2] = -(0.75f * nearClip + 0.25f * farClip);
                Transform(target, *cameraNode->GetCalculatedTransform());
            }
            light.lightPosition = target - light.lightDirection * (region ? farClip * .5f : farClip);
            if (std::abs(light.lightDirection[0]) <= 0.2f &&
                std::abs(light.lightDirection[1]) <= 0.2f) {
                up = {0.1f, 0.1f, 1.0f};
            }
            const float halfDistance = region ? region->halfExtent : (std::min)(farClip * 0.25f, 800.0f);
            const float shadowFarClip = region ? farClip : farClip + halfDistance;
            if (openGLProjection) {
                BuildOpenglOrthographicRHMatrix(
                    light.lightProjectionMatrix, -halfDistance, halfDistance,
                    halfDistance, -halfDistance, nearClip,
                    shadowFarClip);
            } else {
                BuildOrthographicRHMatrix(light.lightProjectionMatrix,
                                          -halfDistance, halfDistance,
                                          halfDistance, -halfDistance, nearClip,
                                          shadowFarClip);
            }
        } else {
            if (std::abs(light.lightDirection[0]) <= 0.1f &&
                std::abs(light.lightDirection[1]) <= 0.1f) {
                up = {0.0f, 0.707f, 0.707f};
            }
            if (source->GetType() ==
                SceneObjectType::kSceneObjectTypeLightSpot) {
                const auto spot =
                    std::dynamic_pointer_cast<SceneObjectSpotLight>(source);
                if (!spot) {
                    std::cerr << "[SceneLighting] Invalid spot light object\n";
                    return false;
                }
                const auto& angle = spot->GetAngleAttenuation();
                if (angle.type != AttenCurveType::kNone) {
                    std::memcpy(light.lightAngleAttenCurveParams, &angle.u,
                                sizeof(angle.u));
                }
                light.lightAngleAttenCurveType = angle.type;
                const float fov = light.lightAngleAttenCurveParams[0][1] * 2.0f;
                if (!std::isfinite(fov) || fov <= 0.0f || fov >= PI) {
                    std::cerr << "[SceneLighting] Invalid spot light cone\n";
                    return false;
                }
                light.lightType = LightType::Spot;
                BuildLightPerspective(light.lightProjectionMatrix, fov,
                                      openGLProjection);
            } else if (source->GetType() ==
                       SceneObjectType::kSceneObjectTypeLightArea) {
                const auto area =
                    std::dynamic_pointer_cast<SceneObjectAreaLight>(source);
                if (!area) {
                    std::cerr << "[SceneLighting] Invalid area light object\n";
                    return false;
                }
                light.lightType = LightType::Area;
                light.lightSize = area->GetDimension();
                Vector4f right{1.f, 0.f, 0.f, 0.f};
                Vector4f upAxis{0.f, 1.f, 0.f, 0.f};
                Transform(right, transform);
                Transform(upAxis, transform);
                right -= light.lightDirection * DotProduct(right, light.lightDirection);
                const float widthScale = Length(right);
                if (widthScale > 0.f) light.lightAreaRight = right / widthScale;
                light.lightAreaRight[3] = area->GetRadianceScale();
                light.lightSize[0] *= widthScale;
                light.lightSize[1] *= Length(upAxis);
                const auto& contours = area->GetBezierContours();
                if (!contours.empty()) {
                    light.lightAreaBezierStart = static_cast<int32_t>(
                        result.areaLightBezierSegments.size());
                    for (const auto& contour : contours) {
                        if (!IsValidBezierContour(contour)) {
                            std::cerr << "[SceneLighting] Invalid area-light "
                                         "Bezier contour\n";
                            return false;
                        }
                        for (const auto& curve : contour) {
                            if (result.areaLightBezierSegments.size() -
                                    light.lightAreaBezierStart >= 256 ||
                                result.areaLightBezierSegments.size() >=
                                MAX_AREA_LIGHT_BEZIER_SEGMENTS) {
                                std::cerr << "[SceneLighting] Area-light "
                                             "Bezier buffer capacity exceeded\n";
                                return false;
                            }
                            AreaLightBezierSegment segment{};
                            for (size_t i = 0; i < 4; ++i) {
                                Vector4f point{curve.controlPoints[i][0],
                                               curve.controlPoints[i][1], 0.f,
                                               1.f};
                                Transform(point, transform);
                                if (!std::isfinite(point[0]) ||
                                    !std::isfinite(point[1]) ||
                                    !std::isfinite(point[2])) {
                                    std::cerr
                                        << "[SceneLighting] Non-finite area-light "
                                           "Bezier control point\n";
                                    return false;
                                }
                                segment.controlPoints[i] = {
                                    point[0], point[1], point[2], 1.f};
                            }
                            result.areaLightBezierSegments.push_back(segment);
                        }
                    }
                    light.lightAreaBezierCount = static_cast<int32_t>(
                        result.areaLightBezierSegments.size() -
                        light.lightAreaBezierStart);
                }
                if (light.lightCastShadow) {
                    constexpr float areaShadowFov = float(PI) * .91f;
                    constexpr float areaShadowNear = .15f;
                    if (openGLProjection) {
                        BuildOpenglPerspectiveFovRHMatrix(light.lightProjectionMatrix,
                            areaShadowFov, 1.f, areaShadowNear, POINT_SHADOW_FAR_PLANE);
                    } else {
                        BuildPerspectiveFovRHMatrix(light.lightProjectionMatrix,
                            areaShadowFov, 1.f, areaShadowNear, POINT_SHADOW_FAR_PLANE);
                    }
                }
            } else {
                light.lightType = LightType::Omni;
                BuildLightPerspective(light.lightProjectionMatrix, PI / 2.0f,
                                      openGLProjection);
            }
        }

        Vector3f position;
        position.Set(light.lightPosition);
        Vector3f lookAt;
        lookAt.Set(target);
        BuildViewRHMatrix(light.lightViewMatrix, position, lookAt, up);
        if (light.lightType == LightType::Infinity) {
            // The shader distinguishes a directional light using position W.
            light.lightPosition[3] = 0.0f;
        }
        if (light.lightCastShadow) {
            switch (light.lightType) {
                case LightType::Omni:
                    AllocateShadowMap(light, cubeShadowmapCount,
                                      GfxConfiguration::kMaxCubeShadowMapCount);
                    break;
                case LightType::Infinity:
                    AllocateShadowMap(light, globalShadowmapCount,
                                      GfxConfiguration::kMaxGlobalShadowMapCount);
                    break;
                case LightType::Spot:
                case LightType::Area:
                    AllocateShadowMap(light, shadowmapCount,
                                      GfxConfiguration::kMaxShadowMapCount);
                    break;
            }
        }
        ++result.numLights;
    }
    lighting = result;
    return true;
}
