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

// GPU Gems 3 section 4.3.2 cascaded sun shadows (K-41 round 5, step 6).
// Each cascade gets one shadow-caster-only light entry carrying its own
// fitted view/projection pair and one global shadow map slice, so all back
// ends keep consuming their existing per-light shadow passes unchanged.
struct CsmCameraFrame {
    bool valid = false;
    Vector3f position{};
    Vector3f forward{};  // unit view direction
    Vector3f right{};
    Vector3f up{};
    float fovY = 0.0f;
    float aspect = 1.0f;
};

CsmCameraFrame BuildCsmCameraFrame(const Scene& scene, float canvasAspect) {
    CsmCameraFrame result;
    const auto cameraNode = scene.GetFirstCameraNode();
    if (!cameraNode) {
        return result;
    }
    const auto camera = std::dynamic_pointer_cast<SceneObjectPerspectiveCamera>(
        scene.GetCamera(cameraNode->GetSceneObjectRef()));
    if (!camera) {
        return result;
    }
    const auto transform = *cameraNode->GetCalculatedTransform();
    result.position = {transform[3][0], transform[3][1], transform[3][2]};
    const Vector3f target = cameraNode->GetTarget();
    Vector3f zAxis = {result.position[0] - target[0],
                      result.position[1] - target[1],
                      result.position[2] - target[2]};
    if (Length(zAxis) <= 0.0f) {
        return result;
    }
    Normalize(zAxis);
    const Vector3f worldUp = {0.0f, 0.0f, 1.0f};
    Vector3f xAxis;
    CrossProduct(xAxis, worldUp, zAxis);
    if (Length(xAxis) <= 0.0f) {
        xAxis = {1.0f, 0.0f, 0.0f};
    } else {
        Normalize(xAxis);
    }
    Vector3f yAxis;
    CrossProduct(yAxis, zAxis, xAxis);
    result.right = xAxis;
    result.up = yAxis;
    result.forward = {-zAxis[0], -zAxis[1], -zAxis[2]};
    result.fovY = camera->GetFov();
    result.aspect = canvasAspect > 0.0f ? canvasAspect : 1.0f;
    result.valid = std::isfinite(result.fovY) && result.fovY > 0.0f &&
                   result.fovY < PI;
    return result;
}

// Fits one cascade sub-frustum [splitNear, splitFar] (camera view depth) into
// an orthographic sun frame whose center is snapped to the shadow map texel
// grid for per-frame stability.
void BuildCsmCasterLight(Light& caster, const Light& sun,
                         const CsmCameraFrame& cam, const Vector3f& sunUp,
                         float splitNear, float splitFar,
                         bool openGLProjection) {
    const float depthNear = (std::max)(0.1f, splitNear);
    const float depthFar = (std::max)(depthNear + 0.1f, splitFar);

    const Vector3f lightDir = {sun.lightDirection[0], sun.lightDirection[1],
                               sun.lightDirection[2]};
    // Light basis mirrors BuildViewRHMatrix so corner offsets cancel the
    // translation row and the fit stays numerically stable for far anchors.
    Vector3f zAxis = {-lightDir[0], -lightDir[1], -lightDir[2]};
    Normalize(zAxis);
    Vector3f xAxis;
    CrossProduct(xAxis, sunUp, zAxis);
    if (Length(xAxis) <= 0.0f) {
        xAxis = {1.0f, 0.0f, 0.0f};
    } else {
        Normalize(xAxis);
    }
    Vector3f yAxis;
    CrossProduct(yAxis, zAxis, xAxis);

    float minX = 1e30f, maxX = -1e30f, minY = 1e30f, maxY = -1e30f;
    float minZ = 1e30f, maxZ = -1e30f;
    const float depths[2] = {depthNear, depthFar};
    const float tanH = std::tan(cam.fovY * 0.5f);
    for (const float d : depths) {
        const float halfY = tanH * d;
        const float halfX = halfY * cam.aspect;
        const float offsets[4][2] = {{-halfX, -halfY}, {-halfX, halfY},
                                     {halfX, -halfY}, {halfX, halfY}};
        for (const auto& o : offsets) {
            const Vector3f cornerWorld = {
                cam.position[0] + cam.right[0] * o[0] + cam.up[0] * o[1] +
                    cam.forward[0] * d,
                cam.position[1] + cam.right[1] * o[0] + cam.up[1] * o[1] +
                    cam.forward[1] * d,
                cam.position[2] + cam.right[2] * o[0] + cam.up[2] * o[1] +
                    cam.forward[2] * d};
            const float lx = DotProduct(xAxis, cornerWorld);
            const float ly = DotProduct(yAxis, cornerWorld);
            const float lz = DotProduct(zAxis, cornerWorld);
            minX = (std::min)(minX, lx);
            maxX = (std::max)(maxX, lx);
            minY = (std::min)(minY, ly);
            maxY = (std::max)(maxY, ly);
            minZ = (std::min)(minZ, lz);
            maxZ = (std::max)(maxZ, lz);
        }
    }

    const float mapSide =
        static_cast<float>(GfxConfiguration::kShadowMapWidth);
    const float texelX = (maxX - minX) / mapSide;
    const float texelY = (maxY - minY) / mapSide;
    if (!(texelX > 0.0f) || !(texelY > 0.0f)) {
        return;
    }
    const float centerX = (minX + maxX) * 0.5f;
    const float centerY = (minY + maxY) * 0.5f;
    // Snap the box center to the texel grid so cascade frusta do not shimmer
    // when the camera moves by sub-texel amounts.
    const float snappedX = std::floor(centerX / texelX) * texelX;
    const float snappedY = std::floor(centerY / texelY) * texelY;
    const float shiftX = snappedX - centerX;
    const float shiftY = snappedY - centerY;
    // Moving the light by w shifts content by -dot(w, axis) in light space,
    // so this anchor keeps the snapped box.
    Vector3f anchor = {sun.lightPosition[0], sun.lightPosition[1],
                       sun.lightPosition[2]};
    anchor[0] -= xAxis[0] * shiftX + yAxis[0] * shiftY;
    anchor[1] -= xAxis[1] * shiftX + yAxis[1] * shiftY;
    anchor[2] -= xAxis[2] * shiftX + yAxis[2] * shiftY;
    const Vector3f anchorLookAt = {anchor[0] - zAxis[0], anchor[1] - zAxis[1],
                                   anchor[2] - zAxis[2]};

    const float pad = (std::max)(texelX, texelY) * 2.0f;
    const float halfX = (maxX - minX) * 0.5f + pad;
    const float halfY = (maxY - minY) * 0.5f + pad;
    // The sun frame looks along -zAxis and the caster view matrix subtracts
    // dot(zAxis, anchor), so content depth is anchorZ - dot(zAxis, corner).
    // The depth range is padded beyond the sub-frustum so casters straddling
    // a split plane still write full-depth into this cascade's slice, which
    // is what the seam blend in pbr.frag samples from the neighboring tier.
    float anchorZ;
    DotProduct(anchorZ, zAxis, anchor);
    const float depthMargin = (maxZ - minZ) * 0.10f + 2.0f;
    const float nearPlane =
        (std::max)(0.1f, anchorZ - maxZ - pad - depthMargin);
    const float farPlane = anchorZ - minZ + pad + depthMargin;

    BuildViewRHMatrix(caster.lightViewMatrix, anchor, anchorLookAt, sunUp);
    if (openGLProjection) {
        BuildOpenglOrthographicRHMatrix(caster.lightProjectionMatrix, -halfX,
                                        halfX, halfY, -halfY, nearPlane,
                                        farPlane);
    } else {
        BuildOrthographicRHMatrix(caster.lightProjectionMatrix, -halfX, halfX,
                                  halfY, -halfY, nearPlane, farPlane);
    }
    // The shader selects the cascade by camera view depth.
    caster.csmParams = {depthFar, 0.0f, 0.0f, 0.0f};
}
}  // namespace

bool My::PrepareSceneLights(const Scene& scene, bool openGLProjection,
                            LightingFrame& lighting,
                            const ShadowQuality& quality) {
    LightingFrame result;
    result.clipSpaceType = openGLProjection ? 0 : 1;
    uint32_t shadowmapCount = 0;
    uint32_t globalShadowmapCount = 0;
    uint32_t cubeShadowmapCount = 0;
    const CsmCameraFrame csmCamera =
        quality.csmCascades >= 2
            ? BuildCsmCameraFrame(scene, quality.canvasAspect)
            : CsmCameraFrame{};
    for (const auto& entry : scene.LightNodes) {
        const auto node = entry.second.lock();
        if (!node) continue;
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
        light.lightCastShadow = source->GetIfCastShadow();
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
            const auto cameraNode = scene.GetFirstCameraNode();
            if (cameraNode) {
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
            light.lightPosition = target - light.lightDirection * farClip;
            if (std::abs(light.lightDirection[0]) <= 0.2f &&
                std::abs(light.lightDirection[1]) <= 0.2f) {
                up = {0.1f, 0.1f, 1.0f};
            }
            const float halfDistance = (std::min)(farClip * 0.25f, 800.0f);
            if (openGLProjection) {
                BuildOpenglOrthographicRHMatrix(
                    light.lightProjectionMatrix, -halfDistance, halfDistance,
                    halfDistance, -halfDistance, nearClip,
                    farClip + halfDistance);
            } else {
                BuildOrthographicRHMatrix(light.lightProjectionMatrix,
                                          -halfDistance, halfDistance,
                                          halfDistance, -halfDistance, nearClip,
                                          farClip + halfDistance);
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
                case LightType::Infinity: {
                    // Cascaded sun shadows: emit one caster-only light entry
                    // per cascade, each owning one global shadow map slice.
                    // The base sun keeps lighting and delegates depth to the
                    // casters, so every backend renders cascades as ordinary
                    // sun shadow passes without any interface change.
                    const int cascadeCount = (std::min)(
                        quality.csmCascades,
                        static_cast<int>(GfxConfiguration::kMaxCsmCascades));
                    const bool fits =
                        cascadeCount >= 2 && csmCamera.valid &&
                        result.numLights + cascadeCount <= MAX_LIGHTS &&
                        globalShadowmapCount + cascadeCount <=
                            GfxConfiguration::kMaxGlobalShadowMapCount *
                                GfxConfiguration::kMaxCsmCascades;
                    if (fits) {
                        light.csmCascadeCount = cascadeCount;
                        light.csmFirstCasterEntry = result.numLights + 1;
                        light.lightCastShadow = false;
                        const Vector3f sunUp = {up[0], up[1], up[2]};
                        const float lambda = 0.95f;
                        float previous = nearClip;
                        // result.numLights still names the base entry; the
                        // outer loop pushes it after the shadow switch, so
                        // casters start at the following slot.
                        for (int c = 0; c < cascadeCount; ++c) {
                            const float p =
                                static_cast<float>(c + 1) /
                                static_cast<float>(cascadeCount);
                            const float logSplit =
                                nearClip * std::pow(farClip / nearClip, p);
                            const float uniSplit =
                                nearClip + (farClip - nearClip) * p;
                            const float split =
                                lambda * logSplit + (1.0f - lambda) * uniSplit;
                            Light& caster = result.lightInfo.lights[
                                result.numLights + 1 + c];
                            caster = light;
                            caster.lightShadowOnly = 1;
                            caster.csmCascadeCount = 0;
                            caster.csmFirstCasterEntry = 0;
                            caster.lightCastShadow = true;
                            caster.lightIntensity = 0.0f;
                            BuildCsmCasterLight(caster, light, csmCamera,
                                                sunUp, previous, split,
                                                openGLProjection);
                            AllocateShadowMap(
                                caster, globalShadowmapCount,
                                GfxConfiguration::kMaxGlobalShadowMapCount *
                                    GfxConfiguration::kMaxCsmCascades);
                            previous = split;
                        }
                        // The outer loop only pushes the base entry; claim
                        // the caster slots here.
                        result.numLights += cascadeCount;
                    } else {
                        if (cascadeCount >= 2 && !fits) {
                            std::cerr << "[SceneLighting] Cascaded sun "
                                         "shadows unavailable; using the "
                                         "single global shadow map\n";
                        }
                        AllocateShadowMap(
                            light, globalShadowmapCount,
                            GfxConfiguration::kMaxGlobalShadowMapCount);
                    }
                    break;
                }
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
