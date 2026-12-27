#ifndef __CBUFFER_H__
#define __CBUFFER_H__

#define MAX_LIGHTS 100
#define POINT_SHADOW_FAR_PLANE 1000.0f
#define MAX_AREA_LIGHT_BEZIER_SEGMENTS 4096

#include "config.h"

#ifdef __cplusplus
#include "Guid.hpp"
#include "SceneObjectLight.hpp"
#include "geommath.hpp"
using namespace My;
#define SEMANTIC(a)
#define REGISTER(x)
#define unistruct struct
#define SamplerState void

namespace My {
enum LightType { Omni = 0, Spot = 1, Infinity = 2, Area = 3 };
#else
#include "root_signature.h.hlsl"

#define SEMANTIC(a) : a
#define REGISTER(x) : register(x)
#define unistruct cbuffer
#define int32_t int
#define Guid int4
#define Vector2f float2
#define Vector3f float3
#define Vector4f float4
#define Matrix2X2f row_major float2x2
#define Matrix3X3f row_major float3x3
#define Matrix4X4f row_major float4x4
#define LightType int
#define AttenCurveType int
#endif

#ifdef __cplusplus
#define MYGE_INSTANCE_LOCATION(index)
#else
#if defined(MYGE_GLSLANG)
#define MYGE_INSTANCE_LOCATION(index) [[vk::location(index)]]
#else
#define MYGE_INSTANCE_LOCATION(index)
#endif
#endif

struct Light {
    Matrix4X4f lightViewMatrix;               // 64 bytes
    Matrix4X4f lightProjectionMatrix;         // 64 bytes
    float lightIntensity;                     // 4 bytes
    LightType lightType;                      // 4 bytes
    int lightCastShadow;                      // 4 bytes
    int lightShadowMapIndex;                  // 4 bytes
    AttenCurveType lightAngleAttenCurveType;  // 4 bytes
    AttenCurveType lightDistAttenCurveType;   // 4 bytes
    Vector2f lightSize;                       // 8 bytes
    Guid lightGuid;                           // 16 bytes
    Vector4f lightPosition;                   // 16 bytes
    Vector4f lightColor;                      // 16 bytes
    Vector4f lightDirection;                  // 16 bytes
    Vector4f lightDistAttenCurveParams[2];    // 32 bytes
    Vector4f lightAngleAttenCurveParams[2];   // 32 bytes
    // x: use the directional glazing depth layer; y: transmittance through one pane.
    Vector4f directionalGlazing;
    Vector4f lightAreaRight;  // xyz: rectangle right axis; w: radiance scale for LTC.
    int32_t lightAreaBezierStart;
    int32_t lightAreaBezierCount;
    Vector2f lightAreaPadding;
};
#ifdef __cplusplus
static_assert(sizeof(Light) == 336,
              "Light array stride must match the 16-byte HLSL cbuffer layout.");
#endif

struct AreaLightBezierSegment {
    Vector4f controlPoints[4];
};

unistruct PerFrameConstants REGISTER(b10) {
    Matrix4X4f viewMatrix;        // 64 bytes
    Matrix4X4f projectionMatrix;  // 64 bytes
    Vector4f camPos;              // 16 bytes
    int32_t numLights;            // 4 bytes
    int32_t clip_space_type;      // 0 : OpenGL, 1 : others
    float vegetationWindPhase;    // 4 bytes
    float vegetationWindStrength; // 4 bytes
    Vector3f vegetationWindDirection;
#ifdef __cplusplus
    int32_t ltcAreaLights = 0;
#else
    int32_t ltcAreaLights;
#endif
};

unistruct PerBatchConstants REGISTER(b11) {
    Matrix4X4f modelMatrix;          // 64 bytes
#ifdef __cplusplus
    float ambientLightScale = 1.f;
    float directionalLightScale = 1.f;
    float bakedSkyScale = 0.f;
    float bakedDayBounceScale = 0.f;
    float bakedFixtureBounceScale = 0.f;
    float bakedSunBounceScale = 0.f;
    float emissionScale = 0.f;
    float doorWindowScale = 0.f;
    // Dedicated shader ray-box interior-map state; w enables the branch.
    Vector4f interiorOrigin = {0.f, 0.f, 0.f, 0.f};
    Vector4f interiorYaw = {1.f, 0.f, 0.f, 0.f};
    Vector4f interiorBoxMin = {0.f, 0.f, 0.f, 0.f};
    Vector4f interiorBoxMax = {0.f, 0.f, 0.f, 0.f};
    uint32_t vegetationWindMode = 0; // 4 bytes
#else
    float ambientLightScale;
    float directionalLightScale;
    float bakedSkyScale;
    float bakedDayBounceScale;
    float bakedFixtureBounceScale;
    float bakedSunBounceScale;
    float emissionScale;
    float doorWindowScale;
    Vector4f interiorOrigin;
    Vector4f interiorYaw;
    Vector4f interiorBoxMin;
    Vector4f interiorBoxMax;
    uint vegetationWindMode;
#endif
};

unistruct LightInfo REGISTER(b12) {
    struct Light lights[MAX_LIGHTS];
};

unistruct DebugConstants REGISTER(b13) {
    Vector4f front_color;  // 16 bytes
    Vector4f back_color;   // 16 bytes
    float layer_index;     // 4 bytes
    float mip_level;       // 4 bytes
    float line_width;      // 4 bytes
    float padding0;        // 4 bytes
};                         // 48 bytes

unistruct ShadowMapConstants REGISTER(b13) {
    int32_t light_index;          // 4 bytes
    float shadowmap_layer_index;  // 4 bytes
    float near_plane;             // 4 bytes
    float far_plane;              // 4 bytes
    Matrix4X4f shadowMatrices[6];
};                                // 400 bytes

#ifdef __cplusplus
const size_t kSizePerFrameConstantBuffer =
    ALIGN(sizeof(PerFrameConstants),
          256);  // CB size is required to be 256-byte aligned.
const size_t kSizePerBatchConstantBuffer =
    ALIGN(sizeof(PerBatchConstants),
          256);  // CB size is required to be 256-byte aligned.
const size_t kSizeLightInfo = ALIGN(
    sizeof(LightInfo), 256);  // CB size is required to be 256-byte aligned.
static_assert(sizeof(AreaLightBezierSegment) == 64);
static_assert(kSizeLightInfo <= 64 * 1024,
              "LightInfo must fit within a D3D12 constant buffer.");
const size_t kSizeDebugConstantBuffer =
    ALIGN(sizeof(DebugConstants),
          256);  // CB size is required to be 256-byte aligned.
const size_t kSizeShadowMapConstantBuffer =
    ALIGN(sizeof(ShadowMapConstants),
          256);  // CB size is required to be 256-byte aligned.

enum A2V_TYPES {
    A2V_TYPES_NONE,
    A2V_TYPES_FULL,
    A2V_TYPES_SIMPLE,
    A2V_TYPES_POS_ONLY,
    A2V_TYPES_CUBE
};
#endif

struct a2v {
    Vector3f inputPosition SEMANTIC(POSITION);
    Vector3f inputNormal SEMANTIC(NORMAL);
    Vector2f inputUV SEMANTIC(TEXCOORD);
    Vector3f inputTangent SEMANTIC(TANGENT);
    MYGE_INSTANCE_LOCATION(4) Vector4f instanceTransformRow0 SEMANTIC(TEXCOORD4);
    MYGE_INSTANCE_LOCATION(5) Vector4f instanceTransformRow1 SEMANTIC(TEXCOORD5);
    MYGE_INSTANCE_LOCATION(6) Vector4f instanceTransformRow2 SEMANTIC(TEXCOORD6);
    MYGE_INSTANCE_LOCATION(7) Vector4f instanceTransformRow3 SEMANTIC(TEXCOORD7);
};

struct a2v_simple {
    Vector3f inputPosition SEMANTIC(POSITION);
    Vector2f inputUV SEMANTIC(TEXCOORD);
};

struct a2v_pos_only {
    Vector3f inputPosition SEMANTIC(POSITION);
    MYGE_INSTANCE_LOCATION(4) Vector4f instanceTransformRow0 SEMANTIC(TEXCOORD4);
    MYGE_INSTANCE_LOCATION(5) Vector4f instanceTransformRow1 SEMANTIC(TEXCOORD5);
    MYGE_INSTANCE_LOCATION(6) Vector4f instanceTransformRow2 SEMANTIC(TEXCOORD6);
    MYGE_INSTANCE_LOCATION(7) Vector4f instanceTransformRow3 SEMANTIC(TEXCOORD7);
};

struct a2v_cube {
    Vector3f inputPosition SEMANTIC(POSITION);
    Vector3f inputUVW SEMANTIC(TEXCOORD);
};

// Skybox draws read only the position and never bind an instance stream, so
// their input signature must not declare the shared instance rows.
struct a2v_skybox {
    Vector3f inputPosition SEMANTIC(POSITION);
};

#ifndef __cplusplus
Matrix4X4f GetInstanceTransform(a2v a) {
    Matrix4X4f transform;
    transform[0] = a.instanceTransformRow0;
    transform[1] = a.instanceTransformRow1;
    transform[2] = a.instanceTransformRow2;
    transform[3] = a.instanceTransformRow3;
    return transform;
}

Matrix4X4f GetInstanceTransform(a2v_pos_only a) {
    Matrix4X4f transform;
    transform[0] = a.instanceTransformRow0;
    transform[1] = a.instanceTransformRow1;
    transform[2] = a.instanceTransformRow2;
    transform[3] = a.instanceTransformRow3;
    return transform;
}
#endif

#ifdef __cplusplus
#include <Image.hpp>
using TextureHandler = intptr_t;
using TextureFormat = intptr_t;

struct TextureBase {
    TextureHandler handler = 0;
    TextureHandler buff = 0;
    TextureFormat format = 0;
    PIXEL_FORMAT pixel_format;
    
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mips = 1;
    uint32_t samples = 1;
};

struct TextureArrayBase : virtual TextureBase {
    uint32_t size = 0;
};

struct Texture2D : virtual TextureBase {
};

struct TextureCube : virtual TextureBase {
};

struct Texture2DArray : Texture2D, TextureArrayBase {
};

struct TextureCubeArray : TextureCube, TextureArrayBase {
};

struct material_textures {
    Texture2D diffuseMap;
    Texture2D normalMap;
    Texture2D metallicMap;
    Texture2D roughnessMap;
    Texture2D aoMap;
    Texture2D heightMap;
    Texture2D bakedSunBounce;
    Texture2D doorWindowDelta;
    Texture2D interiorMap;
};

struct global_textures {
    Texture2D brdfLUT;
    TextureCubeArray skybox;
    Texture2D terrainHeightMap;
};

struct frame_textures {
    Texture2DArray shadowMap;
    Texture2DArray globalShadowMap;
    TextureCubeArray cubeShadowMap;
};
#else
Texture2D diffuseMap REGISTER(t0);
Texture2D normalMap REGISTER(t1);
Texture2D metallicMap REGISTER(t2);
Texture2D roughnessMap REGISTER(t3);
Texture2D aoMap REGISTER(t4);
Texture2D heightMap REGISTER(t5);
Texture2D brdfLUT REGISTER(t6);
Texture2DArray shadowMap REGISTER(t7);
Texture2DArray globalShadowMap REGISTER(t8);
#if defined(OS_WEBASSEMBLY)
Texture2DArray cubeShadowMap REGISTER(t9);
Texture2DArray skybox REGISTER(t10);
#else
TextureCubeArray cubeShadowMap REGISTER(t9);
TextureCubeArray skybox REGISTER(t10);
#endif
Texture2D terrainHeightMap REGISTER(t11);
#if defined(OS_WINDOWS) && !defined(MYGE_GLSLANG)
Texture2D bakedSunBounce REGISTER(t12);
Texture2D doorWindowDelta REGISTER(t13);
Texture2D ltcMatrix REGISTER(t14);
Texture2D ltcMagnitude REGISTER(t15);
#if !defined(LTC_INTEGRATION_TEST)
StructuredBuffer<AreaLightBezierSegment> areaLightBezierSegments REGISTER(t16);
#endif
#endif
#if !defined(OS_MACOS)
Texture2D interiorMap REGISTER(t17);
#endif

// samplers
SamplerState samp0 REGISTER(s0);
#if defined(MYGE_VULKAN)
SamplerState shadowSampler REGISTER(s1);
#else
#define shadowSampler samp0
#endif
#endif

#define MyRS1                                           \
    "RootFlags( ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT ), " \
    "CBV(b10, space = 0, flags = DATA_STATIC), "        \
    "RootConstants(num32BitConstants=44, b11), "        \
    "DescriptorTable( CBV(b12, numDescriptors = 2, "    \
    "        flags = DESCRIPTORS_VOLATILE), "           \
    "SRV(t0, numDescriptors = 18, "                     \
    "        flags = DESCRIPTORS_VOLATILE), "           \
    "UAV(u0, numDescriptors = unbounded, "              \
    "        flags = DESCRIPTORS_VOLATILE)), "          \
    "DescriptorTable( Sampler(s0, space=0, numDescriptors = 8))"

#ifdef __cplusplus
}  // namespace My
#endif
#endif  // !__CBUFFER_H__
