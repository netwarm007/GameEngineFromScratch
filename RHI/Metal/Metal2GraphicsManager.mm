#import <Metal/Metal.h>

#include <stdexcept>

#include "Metal2RHI.h"
#include "MetalView.h"
#include "Metal2GraphicsManager.h"
#include "MaterialSolidTextures.hpp"
#include "imgui_impl_metal.h"

using namespace My;
using namespace std;

Metal2GraphicsManager::Metal2GraphicsManager(
    std::function<void*()> drawableProvider)
    : m_DrawableProvider(std::move(drawableProvider)) {}

Metal2GraphicsManager::Metal2GraphicsManager(
    ISceneManager& scenes, IPipelineStateManager& pipelines,
    std::function<void*()> drawableProvider)
    : GraphicsManager(scenes, pipelines),
      m_DrawableProvider(std::move(drawableProvider)) {}

int Metal2GraphicsManager::Initialize() {
    if (IsInitialized() || !ImGui::GetCurrentContext() ||
        ImGui::GetIO().BackendRendererUserData) {
        NSLog(@"Metal graphics initialization requires an unbound ImGui context");
        return -1;
    }
    const int result = GraphicsManager::Initialize();
    if (result != 0) return result;

    MetalView* view =
        (MetalView*)(m_DrawableProvider ? m_DrawableProvider() : nullptr);
    if (!view) {
        NSLog(@"Metal graphics initialization requires a native drawable");
        Finalize();
        return -1;
    }
    m_pRHI = [[Metal2RHI alloc] initWithMetalKitView:view device:view.device];
    if (!m_pRHI || ![m_pRHI initialize]) {
        NSLog(@"Metal graphics manager initialization failed");
        Finalize();
        return -1;
    }
    m_ImGuiInitialized = ImGui_ImplMetal_Init(view.device);
    if (!m_ImGuiInitialized) {
        NSLog(@"Metal ImGui renderer initialization failed");
        Finalize();
        return -1;
    }

    return result;
}

void Metal2GraphicsManager::Finalize() {
    if (!IsInitialized()) return;
    [m_pRHI waitForIdle];
    m_DrawPasses.clear();
    GraphicsManager::Finalize();
    if (m_ImGuiInitialized) {
        ImGui_ImplMetal_Shutdown();
        m_ImGuiInitialized = false;
    }
    [m_pRHI finalize];
    [m_pRHI release];
    m_pRHI = nullptr;
}

void Metal2GraphicsManager::Present() { [m_pRHI present]; }

void Metal2GraphicsManager::EndScene() {
    [m_pRHI releaseSceneGeometry];
    GraphicsManager::EndScene();
}

void Metal2GraphicsManager::initializeGeometries(const Scene& scene) {
    uint32_t batch_index = 0;
    uint32_t v_property_offset = 0;
    uint32_t index_offset = 0;

    // load geometries (and materials)
    // TODO: load materials async
    for (auto& _it : scene.GeometryNodes) {
        auto pGeometryNode = _it.second.lock();

        if (pGeometryNode) {
            auto pGeometry = scene.GetGeometry(pGeometryNode->GetSceneObjectRef());
            assert(pGeometry);
            for (size_t meshLod = 0;; ++meshLod) {
                auto pMesh = pGeometry->GetMeshLOD(meshLod).lock();
                if (!pMesh) break;

                // Set the number of vertex properties.
                auto vertexPropertiesCount = pMesh->GetVertexPropertiesCount();

                // Set the number of vertices in the vertex array.
                // auto vertexCount = pMesh->GetVertexCount();

                MTLPrimitiveType mode;
                switch (pMesh->GetPrimitiveType()) {
                    case PrimitiveType::kPrimitiveTypePointList:
                        mode = MTLPrimitiveTypePoint;
                        break;
                    case PrimitiveType::kPrimitiveTypeLineList:
                        mode = MTLPrimitiveTypeLine;
                        break;
                    case PrimitiveType::kPrimitiveTypeLineStrip:
                        mode = MTLPrimitiveTypeLineStrip;
                        break;
                    case PrimitiveType::kPrimitiveTypeTriList:
                        mode = MTLPrimitiveTypeTriangle;
                        break;
                    case PrimitiveType::kPrimitiveTypeTriStrip:
                        mode = MTLPrimitiveTypeTriangleStrip;
                        break;
                    default:
                        // ignore
                        continue;
                }

                for (decltype(vertexPropertiesCount) i = 0; i < vertexPropertiesCount; i++) {
                    const SceneObjectVertexArray& v_property_array = pMesh->GetVertexPropertyArray(i);

                    const auto& attribute = v_property_array.GetAttributeName();
                    const bool skinned = pMesh->GetSkin() &&
                        (attribute == "position" || attribute == "normal" ||
                         attribute == "tangent");
                    [m_pRHI createVertexBuffer:v_property_array skinned:skinned];
                }

                // One draw batch per material index group (bark, leaf cards, ...)
                // like the D3D12, OpenGL and Vulkan backends. Metal previously
                // only ever submitted index group 0, so every submesh beyond the
                // first of a mesh (the procedural vegetation catalog's leaf cards)
                // never reached the color or shadow passes on Metal.
                for (size_t group = 0; group < pMesh->GetIndexGroupCount(); ++group) {
                    if (batch_index >= GfxConfiguration::kMaxDrawBatchCount) {
                        throw std::runtime_error(
                            "Metal draw batch capacity exceeded");
                    }
                    const SceneObjectIndexArray& index_array = pMesh->GetIndexArray(group);

                    MTLIndexType type;
                    switch (index_array.GetIndexType()) {
                        case IndexDataType::kIndexDataTypeInt8:
                            // not supported
                            assert(0);
                            break;
                        case IndexDataType::kIndexDataTypeInt16:
                            type = MTLIndexTypeUInt16;
                            break;
                        case IndexDataType::kIndexDataTypeInt32:
                            type = MTLIndexTypeUInt32;
                            break;
                        default:
                            // not supported by OpenGL
                            cerr << "Error: Unsupported Index Type " << index_array << endl;
                            cerr << "Mesh: " << *pMesh << endl;
                            cerr << "Geometry: " << *pGeometry << endl;
                            continue;
                    }

                    [m_pRHI createIndexBuffer:index_array];

                    auto material_index = index_array.GetMaterialIndex();
                    auto material_key = pGeometryNode->GetMaterialRef(material_index);
                    auto material = scene.GetMaterial(material_key);

                    auto dbc = make_shared<MtlDrawBatchContext>();
                    dbc->batchIndex = batch_index++;
                    dbc->meshLOD = static_cast<uint32_t>(meshLod);
                    dbc->index_offset = index_offset++;
                    dbc->index_count = (uint32_t)index_array.GetIndexCount();
                    dbc->index_mode = mode;
                    dbc->index_type = type;
                    dbc->property_offset = v_property_offset;
                    dbc->property_count = vertexPropertiesCount;

                    auto it = material_map.find(material_key);
                    if (it == material_map.end()) {
                        // load material textures
                        if (material) {
                            const auto pixels = GetMaterialSolidPixels(*material);
                            auto solid_texture = [&](const std::array<uint8_t, 4>& pixel,
                                                     const char* slot) {
                                (void)slot;
                                auto image = MakeSolidImage(pixel);
                                adjust_image(image);
                                auto texture = [m_pRHI createMaterialTexture:image];
                                m_Textures.push_back(texture);
                                return texture;
                            };

                            if (auto& texture = material->GetBaseColor().ValueMap) {
                                auto image = texture->GetTextureImage();
                                if (image) {
                                    adjust_image(*image);
                                    dbc->material.diffuseMap = [m_pRHI createMaterialTexture:*image];
                                    m_Textures.push_back(dbc->material.diffuseMap);
                                }
                            } else {
                                dbc->material.diffuseMap = solid_texture(pixels.diffuse, "diffuse");
                            }

                            if (auto& texture = material->GetNormal().ValueMap) {
                                auto image = texture->GetTextureImage();
                                if (image) {
                                    adjust_image(*image);
                                    dbc->material.normalMap = [m_pRHI createMaterialTexture:*image];
                                    m_Textures.push_back(dbc->material.normalMap);
                                }
                            } else {
                                dbc->material.normalMap = solid_texture(pixels.normal, "normal");
                            }

                            if (auto& texture = material->GetMetallic().ValueMap) {
                                auto image = texture->GetTextureImage();
                                if (image) {
                                    adjust_image(*image);
                                    dbc->material.metallicMap = [m_pRHI createMaterialTexture:*image];
                                    m_Textures.push_back(dbc->material.metallicMap);
                                }
                            } else {
                                dbc->material.metallicMap = solid_texture(pixels.metallic, "metallic");
                            }

                            if (auto& texture = material->GetRoughness().ValueMap) {
                                auto image = texture->GetTextureImage();
                                if (image) {
                                    adjust_image(*image);
                                    dbc->material.roughnessMap = [m_pRHI createMaterialTexture:*image];
                                    m_Textures.push_back(dbc->material.roughnessMap);
                                }
                            } else {
                                dbc->material.roughnessMap = solid_texture(pixels.roughness, "roughness");
                            }

                            if (auto& texture = material->GetAO().ValueMap) {
                                auto image = texture->GetTextureImage();
                                if (image) {
                                    adjust_image(*image);
                                    dbc->material.aoMap = [m_pRHI createMaterialTexture:*image];
                                    m_Textures.push_back(dbc->material.aoMap);
                                }
                            } else {
                                dbc->material.aoMap = solid_texture(pixels.ao, "ao");
                            }

                            material_map.emplace(material_key, dbc->material);
                        }
                    } else {
                        dbc->material = it->second;
                    }

                    dbc->node = pGeometryNode;

                    for (uint32_t i = 0; i < GfxConfiguration::kMaxInFlightFrameCount; i++) {
                        m_Frames[i].batchContexts.push_back(dbc);
                    }

                }

                v_property_offset += vertexPropertiesCount;
            }
        }
    }
}

void Metal2GraphicsManager::initializeSkyBox(const Scene& scene) {
    if (scene.SkyBox) {
        std::vector<std::shared_ptr<My::Image>> images;
        for (uint32_t i = 0; i < 18; i++) {
            auto& texture = scene.SkyBox->GetTexture(i);
            const auto& pImage = texture.GetTextureImage();
            images.push_back(pImage);
        }

        m_Frames[0].skybox = [m_pRHI createSkyBox:images];
        m_Textures.push_back(m_Frames[0].skybox);
    }
}

void Metal2GraphicsManager::BeginFrame(Frame& frame) {
    GraphicsManager::BeginFrame(frame);

    [m_pRHI beginFrame:frame];
}

void Metal2GraphicsManager::EndFrame(Frame& frame) {
    [m_pRHI endFrame:frame];

    m_nFrameIndex = ((m_nFrameIndex + 1) % GfxConfiguration::kMaxInFlightFrameCount);

    GraphicsManager::EndFrame(frame);
}

void Metal2GraphicsManager::BeginPass(Frame& frame) { [m_pRHI beginPass:frame]; }

void Metal2GraphicsManager::EndPass(Frame& frame) { [m_pRHI endPass:frame]; }

void Metal2GraphicsManager::BeginCompute() { [m_pRHI beginCompute]; }

void Metal2GraphicsManager::EndCompute() { [m_pRHI endCompute]; }

void Metal2GraphicsManager::SetPipelineState(const std::shared_ptr<PipelineState>& pipelineState,
                                             const Frame& frame) {
    const std::shared_ptr<MetalPipelineState> pState =
        dynamic_pointer_cast<MetalPipelineState>(pipelineState);
    [m_pRHI setPipelineState:*pState frameContext:frame];
}

void Metal2GraphicsManager::DrawBatch(const Frame& frame) { [m_pRHI drawBatch:frame]; }

void Metal2GraphicsManager::GenerateCubemapArray(TextureCubeArray& texture_array) {
    [m_pRHI generateCubemapArray:texture_array];
    m_Textures.push_back(texture_array);
}

void Metal2GraphicsManager::GenerateTextureArray(Texture2DArray& texture_array) {
    [m_pRHI generateTextureArray:texture_array];
    m_Textures.push_back(texture_array);
}

void Metal2GraphicsManager::BeginShadowMap(const int32_t light_index, const TextureBase* pShadowmap,
                                           const int32_t layer_index, const Frame& frame) {
    [m_pRHI beginShadowMap:light_index
                      shadowmap:reinterpret_cast<id<MTLTexture>>(pShadowmap->handler)
                          width:pShadowmap->width
                         height:pShadowmap->height
                    layer_index:layer_index
                          frame:frame];
}

void Metal2GraphicsManager::EndShadowMap(const TextureBase* pShadowmap, const int32_t layer_index,
                                         const Frame& frame) {
    [m_pRHI endShadowMap:reinterpret_cast<id<MTLTexture>>(pShadowmap->handler)
                  layer_index:layer_index
                        frame:frame];
}

void Metal2GraphicsManager::SetShadowMaps(const Frame& frame) { [m_pRHI setShadowMaps:frame]; }

void Metal2GraphicsManager::ReleaseTexture(TextureBase& texture) {
    [m_pRHI releaseTexture:reinterpret_cast<id<MTLTexture>>(texture.handler)];
}

void Metal2GraphicsManager::DrawSkyBox(const Frame& frame) { [m_pRHI drawSkyBox:frame]; }

void Metal2GraphicsManager::GenerateTextureForWrite(Texture2D& texture) {
    [m_pRHI generateTextureForWrite:texture];
    m_Textures.push_back(texture);
}

void Metal2GraphicsManager::BindTextureForWrite(Texture2D& texture, const uint32_t slot_index) {
    [m_pRHI bindTextureForWrite:reinterpret_cast<id<MTLTexture>>(texture.handler)
                             atIndex:slot_index];
}

void Metal2GraphicsManager::Dispatch(const uint32_t width, const uint32_t height,
                                     const uint32_t depth) {
    [m_pRHI dispatch:width height:height depth:depth];
}

void Metal2GraphicsManager::CreateTextureView(Texture2D& texture_view,
                                              const TextureArrayBase& texture_array,
                                              const uint32_t slice,
                                              const uint32_t mip) {
    [m_pRHI createTextureView:texture_view texture_array:texture_array slice:slice mip:mip];
}

void Metal2GraphicsManager::GenerateTexture(Texture2D& texture) {
    [m_pRHI generateTexture:texture];
}

Texture2D Metal2GraphicsManager::CreateTexture(Image& img) {
    Texture2D result;

    id<MTLTexture> texture = [m_pRHI createTexture:img];
    result.format = texture.pixelFormat;
    result.height = img.Height;
    result.width = img.Width;
    result.mips = static_cast<uint32_t>(texture.mipmapLevelCount);
    result.samples = 1;
    result.pixel_format = img.pixel_format;

    result.handler = (TextureHandler)texture;

    return result;
}

void Metal2GraphicsManager::BindDebugTexture(Texture2D& texture, const uint32_t slot_index) {
    [m_pRHI bindFragmentTexture:(id<MTLTexture>)texture.handler atIndex:slot_index];
}

void Metal2GraphicsManager::UpdateTexture(Texture2D& texture, Image& img) {
    [m_pRHI updateTexture:(id<MTLTexture>)texture.handler image:img];
}
