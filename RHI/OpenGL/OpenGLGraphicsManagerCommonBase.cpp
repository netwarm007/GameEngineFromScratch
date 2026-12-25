#include "OpenGLGraphicsManagerCommonBase.hpp"
#include "MaterialSolidTextures.hpp"
#include "SceneSkinning.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>

#include "OpenGLPipelineStateManagerCommonBase.hpp"
#include "PointShadowMatrices.hpp"

#if defined(OS_ANDROID) || defined(OS_WEBASSEMBLY)
#include <GLES3/gl32.h>
#define GLAD_GL_ARB_compute_shader 0
#else
#include "glad/glad.h"
#endif

#include "BaseApplication.hpp"
#include "EngineAllocation.hpp"

using namespace std;
using namespace My;

void OpenGLGraphicsManagerCommonBase::Present() { glFlush(); }

bool OpenGLGraphicsManagerCommonBase::setShaderParameter(
    const char* paramName, const Matrix4X4f& param) {
    unsigned int location;

    location = glGetUniformLocation(m_CurrentShader, paramName);
    if (location == -1) {
        return false;
    }
    glUniformMatrix4fv(location, 1, false, param);

    return true;
}

bool OpenGLGraphicsManagerCommonBase::setShaderParameter(
    const char* paramName, const Matrix4X4f* param, const int32_t count) {
    bool result = true;
    char uniformName[256];

    for (int32_t i = 0; i < count; i++) {
        snprintf(uniformName, 256, "%s[%d]", paramName, i);
        result &= setShaderParameter(uniformName, *(param + i));
    }

    return result;
}

bool OpenGLGraphicsManagerCommonBase::setShaderParameter(
    const char* paramName, const Vector2f& param) {
    unsigned int location;

    location = glGetUniformLocation(m_CurrentShader, paramName);
    if (location == -1) {
        return false;
    }
    glUniform2fv(location, 1, param);

    return true;
}

bool OpenGLGraphicsManagerCommonBase::setShaderParameter(
    const char* paramName, const Vector3f& param) {
    unsigned int location;

    location = glGetUniformLocation(m_CurrentShader, paramName);
    if (location == -1) {
        return false;
    }
    glUniform3fv(location, 1, param);

    return true;
}

bool OpenGLGraphicsManagerCommonBase::setShaderParameter(
    const char* paramName, const Vector4f& param) {
    unsigned int location;

    location = glGetUniformLocation(m_CurrentShader, paramName);
    if (location == -1) {
        return false;
    }
    glUniform4fv(location, 1, param);

    return true;
}

bool OpenGLGraphicsManagerCommonBase::setShaderParameter(const char* paramName,
                                                         const float param) {
    unsigned int location;

    location = glGetUniformLocation(m_CurrentShader, paramName);
    if (location == -1) {
        return false;
    }
    glUniform1f(location, param);

    return true;
}

bool OpenGLGraphicsManagerCommonBase::setShaderParameter(const char* paramName,
                                                         const int32_t param) {
    unsigned int location;

    location = glGetUniformLocation(m_CurrentShader, paramName);
    if (location == -1) {
        return false;
    }
    glUniform1i(location, param);

    return true;
}

bool OpenGLGraphicsManagerCommonBase::setShaderParameter(const char* paramName,
                                                         const uint32_t param) {
    unsigned int location;

    location = glGetUniformLocation(m_CurrentShader, paramName);
    if (location == -1) {
        return false;
    }
    glUniform1ui(location, param);

    return true;
}

bool OpenGLGraphicsManagerCommonBase::setShaderParameter(const char* paramName,
                                                         const bool param) {
    unsigned int location;

    location = glGetUniformLocation(m_CurrentShader, paramName);
    if (location == -1) {
        return false;
    }
    glUniform1f(location, param);

    return true;
}

void OpenGLGraphicsManagerCommonBase::initializeGeometries(const Scene& scene) {
    uint32_t batch_index = 0;

    // Geometries
    for (const auto& _it : scene.GeometryNodes) {
        const auto& pGeometryNode = _it.second.lock();
        if (pGeometryNode) {
            const auto& pGeometry =
                scene.GetGeometry(pGeometryNode->GetSceneObjectRef());
            assert(pGeometry);
            for (size_t meshLod = 0;; ++meshLod) {
                const auto pMesh = pGeometry->GetMeshLOD(meshLod).lock();
                if (!pMesh) break;

                // Set the number of vertex properties.
                const auto vertexPropertiesCount =
                    pMesh->GetVertexPropertiesCount();

                // Allocate an OpenGL vertex array object.
                uint32_t vao;
                glGenVertexArrays(1, &vao);

                // Bind the vertex array object to store all the buffers and vertex
                // attributes we create here.
                glBindVertexArray(vao);

                uint32_t buffer_id;
                std::vector<uint32_t> skinnedBuffers;
                if (pMesh->GetSkin()) skinnedBuffers.resize(vertexPropertiesCount);

                for (uint32_t i = 0; i < vertexPropertiesCount; i++) {
                    const SceneObjectVertexArray& v_property_array =
                        pMesh->GetVertexPropertyArray(i);
                    const auto v_property_array_data_size =
                        v_property_array.GetDataSize();
                    const auto v_property_array_data = v_property_array.GetData();

                    // Generate an ID for the vertex buffer.
                    glGenBuffers(1, &buffer_id);

                    // Bind the vertex buffer and load the vertex (position and
                    // color) data into the vertex buffer.
                    glBindBuffer(GL_ARRAY_BUFFER, buffer_id);
                    const auto& attribute = v_property_array.GetAttributeName();
                    const bool dynamic = pMesh->GetSkin() &&
                        (attribute == "position" || attribute == "normal" ||
                         attribute == "tangent");
                    glBufferData(GL_ARRAY_BUFFER, v_property_array_data_size,
                                 v_property_array_data, dynamic ? GL_DYNAMIC_DRAW : GL_STATIC_DRAW);
                    if (dynamic) skinnedBuffers[i] = buffer_id;

                    glEnableVertexAttribArray(i);

                    switch (v_property_array.GetDataType()) {
                        case VertexDataType::kVertexDataTypeFloat1:
                            glVertexAttribPointer(i, 1, GL_FLOAT, false, 0,
                                                  nullptr);
                            break;
                        case VertexDataType::kVertexDataTypeFloat2:
                            glVertexAttribPointer(i, 2, GL_FLOAT, false, 0,
                                                  nullptr);
                            break;
                        case VertexDataType::kVertexDataTypeFloat3:
                            glVertexAttribPointer(i, 3, GL_FLOAT, false, 0,
                                                  nullptr);
                            break;
                        case VertexDataType::kVertexDataTypeFloat4:
                            glVertexAttribPointer(i, 4, GL_FLOAT, false, 0,
                                                  nullptr);
                            break;
    #if !defined(OS_ANDROID) && !defined(OS_WEBASSEMBLY)
                        case VertexDataType::kVertexDataTypeDouble1:
                            glVertexAttribPointer(i, 1, GL_DOUBLE, false, 0,
                                                  nullptr);
                            break;
                        case VertexDataType::kVertexDataTypeDouble2:
                            glVertexAttribPointer(i, 2, GL_DOUBLE, false, 0,
                                                  nullptr);
                            break;
                        case VertexDataType::kVertexDataTypeDouble3:
                            glVertexAttribPointer(i, 3, GL_DOUBLE, false, 0,
                                                  nullptr);
                            break;
                        case VertexDataType::kVertexDataTypeDouble4:
                            glVertexAttribPointer(i, 4, GL_DOUBLE, false, 0,
                                                  nullptr);
                            break;
    #endif
                        default:
                            assert(0);
                    }

                    m_Buffers.push_back(buffer_id);
                }

                const auto indexGroupCount = pMesh->GetIndexGroupCount();

                uint32_t mode;
                switch (pMesh->GetPrimitiveType()) {
                    case PrimitiveType::kPrimitiveTypePointList:
                        mode = GL_POINTS;
                        break;
                    case PrimitiveType::kPrimitiveTypeLineList:
                        mode = GL_LINES;
                        break;
                    case PrimitiveType::kPrimitiveTypeLineStrip:
                        mode = GL_LINE_STRIP;
                        break;
                    case PrimitiveType::kPrimitiveTypeTriList:
                        mode = GL_TRIANGLES;
                        break;
                    case PrimitiveType::kPrimitiveTypeTriStrip:
                        mode = GL_TRIANGLE_STRIP;
                        break;
                    case PrimitiveType::kPrimitiveTypeTriFan:
                        mode = GL_TRIANGLE_FAN;
                        break;
                    default:
                        // ignore
                        continue;
                }

                for (uint32_t i = 0; i < indexGroupCount; i++) {
                    // Generate an ID for the index buffer.
                    glGenBuffers(1, &buffer_id);

                    const SceneObjectIndexArray& index_array =
                        pMesh->GetIndexArray(i);
                    const auto index_array_size = index_array.GetDataSize();
                    const auto index_array_data = index_array.GetData();

                    // Bind the index buffer and load the index data into it.
                    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, buffer_id);
                    glBufferData(GL_ELEMENT_ARRAY_BUFFER, index_array_size,
                                 index_array_data, GL_STATIC_DRAW);

                    // Set the number of indices in the index array.
                    auto indexCount =
                        static_cast<int32_t>(index_array.GetIndexCount());
                    uint32_t type;
                    switch (index_array.GetIndexType()) {
                        case IndexDataType::kIndexDataTypeInt8:
                            type = GL_UNSIGNED_BYTE;
                            break;
                        case IndexDataType::kIndexDataTypeInt16:
                            type = GL_UNSIGNED_SHORT;
                            break;
                        case IndexDataType::kIndexDataTypeInt32:
                            type = GL_UNSIGNED_INT;
                            break;
                        default:
                            // not supported by OpenGL
                            cerr << "Error: Unsupported Index Type " << index_array
                                 << endl;
                            cerr << "Mesh: " << *pMesh << endl;
                            cerr << "Geometry: " << *pGeometry << endl;
                            continue;
                    }

                    m_Buffers.push_back(buffer_id);

                    auto dbc = MakeEngineShared<OpenGLDrawBatchContext>();
                    dbc->skinnedBuffers = skinnedBuffers;
                    dbc->indexBuffer = buffer_id;

                    const auto material_index = index_array.GetMaterialIndex();
                    const auto& material_key =
                        pGeometryNode->GetMaterialRef(material_index);
                    const auto material = scene.GetMaterial(material_key);
                    if (material) {
                        dbc->interiorCubemapMode =
                            material->GetInteriorCubemapMode();
                        dbc->interiorCubemapSlice =
                            material->GetInteriorCubemapSlice();
                        dbc->interiorCubemapIntensity =
                            material->GetInteriorCubemapIntensity();
                        function<Texture2D(const string, const shared_ptr<Image>&)>
                            upload_texture = [this](
                                                 const string& texture_key,
                                                 const shared_ptr<Image>& texture) {
                                GLuint texture_id;
                                Texture2D texture_out;

                                glGenTextures(1, &texture_id);
                                glBindTexture(GL_TEXTURE_2D, texture_id);
                                uint32_t format, internal_format, type;
                                getOpenGLTextureFormat(*texture, format,
                                                       internal_format, type);
                                if (texture->compressed) {
                                    glCompressedTexImage2D(
                                        GL_TEXTURE_2D, 0, internal_format,
                                        texture->Width, texture->Height, 0,
                                        static_cast<int32_t>(texture->data_size),
                                        texture->data);
                                } else {
                                    glTexImage2D(GL_TEXTURE_2D, 0, internal_format,
                                                 texture->Width, texture->Height, 0,
                                                 format, type, texture->data);
                                }

                                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S,
                                                GL_REPEAT);
                                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T,
                                                GL_REPEAT);
                                glTexParameteri(GL_TEXTURE_2D,
                                                GL_TEXTURE_MAG_FILTER, GL_LINEAR);
                                glTexParameteri(GL_TEXTURE_2D,
                                                GL_TEXTURE_MIN_FILTER,
                                                GL_LINEAR_MIPMAP_LINEAR);
                                glGenerateMipmap(GL_TEXTURE_2D);

                                glBindTexture(GL_TEXTURE_2D, 0);

                                texture_out.handler = static_cast<TextureHandler>(texture_id);
                                texture_out.format = internal_format;
                                texture_out.pixel_format = texture->pixel_format;
                                texture_out.width = texture->Width;
                                texture_out.height = texture->Height;

                                m_Textures.push_back(texture_out);
                                return texture_out;
                            };

                        const auto pixels = GetMaterialSolidPixels(*material);
                        auto solid_texture = [&](const std::array<uint8_t, 4>& pixel,
                                                 const char* slot) {
                            return upload_texture(
                                material->GetName() + "#solid#" + slot,
                                std::make_shared<Image>(MakeSolidImage(pixel)));
                        };

                        // base color / albedo
                        const auto& color = material->GetBaseColor();
                        if (color.ValueMap) {
                            const auto& texture_key = color.ValueMap->GetName();
                            const auto& image = color.ValueMap->GetTextureImage();
                            if (image) {
                                dbc->material.diffuseMap =
                                    upload_texture(texture_key, image);
                            }
                        } else {
                            dbc->material.diffuseMap =
                                solid_texture(pixels.diffuse, "diffuse");
                        }

                        // normal
                        const auto& normal = material->GetNormal();
                        if (normal.ValueMap) {
                            const auto& texture_key = normal.ValueMap->GetName();
                            const auto& image = normal.ValueMap->GetTextureImage();
                            if (image) {
                                dbc->material.normalMap =
                                    upload_texture(texture_key, image);
                            }
                        } else {
                            dbc->material.normalMap =
                                solid_texture(pixels.normal, "normal");
                        }

                        // metallic
                        const auto& metallic = material->GetMetallic();
                        if (metallic.ValueMap) {
                            const auto& texture_key = metallic.ValueMap->GetName();
                            const auto& image =
                                metallic.ValueMap->GetTextureImage();
                            if (image) {
                                dbc->material.metallicMap =
                                    upload_texture(texture_key, image);
                            }
                        } else {
                            dbc->material.metallicMap =
                                solid_texture(pixels.metallic, "metallic");
                        }

                        // roughness
                        const auto& roughness = material->GetRoughness();
                        if (roughness.ValueMap) {
                            const auto& texture_key = roughness.ValueMap->GetName();
                            const auto& image =
                                roughness.ValueMap->GetTextureImage();
                            if (image) {
                                dbc->material.roughnessMap =
                                    upload_texture(texture_key, image);
                            }
                        } else {
                            dbc->material.roughnessMap =
                                solid_texture(pixels.roughness, "roughness");
                        }

                        // ao
                        const auto& ao = material->GetAO();
                        if (ao.ValueMap) {
                            const auto& texture_key = ao.ValueMap->GetName();
                            const auto& image = ao.ValueMap->GetTextureImage();
                            if (image) {
                                dbc->material.aoMap =
                                    upload_texture(texture_key, image);
                            }
                        } else {
                            dbc->material.aoMap = solid_texture(pixels.ao, "ao");
                        }

                        // height map
                        const auto& heightmap = material->GetHeight();
                        if (heightmap.ValueMap) {
                            const auto& texture_key = heightmap.ValueMap->GetName();
                            const auto& image =
                                heightmap.ValueMap->GetTextureImage();
                            if (image) {
                                dbc->material.heightMap =
                                    upload_texture(texture_key, image);
                            }
                        } else {
                            dbc->material.heightMap =
                                solid_texture(pixels.height, "height");
                        }
                    }

                    glBindVertexArray(0);

                    dbc->batchIndex = batch_index++;
                    dbc->meshLOD = static_cast<uint32_t>(meshLod);
                    dbc->vao = vao;
                    dbc->mode = mode;
                    dbc->type = type;
                    dbc->count = indexCount;
                    dbc->node = pGeometryNode;

                    for (int32_t n = 0;
                         n < GfxConfiguration::kMaxInFlightFrameCount; n++) {
                        m_Frames[n].batchContexts.push_back(dbc);
                    }
                }
            }
        }
    }
}

void OpenGLGraphicsManagerCommonBase::initializeSkyBox(const Scene& scene) {
    // load skybox, irradiance map and radiance map
    uint32_t texture_id;
    const size_t kMaxMipLevels = 10;
    glGenTextures(1, &texture_id);
    GLenum target;
#if defined(OS_WEBASSEMBLY)
    target = GL_TEXTURE_2D_ARRAY;
#else
    target = GL_TEXTURE_CUBE_MAP_ARRAY;
#endif
    glBindTexture(target, texture_id);
    glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(target, GL_TEXTURE_BASE_LEVEL, 0);
    glTexParameteri(target, GL_TEXTURE_MAX_LEVEL, kMaxMipLevels);
    glTexParameteri(target, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(target, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(target, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);

    assert(scene.SkyBox);

    uint32_t format, internal_format, type;
    // skybox, irradiance map
    for (uint32_t i = 0; i < 12; i++) {
        auto& texture = scene.SkyBox->GetTexture(i);
        const auto& pImage = texture.GetTextureImage();
        getOpenGLTextureFormat(*pImage, format, internal_format, type);

        if (i == 0)  // do this only once
        {
            const uint32_t faces = 6;
            const uint32_t indexies = 2;
            constexpr int32_t depth = faces * indexies;
            glTexStorage3D(target, kMaxMipLevels, internal_format,
                           pImage->Width, pImage->Height, depth);
        }

        int32_t level = i / 6;
        int32_t zoffset = i % 6;
        if (pImage->compressed) {
            glCompressedTexSubImage3D(
                target, level, 0, 0, zoffset, pImage->Width, pImage->Height, 1,
                internal_format,
                static_cast<int32_t>(pImage->mipmaps[0].data_size),
                pImage->data);
        } else {
            glTexSubImage3D(target, level, 0, 0, zoffset, pImage->Width,
                            pImage->Height, 1, format, type, pImage->data);
        }
    }

    // radiance map
    for (uint32_t i = 12; i < 18; i++) {
        auto& texture = scene.SkyBox->GetTexture(i);
        const auto& pImage = texture.GetTextureImage();
        getOpenGLTextureFormat(*pImage, format, internal_format, type);

        int32_t zoffset = (i % 6) + 6;
        for (decltype(pImage->mipmaps.size()) level = 0;
             level < min(pImage->mipmaps.size(), kMaxMipLevels); level++) {
            if (pImage->compressed) {
                glCompressedTexSubImage3D(
                    target, level, 0, 0, zoffset, pImage->mipmaps[level].Width,
                    pImage->mipmaps[level].Height, 1, internal_format,
                    static_cast<int32_t>(pImage->mipmaps[level].data_size),
                    pImage->data + pImage->mipmaps[level].offset);
            } else {
                glTexSubImage3D(target, level, 0, 0, zoffset,
                                pImage->mipmaps[level].Width,
                                pImage->mipmaps[level].Height, 1, format, type,
                                pImage->data + pImage->mipmaps[level].offset);
            }
        }
    }

    auto& texture = scene.SkyBox->GetTexture(0);
    const auto& pImage = texture.GetTextureImage();
    auto width = pImage->Width;
    auto height = pImage->Height;

    m_Frames[0].skybox.handler = static_cast<TextureHandler>(texture_id);
    m_Frames[0].skybox.format = internal_format;
    m_Frames[0].skybox.pixel_format = pImage->pixel_format;
    m_Frames[0].skybox.width = width;
    m_Frames[0].skybox.height = height;
    m_Frames[0].skybox.size = 2;
    m_Frames[0].skybox.mips = pImage->mipmaps.size();
    m_Textures.push_back(m_Frames[0].skybox);

    glBindTexture(target, 0);

    // skybox VAO
    uint32_t skyboxVAO, skyboxVBO[2];
    glGenVertexArrays(1, &skyboxVAO);
    glGenBuffers(2, skyboxVBO);
    glBindVertexArray(skyboxVAO);
    // vertex buffer
    glBindBuffer(GL_ARRAY_BUFFER, skyboxVBO[0]);
    glBufferData(GL_ARRAY_BUFFER, sizeof(SceneObjectSkyBox::skyboxVertices),
                 SceneObjectSkyBox::skyboxVertices.data(), GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);

    // index buffer
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, skyboxVBO[1]);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER,
                 sizeof(SceneObjectSkyBox::skyboxIndices),
                 SceneObjectSkyBox::skyboxIndices.data(), GL_STATIC_DRAW);

    glBindVertexArray(0);

    m_Buffers.push_back(skyboxVBO[0]);
    m_Buffers.push_back(skyboxVBO[1]);

    m_SkyBoxDrawBatchContext.vao = skyboxVAO;
    m_SkyBoxDrawBatchContext.mode = GL_TRIANGLES;
    m_SkyBoxDrawBatchContext.type = GL_UNSIGNED_SHORT;
    m_SkyBoxDrawBatchContext.count =
        sizeof(SceneObjectSkyBox::skyboxIndices) /
        sizeof(SceneObjectSkyBox::skyboxIndices[0]);

    // Independent interior cubemap array, uploaded with the same face order
    // as the skybox so all backends sample identical slice indices.
    const auto interiorCubemaps = scene.GetInteriorCubemaps();
    if (!interiorCubemaps.empty()) {
        const auto& firstImage = *interiorCubemaps.front()->faces[0];
        uint32_t interiorFormat = 0, interiorInternalFormat = 0,
                 interiorType = 0;
        getOpenGLTextureFormat(firstImage, interiorFormat,
                               interiorInternalFormat, interiorType);
        const uint32_t mipLevels =
            static_cast<uint32_t>(firstImage.mipmaps.size());
        const uint32_t layerCount =
            static_cast<uint32_t>(interiorCubemaps.size()) * 6u;
        GLuint interiorId = 0;
        glGenTextures(1, &interiorId);
        glBindTexture(target, interiorId);
        glTexParameteri(target, GL_TEXTURE_MIN_FILTER,
                        GL_LINEAR_MIPMAP_LINEAR);
        glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(target, GL_TEXTURE_BASE_LEVEL, 0);
        glTexParameteri(target, GL_TEXTURE_MAX_LEVEL, mipLevels - 1);
        glTexParameteri(target, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(target, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexParameteri(target, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
        glTexStorage3D(target, static_cast<GLsizei>(mipLevels),
                       interiorInternalFormat, firstImage.Width,
                       firstImage.Height, static_cast<GLsizei>(layerCount));
        for (uint32_t cube = 0; cube < interiorCubemaps.size(); ++cube) {
            const auto& cubemap = interiorCubemaps[cube];
            for (uint32_t face = 0; face < kCubemapFaceCount; ++face) {
                const auto& faceImage = *cubemap->faces[face];
                uint32_t format = 0, internalFormat = 0, type = 0;
                getOpenGLTextureFormat(faceImage, format, internalFormat,
                                       type);
                if (internalFormat != interiorInternalFormat ||
                    faceImage.Width != firstImage.Width ||
                    faceImage.Height != firstImage.Height ||
                    faceImage.mipmaps.size() != mipLevels) {
                    throw std::invalid_argument(
                        "OpenGL interior cubemap faces must share format, size and mip count");
                }
                const int32_t layer = static_cast<int32_t>(
                    cube * kCubemapFaceCount + face);
                for (uint32_t level = 0; level < mipLevels; ++level) {
                    const auto& mip = faceImage.mipmaps[level];
                    if (faceImage.compressed) {
                        glCompressedTexSubImage3D(
                            target, level, 0, 0, layer, mip.Width, mip.Height,
                            1, internalFormat,
                            static_cast<int32_t>(mip.data_size),
                            faceImage.data + mip.offset);
                    } else {
                        glTexSubImage3D(target, level, 0, 0, layer, mip.Width,
                                        mip.Height, 1, format, type,
                                        faceImage.data + mip.offset);
                    }
                }
            }
        }
        glBindTexture(target, 0);

        auto& interiorArray = m_Frames[0].interiorCubemaps;
        interiorArray.handler = static_cast<TextureHandler>(interiorId);
        interiorArray.format = interiorInternalFormat;
        interiorArray.pixel_format = firstImage.pixel_format;
        interiorArray.width = firstImage.Width;
        interiorArray.height = firstImage.Height;
        interiorArray.mips = mipLevels;
        interiorArray.size = static_cast<uint32_t>(interiorCubemaps.size());
        m_Textures.push_back(interiorArray);
    }
}

Texture2D OpenGLGraphicsManagerCommonBase::CreateTexture(Image& img) {
    Texture2D result;
    if (!img.data) return result;

    GLuint texture_id;
    glGenTextures(1, &texture_id);
    glBindTexture(GL_TEXTURE_2D, texture_id);

    uint32_t format, internal_format, type;
    getOpenGLTextureFormat(img, format, internal_format, type);
    if (img.compressed) {
        glCompressedTexImage2D(GL_TEXTURE_2D, 0, internal_format, img.Width,
                               img.Height, 0,
                               static_cast<int32_t>(img.data_size), img.data);
    } else {
        glTexImage2D(GL_TEXTURE_2D, 0, internal_format, img.Width, img.Height,
                     0, format, type, img.data);
    }

    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);

    glBindTexture(GL_TEXTURE_2D, 0);

    result.handler = static_cast<TextureHandler>(texture_id);
    result.format = internal_format;
    result.pixel_format = img.pixel_format;
    result.width = img.Width;
    result.height = img.Height;

    return result;
}

void OpenGLGraphicsManagerCommonBase::EndScene() {
    if (!m_Buffers.empty() || !m_Textures.empty()) glFinish();
    for (int i = 0; i < m_Frames.size(); i++) {
        auto& batchContexts = m_Frames[i].batchContexts;

        for (auto& dbc : batchContexts) {
            glDeleteVertexArrays(
                1, &dynamic_pointer_cast<OpenGLDrawBatchContext>(dbc)->vao);
        }

        batchContexts.clear();

        if (m_uboDrawFrameConstant[i]) {
            glDeleteBuffers(1, &m_uboDrawFrameConstant[i]);
            m_uboDrawFrameConstant[i] = 0;
        }

        if (m_uboDrawBatchConstant[i]) {
            glDeleteBuffers(1, &m_uboDrawBatchConstant[i]);
            m_uboDrawBatchConstant[i] = 0;
        }

        if (m_uboLightInfo[i]) {
            glDeleteBuffers(1, &m_uboLightInfo[i]);
            m_uboLightInfo[i] = 0;
        }

        if (m_uboShadowMatricesConstant[i]) {
            glDeleteBuffers(1, &m_uboShadowMatricesConstant[i]);
            m_uboShadowMatricesConstant[i] = 0;
        }
        if (m_instanceTransformBuffers[i]) {
            glDeleteBuffers(1, &m_instanceTransformBuffers[i]);
            m_instanceTransformBuffers[i] = 0;
        }
    }

    if (m_SkyBoxDrawBatchContext.vao) {
        glDeleteVertexArrays(1, &m_SkyBoxDrawBatchContext.vao);
        m_SkyBoxDrawBatchContext.vao = 0;
    }

    for (auto& buf : m_Buffers) {
        glDeleteBuffers(1, &buf);
    }

    m_Buffers.clear();

    GraphicsManager::EndScene();
}

void OpenGLGraphicsManagerCommonBase::BeginFrame(Frame& frame) {
    GraphicsManager::BeginFrame(frame);

    if (frame.instanceTransformData.empty() ||
        frame.instanceTransformRanges.size() != frame.batchContexts.size() ||
        frame.frameIndex < 0 ||
        frame.frameIndex >= GfxConfiguration::kMaxInFlightFrameCount) {
        throw std::logic_error("Invalid OpenGL instance transform frame data");
    }
    if (frame.instanceTransformData.size() >
        static_cast<size_t>((std::numeric_limits<GLsizeiptr>::max)()) /
            sizeof(frame.instanceTransformData.front())) {
        throw std::overflow_error("OpenGL instance transform stream is too large");
    }
    auto& instanceBuffer = m_instanceTransformBuffers[frame.frameIndex];
    if (!instanceBuffer) glGenBuffers(1, &instanceBuffer);
    if (!instanceBuffer) {
        throw std::runtime_error("OpenGL instance transform buffer allocation failed");
    }
    glBindBuffer(GL_ARRAY_BUFFER, instanceBuffer);
    glBufferData(GL_ARRAY_BUFFER,
                 static_cast<GLsizeiptr>(frame.instanceTransformData.size() *
                                         sizeof(frame.instanceTransformData.front())),
                 frame.instanceTransformData.data(), GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    for (const auto& context : frame.batchContexts) {
        if (!context->skinnedVertices) continue;
        const auto& batch = dynamic_cast<const OpenGLDrawBatchContext&>(*context);
        const auto& attributes = context->skinnedVertices->attributes;
        for (size_t i = 0; i < batch.skinnedBuffers.size(); ++i) {
            if (!batch.skinnedBuffers[i]) continue;
            glBindBuffer(GL_ARRAY_BUFFER, batch.skinnedBuffers[i]);
            glBufferSubData(GL_ARRAY_BUFFER, 0,
                            attributes[i].size() * sizeof(float), attributes[i].data());
        }
    }

    SetPerFrameConstants(frame.frameContext);
    SetLightInfo(frame.lightInfo);
}

void OpenGLGraphicsManagerCommonBase::EndFrame(Frame& frame) {
    m_nFrameIndex =
        ((m_nFrameIndex + 1) % GfxConfiguration::kMaxInFlightFrameCount);

    GraphicsManager::EndFrame(frame);
}

void OpenGLGraphicsManagerCommonBase::SetPipelineState(
    const std::shared_ptr<PipelineState>& pipelineState, const Frame& frame) {
    const std::shared_ptr<const OpenGLPipelineState> pPipelineState =
        dynamic_pointer_cast<const OpenGLPipelineState>(pipelineState);
    m_CurrentShader = pPipelineState->shaderProgram;

    // Set the color shader as the current shader program and set the matrices
    // that it will use for rendering.
    glUseProgram(m_CurrentShader);

    // Mirror the D3D12 blend state (every pipeline blend descriptor is
    // disabled there). ImGui enables GL_BLEND during its pass and can leak
    // it into the next scene draw, which makes alpha-cutout leaves blend
    // into the framebuffer instead of writing solid fragments.
    glDisable(GL_BLEND);

    // Alpha-to-coverage (roadmap step 2) for PBR cutout leaves; a no-op
    // without a multisampled framebuffer.
    if (pipelineState->sampleCount > 1 &&
        pipelineState->pipelineStateName == "PBR") {
        glEnable(GL_SAMPLE_ALPHA_TO_COVERAGE);
    } else {
        glDisable(GL_SAMPLE_ALPHA_TO_COVERAGE);
    }

    switch (pipelineState->depthTestMode) {
        case DEPTH_TEST_MODE::NONE:
            glDisable(GL_DEPTH_TEST);
            break;
        case DEPTH_TEST_MODE::LARGE:
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(GL_GREATER);
            break;
        case DEPTH_TEST_MODE::LARGE_EQUAL:
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(GL_GEQUAL);
            break;
        case DEPTH_TEST_MODE::LESS:
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(GL_LESS);
            break;
        case DEPTH_TEST_MODE::LESS_EQUAL:
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(GL_LEQUAL);
            break;
        case DEPTH_TEST_MODE::EQUAL:
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(GL_EQUAL);
            break;
        case DEPTH_TEST_MODE::NOT_EQUAL:
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(GL_NOTEQUAL);
            break;
        case DEPTH_TEST_MODE::NEVER:
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(GL_NEVER);
            break;
        case DEPTH_TEST_MODE::ALWAYS:
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(GL_ALWAYS);
            break;
        default:
            assert(0);
    }

    if (pipelineState->bDepthWrite) {
        glDepthMask(GL_TRUE);
    } else {
        glDepthMask(GL_FALSE);
    }

    switch (pipelineState->cullFaceMode) {
        case CULL_FACE_MODE::NONE:
            glDisable(GL_CULL_FACE);
            break;
        case CULL_FACE_MODE::FRONT:
            glEnable(GL_CULL_FACE);
            glCullFace(GL_FRONT);
            break;
        case CULL_FACE_MODE::BACK:
            glEnable(GL_CULL_FACE);
            glCullFace(GL_BACK);
            break;
        default:
            assert(0);
    }

    // Prepare & Bind per frame constant buffer
    uint32_t blockIndex =
        glGetUniformBlockIndex(m_CurrentShader, "PerFrameConstants");

    if (blockIndex != GL_INVALID_INDEX) {
        int32_t blockSize;

        glGetActiveUniformBlockiv(m_CurrentShader, blockIndex,
                                  GL_UNIFORM_BLOCK_DATA_SIZE, &blockSize);

        assert(blockSize >= sizeof(PerFrameConstants));

        glUniformBlockBinding(m_CurrentShader, blockIndex, 10);
        glBindBufferBase(GL_UNIFORM_BUFFER, 10,
                         m_uboDrawFrameConstant[frame.frameIndex]);
    }

    // Prepare per batch constant buffer binding point
    blockIndex = glGetUniformBlockIndex(m_CurrentShader, "PerBatchConstants");

    if (blockIndex != GL_INVALID_INDEX) {
        int32_t blockSize;

        glGetActiveUniformBlockiv(m_CurrentShader, blockIndex,
                                  GL_UNIFORM_BLOCK_DATA_SIZE, &blockSize);

        assert(blockSize >= sizeof(PerBatchConstants));

        glUniformBlockBinding(m_CurrentShader, blockIndex, 11);
        glBindBufferBase(GL_UNIFORM_BUFFER, 11,
                         m_uboDrawBatchConstant[frame.frameIndex]);
    }

    // Prepare & Bind light info
    blockIndex = glGetUniformBlockIndex(m_CurrentShader, "LightInfo");

    if (blockIndex != GL_INVALID_INDEX) {
        int32_t blockSize;

        glGetActiveUniformBlockiv(m_CurrentShader, blockIndex,
                                  GL_UNIFORM_BLOCK_DATA_SIZE, &blockSize);

        assert(blockSize >= sizeof(LightInfo));

        glUniformBlockBinding(m_CurrentShader, blockIndex, 12);
        glBindBufferBase(GL_UNIFORM_BUFFER, 12,
                         m_uboLightInfo[frame.frameIndex]);
    }

    if (pPipelineState->flag == PIPELINE_FLAG::SHADOW) {
        uint32_t blockIndex =
            glGetUniformBlockIndex(m_CurrentShader, "ShadowMapConstants");
        assert(blockIndex != GL_INVALID_INDEX);

        int32_t blockSize;

        glGetActiveUniformBlockiv(m_CurrentShader, blockIndex,
                                  GL_UNIFORM_BLOCK_DATA_SIZE, &blockSize);

        assert(blockSize >= sizeof(ShadowMapConstants));

        glUniformBlockBinding(m_CurrentShader, blockIndex, 13);
        glBindBufferBase(GL_UNIFORM_BUFFER, 13,
                         m_uboShadowMatricesConstant[frame.frameIndex]);
    }

    // Set common textures
    // Bind LUT table
    auto texture_id = frame.brdfLUT.handler;
    setShaderParameter("SPIRV_Cross_CombinedbrdfLUTsamp0", 6);
    glActiveTexture(GL_TEXTURE6);
    glBindTexture(GL_TEXTURE_2D, (GLuint)texture_id);

    // Set Sky Box
    setShaderParameter("SPIRV_Cross_Combinedskyboxsamp0", 10);
    glActiveTexture(GL_TEXTURE10);
    GLenum target;
#if defined(OS_WEBASSEMBLY)
    target = GL_TEXTURE_2D_ARRAY;
#else
    target = GL_TEXTURE_CUBE_MAP_ARRAY;
#endif
    texture_id = frame.skybox.handler;
    glBindTexture(target, (GLuint)texture_id);

    // Interior cubemaps (independent of the exterior skybox).
    setShaderParameter("SPIRV_Cross_CombinedinteriorCubemapsamp0", 11);
    glActiveTexture(GL_TEXTURE11);
    texture_id = frame.interiorCubemaps.handler;
    glBindTexture(target, (GLuint)texture_id);
}

void OpenGLGraphicsManagerCommonBase::SetPerFrameConstants(
    const DrawFrameContext& context) {
    if (!m_uboDrawFrameConstant[m_nFrameIndex]) {
        glGenBuffers(1, &m_uboDrawFrameConstant[m_nFrameIndex]);
    }

    glBindBuffer(GL_UNIFORM_BUFFER, m_uboDrawFrameConstant[m_nFrameIndex]);

    std::array<std::byte, kSizePerFrameConstantBuffer> constants{};
    std::memcpy(constants.data(),
                static_cast<const PerFrameConstants*>(&context),
                sizeof(PerFrameConstants));

    glBufferData(GL_UNIFORM_BUFFER, constants.size(), constants.data(),
                 GL_DYNAMIC_DRAW);

    glBindBuffer(GL_UNIFORM_BUFFER, 0);
}

void OpenGLGraphicsManagerCommonBase::SetLightInfo(const LightInfo& lightInfo) {
    if (!m_uboLightInfo[m_nFrameIndex]) {
        glGenBuffers(1, &m_uboLightInfo[m_nFrameIndex]);
    }

    glBindBuffer(GL_UNIFORM_BUFFER, m_uboLightInfo[m_nFrameIndex]);

    glBufferData(GL_UNIFORM_BUFFER, kSizeLightInfo, &lightInfo,
                 GL_DYNAMIC_DRAW);

    glBindBuffer(GL_UNIFORM_BUFFER, 0);
}

void OpenGLGraphicsManagerCommonBase::SetPerBatchConstants(
    const DrawBatchContext& context) {
    if (!m_uboDrawBatchConstant[m_nFrameIndex]) {
        glGenBuffers(1, &m_uboDrawBatchConstant[m_nFrameIndex]);
    }

    glBindBuffer(GL_UNIFORM_BUFFER, m_uboDrawBatchConstant[m_nFrameIndex]);

    const auto& constant = static_cast<const PerBatchConstants&>(context);
    std::array<std::byte, kSizePerBatchConstantBuffer> constants{};
    std::memcpy(constants.data(), &constant, sizeof(PerBatchConstants));

    glBufferData(GL_UNIFORM_BUFFER, constants.size(), constants.data(),
                 GL_DYNAMIC_DRAW);

    glBindBuffer(GL_UNIFORM_BUFFER, 0);
}

void OpenGLGraphicsManagerCommonBase::DrawBatch(const Frame& frame) {
    for (size_t batchIndex = 0; batchIndex < frame.batchContexts.size();
         ++batchIndex) {
        const auto& pDbc = frame.batchContexts[batchIndex];
        if (!pDbc->node->Visible()) continue;
        if (pDbc->meshLOD != SelectDrawBatchMeshLOD(frame, *pDbc)) continue;
        const auto& instanceRange = frame.instanceTransformRanges.at(batchIndex);
        if (!instanceRange.count) continue;
        SetPerBatchConstants(*pDbc);

        const auto& dbc = dynamic_cast<const OpenGLDrawBatchContext&>(*pDbc);
        if (instanceRange.offset > frame.instanceTransformData.size() ||
            instanceRange.count >
                frame.instanceTransformData.size() - instanceRange.offset ||
            instanceRange.count >
                static_cast<uint32_t>((std::numeric_limits<GLsizei>::max)())) {
            throw std::logic_error("Invalid OpenGL draw batch instance range");
        }

        // Bind textures
        setShaderParameter("SPIRV_Cross_CombineddiffuseMapsamp0", 0);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, dbc.material.diffuseMap.handler);

        setShaderParameter("SPIRV_Cross_CombinednormalMapsamp0", 1);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, dbc.material.normalMap.handler);

        setShaderParameter("SPIRV_Cross_CombinedmetallicMapsamp0", 2);
        glActiveTexture(GL_TEXTURE2);
        glBindTexture(GL_TEXTURE_2D, dbc.material.metallicMap.handler);

        setShaderParameter("SPIRV_Cross_CombinedroughnessMapsamp0", 3);
        glActiveTexture(GL_TEXTURE3);
        glBindTexture(GL_TEXTURE_2D, dbc.material.roughnessMap.handler);

        setShaderParameter("SPIRV_Cross_CombinedaoMapsamp0", 4);
        glActiveTexture(GL_TEXTURE4);
        glBindTexture(GL_TEXTURE_2D, dbc.material.aoMap.handler);

        setShaderParameter("SPIRV_Cross_CombinedheightMapsamp0", 5);
        glActiveTexture(GL_TEXTURE5);
        glBindTexture(GL_TEXTURE_2D, dbc.material.heightMap.handler);

        glBindVertexArray(dbc.vao);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, dbc.indexBuffer);
        glBindBuffer(GL_ARRAY_BUFFER,
                     m_instanceTransformBuffers[frame.frameIndex]);
        const auto baseOffset =
            static_cast<size_t>(instanceRange.offset) *
            sizeof(frame.instanceTransformData.front());
        for (GLuint row = 0; row < 4; ++row) {
            const auto attribute = 4 + row;
            const auto byteOffset = baseOffset + row * 4 * sizeof(float);
            glEnableVertexAttribArray(attribute);
            glVertexAttribPointer(
                attribute, 4, GL_FLOAT, GL_FALSE,
                static_cast<GLsizei>(sizeof(frame.instanceTransformData.front())),
                reinterpret_cast<const void*>(byteOffset));
            glVertexAttribDivisor(attribute, 1);
        }

        glDrawElementsInstanced(dbc.mode, dbc.count, dbc.type, nullptr,
                                static_cast<GLsizei>(instanceRange.count));
    }

    glBindVertexArray(0);
}

void OpenGLGraphicsManagerCommonBase::GenerateCubemapArray(
    TextureCubeArray& texture_array) {
    // Depth texture. Slower than a depth buffer, but you can sample it later in
    // your shader
    uint32_t shadowMap;
    GLenum format, internal_format, type; 
    getOpenGLTextureFormat(texture_array.pixel_format, format, internal_format, type);

    glGenTextures(1, &shadowMap);
    glBindTexture(GL_TEXTURE_CUBE_MAP_ARRAY, shadowMap);
    glTexParameteri(GL_TEXTURE_CUBE_MAP_ARRAY, GL_TEXTURE_MAG_FILTER,
                    GL_NEAREST);
    glTexParameteri(GL_TEXTURE_CUBE_MAP_ARRAY, GL_TEXTURE_MIN_FILTER,
                    GL_NEAREST);
    glTexParameteri(GL_TEXTURE_CUBE_MAP_ARRAY, GL_TEXTURE_WRAP_S,
                    GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_CUBE_MAP_ARRAY, GL_TEXTURE_WRAP_T,
                    GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_CUBE_MAP_ARRAY, GL_TEXTURE_WRAP_R,
                    GL_CLAMP_TO_EDGE);
    glTexStorage3D(GL_TEXTURE_CUBE_MAP_ARRAY, 1, internal_format,
                   texture_array.width, texture_array.height,
                   texture_array.size * 6);

    glBindTexture(GL_TEXTURE_CUBE_MAP_ARRAY, 0);

    texture_array.handler = static_cast<TextureHandler>(shadowMap);
    texture_array.format = static_cast<TextureFormat>(internal_format);
    m_Textures.push_back(texture_array);
}

void OpenGLGraphicsManagerCommonBase::GenerateTextureArray(
    Texture2DArray& texture_array) {
    // Depth texture. Slower than a depth buffer, but you can sample it later in
    // your shader
    uint32_t shadowMap;
    GLenum format, internal_format, type; 
    getOpenGLTextureFormat(texture_array.pixel_format, format, internal_format, type);

    glGenTextures(1, &shadowMap);
    glBindTexture(GL_TEXTURE_2D_ARRAY, shadowMap);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, internal_format,
                   texture_array.width, texture_array.height,
                   texture_array.size);

    glBindTexture(GL_TEXTURE_2D_ARRAY, 0);

    texture_array.handler = static_cast<TextureHandler>(shadowMap);
    texture_array.format = static_cast<TextureFormat>(internal_format);
    m_Textures.push_back(texture_array);
}

void OpenGLGraphicsManagerCommonBase::BeginShadowMap(
    const int32_t light_index, const TextureBase* pShadowmap,
    const int32_t layer_index, const Frame& frame) {
    // The framebuffer, which regroups 0, 1, or more textures, and 0 or 1 depth
    // buffer.
    glGenFramebuffers(1, &m_ShadowmapFramebuffer);

    glBindFramebuffer(GL_FRAMEBUFFER, m_ShadowmapFramebuffer);

    if (frame.lightInfo.lights[light_index].lightType == LightType::Omni) {
#if defined(OS_WEBASSEMBLY)
        glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                                  (uint32_t)pShadowmap->handler, 0,
                                  layer_index);
#else
        glFramebufferTexture(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                             (uint32_t)pShadowmap->handler, 0);
#endif
    } else {
        // we only bind the single layer to FBO
        glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                                  (uint32_t)pShadowmap->handler, 0,
                                  layer_index);
    }

    // Always check that our framebuffer is ok
    auto status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (status != GL_FRAMEBUFFER_COMPLETE) {
        assert(0);
    }

    glViewport(0, 0, pShadowmap->width, pShadowmap->height);

    glDrawBuffers(0, nullptr);  // No color buffer is drawn to.

    glDepthMask(GL_TRUE);

    // make sure omni light shadowmap arrays get cleared only
    // once, because glClear will clear all cubemaps in the array
    if (frame.lightInfo.lights[light_index].lightType != LightType::Omni ||
        layer_index == 0) {
        glClear(GL_DEPTH_BUFFER_BIT);
    }

    float nearClipDistance = 1.0f;
    float farClipDistance = POINT_SHADOW_FAR_PLANE;
    ShadowMapConstants constants{};

    constants.light_index = light_index;
    constants.shadowmap_layer_index = static_cast<float>(layer_index);
    constants.near_plane = nearClipDistance;
    constants.far_plane = farClipDistance;
    const auto& light = frame.lightInfo.lights[light_index];
    if (light.lightType == LightType::Omni) {
        const Vector3f position{light.lightPosition[0], light.lightPosition[1],
                                light.lightPosition[2]};
        BuildPointShadowMatrices(constants.shadowMatrices, position,
                                  light.lightProjectionMatrix);
    }

    if (!m_uboShadowMatricesConstant[frame.frameIndex]) {
        glGenBuffers(1, &m_uboShadowMatricesConstant[frame.frameIndex]);
    }

    glBindBuffer(GL_UNIFORM_BUFFER,
                 m_uboShadowMatricesConstant[frame.frameIndex]);

    glBufferData(GL_UNIFORM_BUFFER, sizeof(constants), &constants,
                 GL_DYNAMIC_DRAW);
    glBindBuffer(GL_UNIFORM_BUFFER, 0);
}

void OpenGLGraphicsManagerCommonBase::EndShadowMap(
    const TextureBase* pShadowmap, int32_t layer_index, const Frame&) {
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glDeleteFramebuffers(1, &m_ShadowmapFramebuffer);

    glViewport(0, 0, m_canvasWidth, m_canvasHeight);
}

void OpenGLGraphicsManagerCommonBase::SetShadowMaps(const Frame& frame) {
    const float color[] = {1.0f, 1.0f, 1.0f, 1.0f};
    setShaderParameter("SPIRV_Cross_CombinedshadowMapsamp0", 7);
    glActiveTexture(GL_TEXTURE7);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    glTexParameterfv(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_BORDER_COLOR, color);
    auto texture_id = frame.frameContext.shadowMap.handler;
    glBindTexture(GL_TEXTURE_2D_ARRAY, (GLuint)texture_id);

    setShaderParameter("SPIRV_Cross_CombinedglobalShadowMapsamp0", 8);
    glActiveTexture(GL_TEXTURE8);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    glTexParameterfv(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_BORDER_COLOR, color);
    texture_id = frame.frameContext.globalShadowMap.handler;
    glBindTexture(GL_TEXTURE_2D_ARRAY, (GLuint)texture_id);

    setShaderParameter("SPIRV_Cross_CombinedcubeShadowMapsamp0", 9);
    glActiveTexture(GL_TEXTURE9);
    GLenum target;
#if defined(OS_WEBASSEMBLY)
    target = GL_TEXTURE_2D_ARRAY;
#else
    target = GL_TEXTURE_CUBE_MAP_ARRAY;
#endif
    glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    texture_id = frame.frameContext.cubeShadowMap.handler;
    glBindTexture(target, (GLuint)texture_id);
}

void OpenGLGraphicsManagerCommonBase::ReleaseTexture(TextureBase& texture) {
    auto id = (uint32_t)texture.handler;
    glDeleteTextures(1, &id);
}

void OpenGLGraphicsManagerCommonBase::DrawSkyBox(
    [[maybe_unused]] const Frame& frame) {
    glBindVertexArray(m_SkyBoxDrawBatchContext.vao);

    glDrawElements(m_SkyBoxDrawBatchContext.mode,
                   m_SkyBoxDrawBatchContext.count,
                   m_SkyBoxDrawBatchContext.type, nullptr);

    glBindVertexArray(0);
}

void OpenGLGraphicsManagerCommonBase::GenerateTexture(Texture2D& texture) {
    // Depth texture. Slower than a depth buffer, but you can sample it later in
    // your shader
    uint32_t texture_id;
    GLenum format, internal_format, type; 
    getOpenGLTextureFormat(texture.pixel_format, format, internal_format, type);

    glGenTextures(1, &texture_id);
    if (texture.samples > 1) {
        glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, texture_id);
        glTexStorage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, texture.samples, internal_format, texture.width, texture.height, GL_TRUE);
        glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, 0);
    } else {
        glBindTexture(GL_TEXTURE_2D, texture_id);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexStorage2D(GL_TEXTURE_2D, 1, internal_format, texture.width, texture.height);
        glBindTexture(GL_TEXTURE_2D, 0);
    }

    texture.handler = static_cast<TextureHandler>(texture_id);
    texture.format = static_cast<TextureHandler>(internal_format);
}

void OpenGLGraphicsManagerCommonBase::GenerateTextureForWrite(
    Texture2D& texture) {
    uint32_t tex_output;
    GLenum format, internal_format, type; 
    getOpenGLTextureFormat(texture.pixel_format, format, internal_format, type);

    glGenTextures(1, &tex_output);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex_output);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexImage2D(GL_TEXTURE_2D, 0, internal_format, texture.width, texture.height, 0,
                 GL_RG, GL_FLOAT, nullptr);
    glBindTexture(GL_TEXTURE_2D, 0);

    texture.handler = static_cast<TextureHandler>(tex_output);
    m_Textures.push_back(texture);
}

void OpenGLGraphicsManagerCommonBase::BindTextureForWrite(
    Texture2D& texture, const uint32_t slot_index) {
#if !defined(OS_WEBASSEMBLY)
    // Bind it as Write-only Texture
    if (GLAD_GL_ARB_compute_shader) {
        glBindImageTexture(0, texture.handler, 0, GL_FALSE, 0, GL_WRITE_ONLY,
                           GL_RG32F);
    }
#endif
}

void OpenGLGraphicsManagerCommonBase::Dispatch(const uint32_t width,
                                               const uint32_t height,
                                               const uint32_t depth) {
#if !defined(OS_WEBASSEMBLY)
    if (GLAD_GL_ARB_compute_shader) {
        glDispatchCompute((GLuint)width, (GLuint)height, (GLuint)depth);
        // make sure writing to image has finished before read
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
    }

    glBindImageTexture(0, 0, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RG32F);
#endif
}

void OpenGLGraphicsManagerCommonBase::DrawFullScreenQuad() {
    GLfloat vertices[] = {-1.0f, 1.0f, 0.0f, -1.0f, -1.0f, 0.0f,
                          1.0f,  1.0f, 0.0f, 1.0f,  -1.0f, 0.0f};

    GLfloat uv[] = {0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.0f};

    uint32_t vao;
    glGenVertexArrays(1, &vao);

    // Bind the vertex array object to store all the buffers and vertex
    // attributes we create here.
    glBindVertexArray(vao);

    uint32_t buffer_id[2];

    // Generate an ID for the vertex buffer.
    glGenBuffers(2, buffer_id);

    // Bind the vertex buffer and load the vertex (position) data into the
    // vertex buffer.
    glBindBuffer(GL_ARRAY_BUFFER, buffer_id[0]);
    glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);

    glEnableVertexAttribArray(0);

    glVertexAttribPointer(0, 3, GL_FLOAT, false, 0, nullptr);

    // Bind the vertex buffer and load the vertex (uv) data into the vertex
    // buffer.
    glBindBuffer(GL_ARRAY_BUFFER, buffer_id[1]);
    glBufferData(GL_ARRAY_BUFFER, sizeof(uv), uv, GL_STATIC_DRAW);

    glEnableVertexAttribArray(1);

    glVertexAttribPointer(1, 2, GL_FLOAT, false, 0, nullptr);

    glDrawArrays(GL_TRIANGLE_STRIP, 0x00, 4);

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(2, buffer_id);
}

void OpenGLGraphicsManagerCommonBase::getOpenGLTextureFormat(const Image& img,
                                                   uint32_t& format,
                                                   uint32_t& internal_format,
                                                   uint32_t& type) {
    if (img.compressed) {
        getOpenGLTextureFormat(img.compress_format, format,
                                         internal_format, type);
    } else {
        getOpenGLTextureFormat(img.pixel_format, format, internal_format, type);
    }
}

void OpenGLGraphicsManagerCommonBase::MSAAResolve(std::optional<std::reference_wrapper<Texture2D>> target, Texture2D& source) {
    assert(source.samples > 1);
    if (target) {
        assert(target->get().samples == 1);
    }

    GLuint fbos[2];
    glGenFramebuffers(2, fbos);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbos[0]);
    glFramebufferTexture(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                        (GLuint)source.handler, 0);

    if (target) {
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbos[1]);
        glFramebufferTexture(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                            (GLuint)target->get().handler, 0);
        glBlitFramebuffer(0, 0, source.width, source.height, 0, 0, target->get().width, target->get().height, GL_COLOR_BUFFER_BIT, GL_NEAREST);   
    } else {
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
        glBlitFramebuffer(0, 0, source.width, source.height, 0, 0, m_canvasWidth, m_canvasHeight, GL_COLOR_BUFFER_BIT, GL_NEAREST);   
    }

    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glDeleteFramebuffers(2, fbos);
}