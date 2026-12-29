#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>

#include "BaseSceneObject.hpp"
#include "ParameterValueMap.hpp"
#include "SceneObjectTexture.hpp"
#include "SceneObjectTypeDef.hpp"
#include "geommath.hpp"

namespace My {
class SceneObjectMaterial : public BaseSceneObject {
   protected:
    std::string m_Name;
    Color m_BaseColor;
    Parameter m_Metallic;
    Parameter m_Roughness;
    Normal m_Normal;
    Color m_Specular;
    Parameter m_SpecularPower;
    Parameter m_AmbientOcclusion;
    Color m_Opacity;
    Color m_Transparency;
    Color m_Emission;
    Parameter m_Height;
    // Bit 0: interior PBR IBL; bit 1: window/glass interior cubemap view.
    uint32_t m_InteriorCubemapMode{0};
    std::string m_InteriorCubemapName;
    int32_t m_InteriorCubemapSlice{-1};
    float m_InteriorCubemapIntensity{1.0f};

   public:
    SceneObjectMaterial()
        : BaseSceneObject(SceneObjectType::kSceneObjectTypeMaterial) {}
    explicit SceneObjectMaterial(const char* name) : SceneObjectMaterial() {
        m_Name = name;
    }
    explicit SceneObjectMaterial(const std::string& name)
        : SceneObjectMaterial() {
        m_Name = name;
    }
    explicit SceneObjectMaterial(std::string&& name) : SceneObjectMaterial() {
        m_Name = std::move(name);
    }

    [[nodiscard]] const std::string& GetName() const { return m_Name; }
    [[nodiscard]] const Color& GetBaseColor() const { return m_BaseColor; }
    [[nodiscard]] const Color& GetSpecularColor() const { return m_Specular; }
    [[nodiscard]] const Parameter& GetSpecularPower() const {
        return m_SpecularPower;
    }
    [[nodiscard]] const Parameter& GetMetallic() const { return m_Metallic; }
    [[nodiscard]] const Parameter& GetRoughness() const { return m_Roughness; }
    [[nodiscard]] const Parameter& GetAO() const { return m_AmbientOcclusion; }
    [[nodiscard]] const Parameter& GetHeight() const { return m_Height; }
    [[nodiscard]] const Normal& GetNormal() const { return m_Normal; }
    [[nodiscard]] uint32_t GetInteriorCubemapMode() const {
        return m_InteriorCubemapMode;
    }
    [[nodiscard]] const std::string& GetInteriorCubemapName() const {
        return m_InteriorCubemapName;
    }
    [[nodiscard]] int32_t GetInteriorCubemapSlice() const {
        return m_InteriorCubemapSlice;
    }
    [[nodiscard]] float GetInteriorCubemapIntensity() const {
        return m_InteriorCubemapIntensity;
    }
    void SetInteriorCubemapMode(uint32_t mode) { m_InteriorCubemapMode = mode; }
    void SetInteriorCubemapName(const std::string& name) {
        m_InteriorCubemapName = name;
        m_InteriorCubemapSlice = -1;
    }
    void SetInteriorCubemapSlice(int32_t slice) {
        m_InteriorCubemapSlice = slice;
    }
    void SetInteriorCubemapIntensity(float intensity) {
        m_InteriorCubemapIntensity = intensity;
    }
    std::array<std::shared_ptr<SceneObjectTexture>, 11> GetTextures() const {
        return {m_BaseColor.ValueMap, m_Specular.ValueMap,
                m_SpecularPower.ValueMap, m_Emission.ValueMap,
                m_Opacity.ValueMap, m_Transparency.ValueMap, m_Normal.ValueMap,
                m_Metallic.ValueMap, m_Roughness.ValueMap,
                m_AmbientOcclusion.ValueMap, m_Height.ValueMap};
    }
    void SetName(const std::string& name) { m_Name = name; }
    void SetName(std::string&& name) { m_Name = std::move(name); }
    void SetColor(const std::string& attrib, const Vector4f& color) {
        if (attrib == "diffuse") {
            m_BaseColor = Color(color);
        }

        else if (attrib == "specular") {
            m_Specular = Color(color);
        }

        else if (attrib == "emission") {
            m_Emission = Color(color);
        }

        else if (attrib == "opacity") {
            m_Opacity = Color(color);
        }

        else if (attrib == "transparency") {
            m_Transparency = Color(color);
        }
    }

    void SetParam(const std::string& attrib, const float param) {
        if (attrib == "metallic") {
            m_Metallic = Parameter(param);
        }

        else if (attrib == "roughness") {
            m_Roughness = Parameter(param);
        }

        else if (attrib == "specular_power") {
            m_SpecularPower = Parameter(param);
        }

        else if (attrib == "ao") {
            m_AmbientOcclusion = Parameter(param);
        }

        else if (attrib == "height") {
            m_Height = Parameter(param);
        }

        else if (attrib == "interior_cubemap_mode") {
            const float clamped = param > 0.0f ? param : 0.0f;
            m_InteriorCubemapMode = static_cast<uint32_t>(clamped + 0.5f);
        }

        else if (attrib == "interior_cubemap_intensity") {
            if (std::isfinite(param) && param >= 0.0f) {
                m_InteriorCubemapIntensity = param;
            }
        }
    }

    void SetTexture(const std::string& attrib, const std::string& textureName) {
        if (attrib == "interior_cubemap") {
            m_InteriorCubemapName = textureName;
            m_InteriorCubemapSlice = -1;
        }

        else if (attrib == "diffuse") {
            m_BaseColor = std::make_shared<SceneObjectTexture>(textureName);
        }

        else if (attrib == "specular") {
            m_Specular = std::make_shared<SceneObjectTexture>(textureName);
        }

        else if (attrib == "specular_power") {
            m_SpecularPower = std::make_shared<SceneObjectTexture>(textureName);
        }

        else if (attrib == "emission") {
            m_Emission = std::make_shared<SceneObjectTexture>(textureName);
        }

        else if (attrib == "opacity") {
            m_Opacity = std::make_shared<SceneObjectTexture>(textureName);
        }

        else if (attrib == "transparency") {
            m_Transparency = std::make_shared<SceneObjectTexture>(textureName);
        }

        else if (attrib == "normal") {
            m_Normal = std::make_shared<SceneObjectTexture>(textureName);
        }

        else if (attrib == "metallic") {
            m_Metallic = std::make_shared<SceneObjectTexture>(textureName);
        }

        else if (attrib == "roughness") {
            m_Roughness = std::make_shared<SceneObjectTexture>(textureName);
        }

        else if (attrib == "ao") {
            m_AmbientOcclusion =
                std::make_shared<SceneObjectTexture>(textureName);
        }

        else if (attrib == "height") {
            m_Height = std::make_shared<SceneObjectTexture>(textureName);
        }
    }

    void SetTexture(const std::string& attrib,
                    const std::shared_ptr<SceneObjectTexture>& texture) {
        if (attrib == "interior_cubemap") {
            m_InteriorCubemapName = texture ? texture->GetName() : std::string();
            m_InteriorCubemapSlice = -1;
        }

        else if (attrib == "diffuse") {
            m_BaseColor = texture;
        }

        else if (attrib == "specular") {
            m_Specular = texture;
        }

        else if (attrib == "specular_power") {
            m_SpecularPower = texture;
        }

        else if (attrib == "emission") {
            m_Emission = texture;
        }

        else if (attrib == "opacity") {
            m_Opacity = texture;
        }

        else if (attrib == "transparency") {
            m_Transparency = texture;
        }

        else if (attrib == "normal") {
            m_Normal = texture;
        }

        else if (attrib == "metallic") {
            m_Metallic = texture;
        }

        else if (attrib == "roughness") {
            m_Roughness = texture;
        }

        else if (attrib == "ao") {
            m_AmbientOcclusion = texture;
        }

        else if (attrib == "height") {
            m_Height = texture;
        }
    }

    friend std::ostream& operator<<(std::ostream& out,
                                    const SceneObjectMaterial& obj);
};
}  // namespace My