#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "Image.hpp"
#include "SceneObjectMaterial.hpp"

namespace My {
// Solid 1x1 RGBA stand-ins for material channels whose ValueMap is absent.
// Color-only materials (for example the procedural vegetation scenes) must
// still shade with their authored parameter values instead of sampling an
// unbound texture. The channel packing mirrors the Vulkan backend, which the
// shared PBR shader expects: metallicMap.r/g/b carry metallic, roughness and
// ambient occlusion.
struct MaterialSolidPixels {
    std::array<uint8_t, 4> diffuse{};
    std::array<uint8_t, 4> normal{128, 128, 255, 255};
    std::array<uint8_t, 4> metallic{};
    std::array<uint8_t, 4> roughness{};
    std::array<uint8_t, 4> ao{};
    std::array<uint8_t, 4> height{};
};

inline uint8_t MaterialChannel(float value) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument("Non-finite material parameter");
    }
    return static_cast<uint8_t>(std::clamp(value, 0.0f, 1.0f) * 255.0f + 0.5f);
}

inline MaterialSolidPixels GetMaterialSolidPixels(
    const SceneObjectMaterial& material) {
    const auto& base = material.GetBaseColor().Value;
    MaterialSolidPixels pixels;
    pixels.diffuse = {MaterialChannel(base[0]), MaterialChannel(base[1]),
                      MaterialChannel(base[2]), MaterialChannel(base[3])};
    const auto metallic = MaterialChannel(material.GetMetallic().Value);
    const auto roughness = MaterialChannel(material.GetRoughness().Value);
    // An unauthored AO parameter means "no occlusion", not "fully occluded";
    // zero would zero the ambient term for every color-only material.
    const auto aoValue = MaterialChannel(material.GetAO().Value);
    const auto ao = aoValue > 0 ? aoValue : uint8_t{255};
    pixels.metallic = {metallic, roughness, ao, 255};
    pixels.roughness = {roughness, 0, 0, 255};
    pixels.ao = {ao, 0, 0, 255};
    pixels.height = {MaterialChannel(material.GetHeight().Value), 0, 0, 255};
    return pixels;
}

inline Image MakeSolidImage(const std::array<uint8_t, 4>& pixel) {
    Image image;
    image.Width = image.Height = 1;
    image.bitcount = 32;
    image.bitdepth = 8;
    image.pitch = image.data_size = 4;
    image.pixel_format = PIXEL_FORMAT::RGBA8;
    image.data = new uint8_t[4];
    std::memcpy(image.data, pixel.data(), 4);
    return image;
}
}  // namespace My
