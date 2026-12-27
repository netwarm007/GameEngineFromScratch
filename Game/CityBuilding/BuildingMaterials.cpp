#include "BuildingMaterials.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <ranges>
#include <string_view>

#include "PNG.hpp"

using namespace My;

namespace {
uint8_t ToChannel(float value) {
    return static_cast<uint8_t>(std::lround(255 * std::clamp(value, 0.f, 1.f)));
}

Image ReadMap(const std::filesystem::path& path, uint32_t maxDimension = 512,
              std::streamoff maxBytes = 1024 * 1024) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto size = file.tellg();
    if (size < 24 || size > maxBytes) return {};
    Buffer buffer(static_cast<size_t>(size));
    auto* data = buffer.GetData();
    if (!file.seekg(0).read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(size))) return {};
    const auto dimension = [data](size_t i) {
        return (uint32_t{data[i]} << 24) | (uint32_t{data[i + 1]} << 16) |
               (uint32_t{data[i + 2]} << 8) | data[i + 3];
    };
    if (dimension(16) > maxDimension || dimension(20) > maxDimension) return {};
    auto image = PngParser().Parse(buffer);
    if (image.pixel_format != PIXEL_FORMAT::RGBA8) return {};
    return image;
}

Image Swatch(const std::array<uint8_t, 4>& rgba) {
    Image image;
    image.Width = image.Height = 1;
    image.bitcount = 32;
    image.bitdepth = 8;
    image.pitch = image.data_size = rgba.size();
    image.pixel_format = PIXEL_FORMAT::RGBA8;
    image.data = new uint8_t[rgba.size()];
    std::ranges::copy(rgba, image.data);
    image.mipmaps.emplace_back(1, 1, image.pitch, 0, image.data_size);
    return image;
}

bool EnableTextureLod() {
    return std::getenv("GEFS_DISABLE_CITY_TEXTURE_LOD") == nullptr;
}

void BuildMaterialMips(Image& image, std::string_view channel) {
    if (image.Width == 1 && image.Height == 1) return;
    const bool color = channel == "base", roughness = channel == "mra";
    struct GammaTables {
        uint16_t linear[256]{};
        uint8_t encoded[65536]{};

        GammaTables() {
            for (size_t i = 0; i < std::size(linear); ++i) {
                linear[i] = static_cast<uint16_t>(std::lround(65535 * std::pow(i / 255.f, 2.2f)));
            }
            for (size_t i = 0; i < std::size(encoded); ++i) {
                encoded[i] = ToChannel(std::pow(i / 65535.f, 1.f / 2.2f));
            }
        }
    };
    static const GammaTables gamma;
    auto width = image.Width;
    auto height = image.Height;
    size_t bytes = image.data_size;
    while (width > 1 || height > 1) {
        width = std::max(1u, width / 2);
        height = std::max(1u, height / 2);
        const size_t pitch = size_t(width) * 4;
        image.mipmaps.emplace_back(width, height, pitch, bytes, pitch * height);
        bytes += pitch * height;
    }
    auto data = std::make_unique<uint8_t[]>(bytes);
    std::copy_n(image.data, image.data_size, data.get());
    auto* const pixels = data.get();
    for (size_t i = 1; i < image.mipmaps.size(); ++i) {
        const auto& src = image.mipmaps[i - 1];
        const auto& dst = image.mipmaps[i];
        for (uint32_t y = 0; y < dst.Height; ++y) {
            const auto y0 = y * src.Height / dst.Height, y1 = (y + 1) * src.Height / dst.Height;
            for (uint32_t x = 0; x < dst.Width; ++x) {
                const auto x0 = x * src.Width / dst.Width, x1 = (x + 1) * src.Width / dst.Width;
                uint32_t r = 0, g = 0, b = 0, a = 0;
                for (auto sy = y0; sy < y1; ++sy) {
                    const auto* p = pixels + src.offset + sy * src.pitch + x0 * 4;
                    for (auto sx = x0; sx < x1; ++sx) {
                        if (color) {
                            r += gamma.linear[p[0]];
                            g += gamma.linear[p[1]];
                            b += gamma.linear[p[2]];
                        } else {
                            r += p[0];
                            g += roughness ? p[1] * p[1] : p[1];
                            b += p[2];
                        }
                        a += p[3];
                        p += 4;
                    }
                }
                auto* out = pixels + dst.offset + y * dst.pitch + x * 4;
                const auto count = (x1 - x0) * (y1 - y0);
                const auto rounded = [count](uint32_t value) { return (value + count / 2) / count; };
                out[0] = color ? gamma.encoded[rounded(r)] : static_cast<uint8_t>(rounded(r));
                out[1] = color ? gamma.encoded[rounded(g)] : roughness
                    ? static_cast<uint8_t>(std::lround(std::sqrt(float(g) / count)))
                    : static_cast<uint8_t>(rounded(g));
                out[2] = color ? gamma.encoded[rounded(b)] : static_cast<uint8_t>(rounded(b));
                out[3] = static_cast<uint8_t>(rounded(a));
            }
        }
    }
    delete[] image.data;
    image.data = data.release();
    image.data_size = bytes;
}

void ReadLightmapMips(const std::filesystem::path& base, Image& image) {
    std::array<Image, 2> levels;
    size_t bytes = image.data_size;
    for (size_t i = 0; i < levels.size(); ++i) {
        auto path = base;
        path.replace_filename(base.stem().string() + "_mip" + std::to_string(i + 1) + ".png");
        auto mip = ReadMap(path, std::max(image.Width, image.Height) >> (i + 1), 18 * 1024 * 1024);
        if (!mip.data || mip.Width != image.Width >> (i + 1) || mip.Height != image.Height >> (i + 1)) break;
        image.mipmaps.emplace_back(mip.Width, mip.Height, mip.pitch, bytes, mip.data_size);
        bytes += mip.data_size;
        levels[i] = std::move(mip);
    }
    if (bytes == image.data_size) return;
    auto data = std::make_unique<uint8_t[]>(bytes);
    std::copy_n(image.data, image.data_size, data.get());
    for (size_t i = 0; i + 1 < image.mipmaps.size(); ++i) {
        std::copy_n(levels[i].data, levels[i].data_size, data.get() + image.mipmaps[i + 1].offset);
    }
    delete[] image.data;
    image.data = data.release();
    image.data_size = bytes;
}
}  // namespace

BuildingMaterials::BuildingMaterials(std::filesystem::path directory)
    : m_Directory(std::move(directory)) {
    LoadInteriorMaps();
}

void BuildingMaterials::LoadInteriorMaps() {
    std::ifstream input(m_Directory / "interior_map.txt");
    std::string magic;
    unsigned version;
    if (!(input >> magic >> version) || magic != "GEFS_INTERIOR_MAP" ||
        (version != 1 && version != 2)) return;
    unsigned columns = 0, rows = 0, cell = 0;
    std::string tag;
    if (!(input >> tag >> columns >> rows >> cell) || tag != "atlas" || columns != 3 || rows != 2 ||
        cell < 32 || cell > 340) return;
    while (input >> tag) {
        std::string material, atlas;
        int floor = 0;
        std::array<float, 3> low{}, high{};
        if (tag != "room") return;
        if (version == 2) {
            if (!(input >> material >> floor >> low[0] >> low[1] >> low[2] >>
                  high[0] >> high[1] >> high[2] >> atlas)) return;
            if (floor < 0 || floor >= 32) return;
        } else if (!(input >> material >> low[0] >> low[1] >> low[2] >>
                     high[0] >> high[1] >> high[2] >> atlas)) {
            return;
        }
        if (!material.starts_with("interior_map_") || atlas.empty() ||
            atlas.find_first_of("/\\") != std::string::npos) return;
        if (!std::ranges::all_of(low, [](float v) { return std::isfinite(v); }) ||
            !std::ranges::all_of(high, [](float v) { return std::isfinite(v); }) ||
            !std::ranges::all_of(std::views::iota(0, 3), [&](int i) { return low[i] < high[i]; })) return;
        m_InteriorMaps.try_emplace(
            material, InteriorMapInfo{Vector3f{low[0], low[1], low[2]},
                                      Vector3f{high[0], high[1], high[2]}, atlas, floor,
                                      0.5f / static_cast<float>(cell)});
    }
}

const BuildingMaterials::InteriorMapInfo* BuildingMaterials::FindInteriorMap(
    const std::string& materialName) const {
    const auto it = m_InteriorMaps.find(materialName);
    return it != m_InteriorMaps.end() ? &it->second : nullptr;
}

bool BuildingMaterials::HasInteriorMap(const std::string& materialName) const {
    return m_InteriorMapLoaded.contains(materialName);
}

void BuildingMaterials::PrepareChunkMaterial(SceneObjectMaterial& material) {
    if (!material.GetName().starts_with("interior_map_")) Prepare(material);
}

bool BuildingMaterials::PrepareInteriorMap(SceneObjectMaterial& material, uint32_t visibleFloors) {
    const auto& name = material.GetName();
    const auto it = m_InteriorMaps.find(name);
    if (it == m_InteriorMaps.end() || it->second.floor < 0 || it->second.floor >= 32 ||
        !(visibleFloors & (uint32_t{1} << it->second.floor))) return false;
    Prepare(material);
    return HasInteriorMap(name);
}

BuildingMaterials::Lightmaps BuildingMaterials::LoadLightmaps() {
    Lightmaps maps;
    constexpr std::array names{"window", "sky_bounce", "fixture_bounce", "sun_bounce"};
    for (size_t i = 0; i < names.size(); ++i) {
        const auto file = m_Directory / (std::string("city_lm_") + names[i] + ".png");
        auto image = ReadMap(file, 2048, 18 * 1024 * 1024);
        if (!image.data || image.Width != image.Height ||
            (i && image.Width != maps[0]->GetTextureImage()->Width)) return {};
        if (EnableTextureLod()) ReadLightmapMips(file, image);
        maps[i] = std::make_shared<SceneObjectTexture>("city_lightmap:" + file.string());
        maps[i]->SetTextureImage(std::make_shared<Image>(std::move(image)));
    }
    return maps;
}

BuildingMaterials::DoorWindowPatch BuildingMaterials::LoadDoorWindowPatch(uint32_t atlasSize) {
    std::ifstream metadata(m_Directory / "city_lm_door_window.txt");
    std::string magic;
    unsigned version, size, columns, rows;
    float range;
    if (!(metadata >> magic >> version >> size >> columns >> rows >> range) ||
        magic != "GEFS_DOOR_WINDOW" || version != 1 || size != atlasSize ||
        (size != 512 && size != 1024 && size != 2048) ||
        !columns || !rows || columns > size / 32 || rows > size / 32 ||
        !std::isfinite(range) || range <= 0.f || range > 4.f) return {};
    const unsigned width = columns * 40, height = size / 32 + rows * 40;
    if (width < size / 32) return {};
    const auto file = m_Directory / "city_lm_door_window.png";
    auto image = ReadMap(file, std::max(width, height), 32 * 1024 * 1024);
    if (!image.data || image.Width != width || image.Height != height) return {};
    if (EnableTextureLod()) ReadLightmapMips(file, image);
    auto texture = std::make_shared<SceneObjectTexture>("city_lightmap:" + file.string());
    texture->SetTextureImage(std::make_shared<Image>(std::move(image)));
    return {std::move(texture), range};
}

std::shared_ptr<SceneObjectTexture> BuildingMaterials::Texture(const std::string& surface,
                                                               const char* channel,
                                                               std::array<uint8_t, 4> fallback) {
    const auto cacheKey = surface + '_' + channel;
    if (const auto it = m_Textures.find(cacheKey); it != m_Textures.end() && it->second) return it->second;
    Image image;
    const auto file = m_Directory / ("city_" + cacheKey + ".png");
    if (!m_Textures.contains(cacheKey) && !surface.empty() &&
        surface.find_first_not_of("abcdefghijklmnopqrstuvwxyz_0123456789") == std::string::npos) {
        image = ReadMap(file);
    }
    if (image.data) {
        if (EnableTextureLod()) BuildMaterialMips(image, channel);
        auto texture = std::make_shared<SceneObjectTexture>("city_map:" + file.string());
        texture->SetTextureImage(std::make_shared<Image>(std::move(image)));
        m_Textures.emplace(cacheKey, texture);
        return texture;
    }
    m_Textures.try_emplace(cacheKey, nullptr);
    std::string key = "city_swatch:";
    for (auto channelByte : fallback) key += std::to_string(channelByte) + ':';
    if (const auto cached = m_Textures.find(key); cached != m_Textures.end()) return cached->second;
    auto texture = std::make_shared<SceneObjectTexture>(key);
    texture->SetTextureImage(std::make_shared<Image>(Swatch(fallback)));
    m_Textures.emplace(key, texture);
    return texture;
}

void BuildingMaterials::Prepare(SceneObjectMaterial& material) {
    if (material.GetBaseColor().ValueMap) return;
    const auto& name = material.GetName();
    const bool clearGlazing = name == "shop_glass";
    const bool glazing = clearGlazing || name == "glass";
    const auto color = material.GetBaseColor().Value;
    const float rough = material.GetRoughness().Value;
    material.SetAlphaBlended(glazing);
    const uint8_t alpha = glazing ? ToChannel(clearGlazing ? .18f : .25f) : 255;
    material.SetTexture("diffuse", Texture(name, "base", {ToChannel(color[0]), ToChannel(color[1]),
                                                         ToChannel(color[2]), alpha}));
    material.SetTexture("normal", Texture(name, "normal", {128, 128, 255, 255}));
    material.SetTexture("metallic", Texture(name, "mra", {ToChannel(material.GetMetallic().Value),
                                                          ToChannel(rough > 0 ? rough : glazing ? .15f : .6f),
                                                          255, 255}));
    if (name.starts_with("interior_map_")) {
        const auto it = m_InteriorMaps.find(name);
        if (it == m_InteriorMaps.end()) return;
        const auto file = m_Directory / it->second.atlas;
        ++m_InteriorMapReads;
        auto image = ReadMap(file, 1024, 8 * 1024 * 1024);
        if (!image.data || image.Width % 3 != 0 || image.Height % 2 != 0 ||
            image.Width / 3 != image.Height / 2) return;
        auto atlas = std::make_shared<SceneObjectTexture>("city_interior_map:" + file.string());
        atlas->SetTextureImage(std::make_shared<Image>(std::move(image)));
        material.SetTexture("interior_map", atlas);
        m_InteriorMapLoaded.insert(name);
    }
}
