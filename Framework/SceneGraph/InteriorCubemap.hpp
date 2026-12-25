#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "Image.hpp"
#include "half_float.hpp"

namespace My {
// Face order shared by D3D12, OpenGL and Vulkan cube maps.
enum class CubemapFace : uint32_t {
    PositiveX = 0,
    NegativeX = 1,
    PositiveY = 2,
    NegativeY = 3,
    PositiveZ = 4,
    NegativeZ = 5
};

inline constexpr uint32_t kCubemapFaceCount = 6;
inline constexpr uint32_t kInteriorCubemapFaceSize = 64;
inline constexpr uint32_t kInteriorCubemapSliceBase = 2;  // sky + radiance
inline constexpr float kInteriorCubemapMaxLod = 6.0f;

inline const char* CubemapFaceSuffix(CubemapFace face) {
    switch (face) {
        case CubemapFace::PositiveX: return "posx";
        case CubemapFace::NegativeX: return "negx";
        case CubemapFace::PositiveY: return "posy";
        case CubemapFace::NegativeY: return "negy";
        case CubemapFace::PositiveZ: return "posz";
        case CubemapFace::NegativeZ: return "negz";
    }
    return "";
}

inline uint16_t FloatToHalf(float value) {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t exponent = (bits >> 23) & 0xffu;
    uint32_t mantissa = bits & 0x7fffffu;
    if (exponent == 0xffu) {
        return static_cast<uint16_t>(sign | 0x7c00u |
                                     (mantissa ? 0x200u : 0u));
    }
    int32_t halfExponent = static_cast<int32_t>(exponent) - 127 + 15;
    if (halfExponent >= 0x1f) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if (halfExponent <= 0) {
        if (halfExponent < -10) return static_cast<uint16_t>(sign);
        mantissa |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - halfExponent);
        uint32_t rounded = mantissa >> shift;
        const uint32_t remainder = mantissa & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1u);
        if (remainder > halfway || (remainder == halfway && (rounded & 1u))) {
            ++rounded;
        }
        return static_cast<uint16_t>(sign | rounded);
    }
    uint32_t rounded = mantissa >> 13;
    const uint32_t remainder = mantissa & 0x1fffu;
    if (remainder > 0x1000u || (remainder == 0x1000u && (rounded & 1u))) {
        ++rounded;
    }
    if (rounded == 0x400u) {
        rounded = 0;
        ++halfExponent;
        if (halfExponent >= 0x1f) {
            return static_cast<uint16_t>(sign | 0x7c00u);
        }
    }
    return static_cast<uint16_t>(sign |
                                 (static_cast<uint32_t>(halfExponent) << 10) |
                                 rounded);
}

inline float HalfToFloat(uint16_t value) { return float32(value); }

inline std::string InteriorCubemapKey(const std::string& roomType,
                                      const std::string& buildingInstance) {
    return buildingInstance.empty() ? roomType
                                    : roomType + "@" + buildingInstance;
}

inline bool ParseInteriorCubemapKey(const std::string& key,
                                    std::string& roomType,
                                    std::string& buildingInstance) {
    if (key.empty()) return false;
    const auto separator = key.find('@');
    if (separator == std::string::npos) {
        roomType = key;
        buildingInstance.clear();
        return true;
    }
    if (separator == 0 || separator + 1 >= key.size()) return false;
    roomType = key.substr(0, separator);
    buildingInstance = key.substr(separator + 1);
    return true;
}

// Same face naming convention as SceneObjectSkyBox::SetName so interior
// cubemap assets resolve through the shared AssetReader search path.
inline std::array<std::string, kCubemapFaceCount> InteriorCubemapFaceNames(
    const std::string& prefix, const std::string& extension) {
    std::array<std::string, kCubemapFaceCount> names;
    for (uint32_t face = 0; face < kCubemapFaceCount; ++face) {
        names[face] = prefix + "_" + CubemapFaceSuffix(
                                          static_cast<CubemapFace>(face)) +
                      "." + extension;
    }
    return names;
}

struct InteriorCubemap {
    std::string name;
    std::string roomType;
    std::string buildingInstance;
    std::array<std::shared_ptr<Image>, kCubemapFaceCount> faces;

    [[nodiscard]] uint32_t Width() const {
        return faces[0] ? faces[0]->Width : 0;
    }
    [[nodiscard]] uint32_t Height() const {
        return faces[0] ? faces[0]->Height : 0;
    }
    [[nodiscard]] uint32_t MipLevels() const {
        return faces[0] ? static_cast<uint32_t>(faces[0]->mipmaps.size()) : 0;
    }
    [[nodiscard]] PIXEL_FORMAT PixelFormat() const {
        return faces[0] ? faces[0]->pixel_format : PIXEL_FORMAT::UNKNOWN;
    }

    bool Validate(std::string* error = nullptr) const {
        auto fail = [&](const char* message) {
            if (error) *error = message;
            return false;
        };
        if (roomType.empty()) return fail("interior cubemap room type is empty");
        if (name != InteriorCubemapKey(roomType, buildingInstance)) {
            return fail("interior cubemap name does not match room/building");
        }
        const Image* reference = nullptr;
        for (uint32_t face = 0; face < kCubemapFaceCount; ++face) {
            const auto& image = faces[face];
            if (!image || !image->data) {
                return fail("interior cubemap is missing a face image");
            }
            if (image->Width == 0 || image->Width != image->Height) {
                return fail("interior cubemap faces must be square");
            }
            if (image->compressed || image->pixel_format != PIXEL_FORMAT::RGBA16 ||
                !image->is_float || image->bitcount != 64 || image->bitdepth != 16) {
                return fail("interior cubemap faces must be linear RGBA16F");
            }
            if (image->mipmaps.empty()) {
                return fail("interior cubemap faces need a mip chain");
            }
            uint32_t width = image->Width;
            size_t offset = 0;
            for (const auto& mip : image->mipmaps) {
                const uint32_t expectedWidth = (width > 0) ? width : 1;
                const size_t rowBytes = static_cast<size_t>(expectedWidth) * 8u;
                if (mip.Width != expectedWidth || mip.Height != expectedWidth ||
                    mip.pitch < rowBytes ||
                    mip.offset != offset ||
                    mip.data_size < rowBytes * expectedWidth) {
                    return fail("interior cubemap mip metadata is inconsistent");
                }
                offset += mip.data_size;
                width = expectedWidth > 1 ? expectedWidth >> 1 : 1;
            }
            if (offset > image->data_size) {
                return fail("interior cubemap mip chain exceeds image storage");
            }
            if (!reference) {
                reference = image.get();
            } else if (image->Width != reference->Width ||
                       image->Height != reference->Height ||
                       image->mipmaps.size() != reference->mipmaps.size() ||
                       image->pixel_format != reference->pixel_format ||
                       image->is_float != reference->is_float) {
                return fail("interior cubemap faces have mismatched layout");
            }
        }
        if (error) error->clear();
        return true;
    }

    static std::shared_ptr<InteriorCubemap> Create(
        const std::string& roomType, const std::string& buildingInstance,
        std::array<std::shared_ptr<Image>, kCubemapFaceCount> faces,
        std::string* error = nullptr) {
        auto cubemap = std::make_shared<InteriorCubemap>();
        cubemap->roomType = roomType;
        cubemap->buildingInstance = buildingInstance;
        cubemap->name = InteriorCubemapKey(roomType, buildingInstance);
        cubemap->faces = std::move(faces);
        if (!cubemap->Validate(error)) return nullptr;
        return cubemap;
    }
};

namespace detail {
inline std::shared_ptr<Image> EncodeInteriorFaceFromFloat(
    std::vector<float> base, uint32_t size) {
    auto image = std::make_shared<Image>();
    uint32_t width = size;
    uint32_t levelCount = 1;
    while (width > 1) {
        width >>= 1;
        ++levelCount;
    }
    size_t totalBytes = 0;
    width = size;
    for (uint32_t level = 0; level < levelCount; ++level) {
        totalBytes += static_cast<size_t>(width) * width * 8u;
        width = width > 1 ? width >> 1 : 1;
    }
    image->Width = image->Height = size;
    image->bitcount = 64;
    image->bitdepth = 16;
    image->pitch = static_cast<size_t>(size) * 8u;
    image->data_size = totalBytes;
    image->pixel_format = PIXEL_FORMAT::RGBA16;
    image->is_float = true;
    image->is_signed = false;
    image->compressed = false;
    image->data = new uint8_t[totalBytes];
    std::memset(image->data, 0, totalBytes);

    size_t offset = 0;
    uint32_t mipSize = size;
    std::vector<float> current = std::move(base);
    for (uint32_t level = 0; level < levelCount; ++level) {
        const size_t bytes = static_cast<size_t>(mipSize) * mipSize * 8u;
        for (uint32_t y = 0; y < mipSize; ++y) {
            for (uint32_t x = 0; x < mipSize; ++x) {
                const float* pixel =
                    current.data() + (static_cast<size_t>(y) * mipSize + x) * 4u;
                uint16_t half[4];
                for (uint32_t channel = 0; channel < 4; ++channel) {
                    half[channel] = FloatToHalf(pixel[channel]);
                }
                std::memcpy(image->data + offset +
                                (static_cast<size_t>(y) * mipSize + x) * 8u,
                            half, sizeof(half));
            }
        }
        image->mipmaps.emplace_back(mipSize, mipSize,
                                    static_cast<size_t>(mipSize) * 8u,
                                    offset, bytes);
        offset += bytes;
        if (mipSize == 1) break;
        const uint32_t next = mipSize >> 1;
        std::vector<float> filtered(static_cast<size_t>(next) * next * 4u);
        for (uint32_t y = 0; y < next; ++y) {
            for (uint32_t x = 0; x < next; ++x) {
                float* out = filtered.data() +
                             (static_cast<size_t>(y) * next + x) * 4u;
                for (uint32_t channel = 0; channel < 4; ++channel) {
                    float sum = 0.0f;
                    for (uint32_t oy = 0; oy < 2; ++oy) {
                        for (uint32_t ox = 0; ox < 2; ++ox) {
                            sum += current[(static_cast<size_t>(y * 2 + oy) *
                                                mipSize +
                                            (x * 2 + ox)) *
                                               4u +
                                           channel];
                        }
                    }
                    out[channel] = sum * 0.25f;
                }
            }
        }
        current = std::move(filtered);
        mipSize = next;
    }
    return image;
}

inline float SrgbToLinear(float value) {
    return value <= 0.04045f ? value / 12.92f
                             : std::pow((value + 0.055f) / 1.055f, 2.4f);
}

// Converts an asset face to the shared linear RGBA16F layout. Already valid
// RGBA16F images are kept untouched.
inline std::shared_ptr<Image> NormalizeInteriorFace(
    const std::shared_ptr<Image>& source) {
    if (!source || !source->data || source->Width == 0 ||
        source->Width != source->Height) {
        return nullptr;
    }
    if (source->pixel_format == PIXEL_FORMAT::RGBA16 && source->is_float &&
        !source->compressed && !source->mipmaps.empty()) {
        InteriorCubemap probe;
        probe.roomType = "probe";
        probe.buildingInstance.clear();
        probe.name = InteriorCubemapKey(probe.roomType, probe.buildingInstance);
        for (auto& face : probe.faces) face = source;
        std::string ignored;
        if (probe.Validate(&ignored)) return source;
    }
    if (source->compressed) return nullptr;

    const uint32_t size = source->Width;
    if ((size & (size - 1)) != 0) return nullptr;
    std::vector<float> base(static_cast<size_t>(size) * size * 4u, 1.0f);
    const bool srgb = true;
    for (uint32_t y = 0; y < size; ++y) {
        for (uint32_t x = 0; x < size; ++x) {
            float* pixel =
                base.data() + (static_cast<size_t>(y) * size + x) * 4u;
            const uint8_t* row = source->data + y * source->pitch;
            float rgba[4] = {0.0f, 0.0f, 0.0f, 1.0f};
            if (source->pixel_format == PIXEL_FORMAT::RGBA8) {
                rgba[0] = row[x * 4 + 0] / 255.0f;
                rgba[1] = row[x * 4 + 1] / 255.0f;
                rgba[2] = row[x * 4 + 2] / 255.0f;
                rgba[3] = row[x * 4 + 3] / 255.0f;
            } else if (source->pixel_format == PIXEL_FORMAT::RGB8) {
                rgba[0] = row[x * 3 + 0] / 255.0f;
                rgba[1] = row[x * 3 + 1] / 255.0f;
                rgba[2] = row[x * 3 + 2] / 255.0f;
            } else if (source->pixel_format == PIXEL_FORMAT::RGBA16) {
                if (source->is_float) {
                    for (uint32_t c = 0; c < 4; ++c) {
                        uint16_t h;
                        std::memcpy(&h, row + (x * 4 + c) * 2, 2);
                        rgba[c] = HalfToFloat(h);
                    }
                } else {
                    for (uint32_t c = 0; c < 4; ++c) {
                        uint16_t v;
                        std::memcpy(&v, row + (x * 4 + c) * 2, 2);
                        rgba[c] = v / 65535.0f;
                    }
                }
            } else if (source->pixel_format == PIXEL_FORMAT::RGBA32) {
                for (uint32_t c = 0; c < 4; ++c) {
                    std::memcpy(&rgba[c], row + (x * 4 + c) * 4, 4);
                }
            } else {
                return nullptr;
            }
            pixel[0] = srgb && !source->is_float && source->pixel_format != PIXEL_FORMAT::RGBA32
                           ? SrgbToLinear(rgba[0])
                           : rgba[0];
            pixel[1] = srgb && !source->is_float && source->pixel_format != PIXEL_FORMAT::RGBA32
                           ? SrgbToLinear(rgba[1])
                           : rgba[1];
            pixel[2] = srgb && !source->is_float && source->pixel_format != PIXEL_FORMAT::RGBA32
                           ? SrgbToLinear(rgba[2])
                           : rgba[2];
            pixel[3] = rgba[3];
        }
    }
    return EncodeInteriorFaceFromFloat(std::move(base), size);
}

inline std::shared_ptr<Image> AuthorInteriorCubemapFace(
    const std::string& roomType, const std::string& buildingInstance,
    CubemapFace face, uint32_t size) {
    struct Color {
        float r, g, b, a;
    };
    Color wall{0.62f, 0.50f, 0.38f, 1.0f};
    Color ceiling{0.74f, 0.72f, 0.68f, 1.0f};
    Color floor{0.32f, 0.19f, 0.10f, 1.0f};
    Color accent{0.75f, 0.45f, 0.25f, 1.0f};
    Color light{5.0f, 4.6f, 3.8f, 1.0f};
    if (roomType == "shop") {
        wall = {0.68f, 0.64f, 0.56f, 1.0f};
        ceiling = {0.78f, 0.77f, 0.74f, 1.0f};
        floor = {0.42f, 0.40f, 0.37f, 1.0f};
        accent = {0.20f, 0.45f, 0.55f, 1.0f};
        light = {4.2f, 4.4f, 4.0f, 1.0f};
    } else if (roomType == "stockroom") {
        wall = {0.50f, 0.52f, 0.50f, 1.0f};
        ceiling = {0.62f, 0.64f, 0.62f, 1.0f};
        floor = {0.33f, 0.33f, 0.32f, 1.0f};
        accent = {0.30f, 0.30f, 0.34f, 1.0f};
        light = {3.8f, 4.0f, 3.6f, 1.0f};
    }
    uint32_t hash = 2166136261u;
    for (const unsigned char c : roomType) {
        hash = (hash ^ c) * 16777619u;
    }
    for (const unsigned char c : buildingInstance) {
        hash = (hash ^ c) * 16777619u;
    }
    const float variation = 0.92f + static_cast<float>(hash % 17u) / 100.0f;

    // Emit base level (level 0) into a temporary float buffer so mips can
    // be filtered in linear light before half encoding.
    std::vector<float> base(static_cast<size_t>(size) * size * 4u);
    auto at = [size, &base](uint32_t x, uint32_t y) -> float* {
        return base.data() + (static_cast<size_t>(y) * size + x) * 4u;
    };
    for (uint32_t y = 0; y < size; ++y) {
        for (uint32_t x = 0; x < size; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / size;
            const float v = (static_cast<float>(y) + 0.5f) / size;
            Color color = wall;
            // The engine world is Z-up: +Z is the ceiling, -Z the floor and
            // the four horizontal faces are room walls seen from the centre.
            if (face == CubemapFace::PositiveZ) {
                color = ceiling;
                const float dx = std::abs(u - 0.5f);
                const float dy = std::abs(v - 0.5f);
                if (dx < 0.16f && dy < 0.16f) {
                    color = light;
                }
            } else if (face == CubemapFace::NegativeZ) {
                color = floor;
                const float board = std::fmod(u * 8.0f, 1.0f);
                if (board < 0.08f) {
                    color.r *= 0.72f;
                    color.g *= 0.68f;
                    color.b *= 0.64f;
                }
                if (u > 0.28f && u < 0.72f && v > 0.30f && v < 0.70f) {
                    color.r = accent.r * 0.55f;
                    color.g = accent.g * 0.55f;
                    color.b = accent.b * 0.55f;
                }
            } else {
                // Wall gradient and baseboard.
                color.r *= 0.88f + 0.12f * (1.0f - v);
                color.g *= 0.88f + 0.12f * (1.0f - v);
                color.b *= 0.88f + 0.12f * (1.0f - v);
                if (v > 0.86f && v < 0.94f) {
                    color.r *= 0.55f;
                    color.g *= 0.52f;
                    color.b *= 0.48f;
                }
                if (face == CubemapFace::PositiveY &&
                    u > 0.24f && u < 0.76f && v > 0.20f && v < 0.66f) {
                    // Daylight window on the street-facing wall; fractional
                    // alpha preserves the glass-like opening. Mullions and a
                    // sill give the exterior window a legible interior view.
                    const bool mullion =
                        std::abs(u - 0.5f) < 0.035f ||
                        std::abs(v - 0.43f) < 0.035f;
                    const bool frame =
                        std::abs(u - 0.24f) < 0.025f ||
                        std::abs(u - 0.76f) < 0.025f ||
                        std::abs(v - 0.20f) < 0.025f ||
                        std::abs(v - 0.66f) < 0.025f;
                    color = frame ? Color{0.32f, 0.24f, 0.16f, 1.0f}
                          : mullion ? Color{0.45f, 0.36f, 0.26f, 1.0f}
                                    : Color{2.0f, 2.3f, 2.6f, 0.80f};
                } else if (face == CubemapFace::NegativeY &&
                           u > 0.36f && u < 0.64f && v > 0.22f && v < 0.88f) {
                    color = {0.18f, 0.12f, 0.08f, 1.0f};
                } else if (face == CubemapFace::NegativeX &&
                           u > 0.30f && u < 0.70f && v > 0.24f && v < 0.60f) {
                    color = accent;
                } else if (face == CubemapFace::PositiveX &&
                           ((u > 0.16f && u < 0.42f) ||
                            (u > 0.58f && u < 0.84f)) &&
                           v > 0.22f && v < 0.62f) {
                    color = {1.7f, 1.9f, 2.1f, 0.85f};
                }
            }
            float* pixel = at(x, y);
            pixel[0] = color.r * variation;
            pixel[1] = color.g * variation;
            pixel[2] = color.b * variation;
            pixel[3] = color.a;
        }
    }

    return EncodeInteriorFaceFromFloat(std::move(base), size);
}

inline std::shared_ptr<InteriorCubemap> AuthorInteriorCubemap(
    const std::string& roomType, const std::string& buildingInstance,
    uint32_t faceSize = kInteriorCubemapFaceSize) {
    if (roomType.empty() || faceSize == 0 || (faceSize & (faceSize - 1)) != 0) {
        return nullptr;
    }
    std::array<std::shared_ptr<Image>, kCubemapFaceCount> faces;
    for (uint32_t face = 0; face < kCubemapFaceCount; ++face) {
        faces[face] = AuthorInteriorCubemapFace(
            roomType, buildingInstance, static_cast<CubemapFace>(face), faceSize);
    }
    std::string error;
    auto cubemap = InteriorCubemap::Create(roomType, buildingInstance,
                                           std::move(faces), &error);
    return cubemap;
}
}  // namespace detail

// Scene-scoped cache of interior cubemaps. Entries keep insertion order so
// their cube-array slice index stays stable between material resolution and
// backend upload; least-recently-used entries are evicted at capacity.
class InteriorCubemapCache {
   public:
    static constexpr size_t kDefaultCapacity = 16;

    explicit InteriorCubemapCache(size_t capacity = kDefaultCapacity)
        : m_Capacity(capacity ? capacity : 1) {}

    std::shared_ptr<const InteriorCubemap> Resolve(
        const std::string& roomType, const std::string& buildingInstance = {}) {
        const auto key = InteriorCubemapKey(roomType, buildingInstance);
        if (auto found = FindEntry(key)) {
            ++m_Hits;
            found->lastUsed = ++m_Clock;
            return found->cubemap;
        }
        ++m_Misses;
        if (const auto cubemap = detail::AuthorInteriorCubemap(roomType, buildingInstance)) {
            StoreInternal(cubemap);
            return cubemap;
        }
        return nullptr;
    }

    bool Store(std::shared_ptr<const InteriorCubemap> cubemap,
               std::string* error = nullptr) {
        if (!cubemap) {
            if (error) *error = "interior cubemap is null";
            return false;
        }
        if (!cubemap->Validate(error)) return false;
        StoreInternal(std::move(cubemap));
        return true;
    }

    std::shared_ptr<const InteriorCubemap> Find(const std::string& name) const {
        const auto* entry = FindEntry(name);
        return entry ? entry->cubemap : nullptr;
    }

    std::shared_ptr<const InteriorCubemap> Find(
        const std::string& roomType, const std::string& buildingInstance) const {
        return Find(InteriorCubemapKey(roomType, buildingInstance));
    }

    const InteriorCubemap* FindRaw(const std::string& name) const {
        const auto* entry = FindEntry(name);
        return entry ? entry->cubemap.get() : nullptr;
    }

    int32_t FindSlice(const std::string& name) const {
        for (size_t i = 0; i < m_Entries.size(); ++i) {
            if (m_Entries[i].cubemap->name == name) {
                return static_cast<int32_t>(i);
            }
        }
        return -1;
    }

    std::vector<std::shared_ptr<const InteriorCubemap>> Entries() const {
        std::vector<std::shared_ptr<const InteriorCubemap>> result;
        result.reserve(m_Entries.size());
        for (const auto& entry : m_Entries) result.push_back(entry.cubemap);
        return result;
    }

    void Clear() {
        m_Entries.clear();
        m_Clock = 0;
        m_Hits = m_Misses = m_Evictions = 0;
    }

    [[nodiscard]] size_t Size() const { return m_Entries.size(); }
    [[nodiscard]] size_t Capacity() const { return m_Capacity; }
    [[nodiscard]] uint64_t Hits() const { return m_Hits; }
    [[nodiscard]] uint64_t Misses() const { return m_Misses; }
    [[nodiscard]] uint64_t Evictions() const { return m_Evictions; }

   private:
    struct Entry {
        std::shared_ptr<const InteriorCubemap> cubemap;
        uint64_t lastUsed{0};
    };

    Entry* FindEntry(const std::string& name) {
        for (auto& entry : m_Entries) {
            if (entry.cubemap->name == name) return &entry;
        }
        return nullptr;
    }
    const Entry* FindEntry(const std::string& name) const {
        for (const auto& entry : m_Entries) {
            if (entry.cubemap->name == name) return &entry;
        }
        return nullptr;
    }

    void StoreInternal(std::shared_ptr<const InteriorCubemap> cubemap) {
        const auto key = cubemap->name;
        if (auto* existing = FindEntry(key)) {
            existing->cubemap = std::move(cubemap);
            existing->lastUsed = ++m_Clock;
            return;
        }
        if (m_Entries.size() >= m_Capacity) {
            auto victim = m_Entries.begin();
            for (auto it = m_Entries.begin(); it != m_Entries.end(); ++it) {
                if (it->lastUsed < victim->lastUsed) victim = it;
            }
            m_Entries.erase(victim);
            ++m_Evictions;
        }
        m_Entries.push_back(Entry{std::move(cubemap), ++m_Clock});
    }

    size_t m_Capacity;
    std::vector<Entry> m_Entries;
    uint64_t m_Clock{0};
    uint64_t m_Hits{0};
    uint64_t m_Misses{0};
    uint64_t m_Evictions{0};
};
}  // namespace My
