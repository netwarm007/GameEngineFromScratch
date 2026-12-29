#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

#include "AssetLoader.hpp"
#include "InteriorCubemap.hpp"
#include "Scene.hpp"
#include "SceneResourceLoader.hpp"

using namespace My;

namespace {
int failures = 0;

void Expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAILED: " << message << '\n';
        ++failures;
    }
}

class MemoryAssets : public IAssetReader {
   public:
    explicit MemoryAssets(Buffer image) : png(std::move(image)) {}

    Buffer SyncOpenAndReadBinary(const char* filename) override {
        ++reads;
        const std::string name(filename);
        if (name == "Textures/texture_missing.png") {
            ++fallbackReads;
            if (missingFallback) return {};
        } else if (name == "missing.png" || name == "other-missing.png") {
            return {};
        }
        Buffer result(png.GetDataSize());
        std::memcpy(result.GetData(), png.GetData(), png.GetDataSize());
        return result;
    }
    std::string SyncOpenAndReadTextFileToString(const char*) override {
        throw std::logic_error("Texture loading must only read binary data");
    }

    Buffer png;
    std::atomic<int> reads{0};
    std::atomic<int> fallbackReads{0};
    bool missingFallback = false;
};

void TestResourceLoading(MemoryAssets& assets) {
    SceneResourceLoader resources(assets);
    Scene scene("texture loading");
    scene.SkyBox.reset();
    scene.Terrain.reset();
    auto material = std::make_shared<SceneObjectMaterial>("all channels");
    for (const char* channel :
         {"diffuse", "specular", "specular_power", "emission", "opacity",
          "transparency", "normal", "metallic", "roughness", "ao", "height"}) {
        material->SetTexture(channel, std::string(channel) + ".png");
    }
    scene.Materials.emplace("material", material);
    auto shared = std::make_shared<SceneObjectTexture>("shared.png");
    scene.GetMaterial("default")->SetTexture("diffuse", shared);
    auto second = std::make_shared<SceneObjectMaterial>("shared");
    second->SetTexture("diffuse", shared);
    second->SetTexture("normal", shared);
    scene.Materials.emplace("shared", second);
    Expect(assets.reads == 0,
           "constructing scenes and assigning texture names performs no IO");
    Expect(resources.Load(scene), "load all material texture channels");
    Expect(assets.reads == 12,
           "load each texture object once, including default");
    for (const auto& texture : material->GetTextures()) {
        Expect(texture && texture->GetTextureImage(),
               "every material channel receives an image");
    }
    Expect(resources.Load(scene) && assets.reads == 12,
           "prepared textures are not loaded again");

    shared->SetName("missing.png");
    second->SetTexture("normal", "other-missing.png");
    Expect(!shared->GetTextureImage(), "renaming invalidates the old image");
    Expect(resources.Load(scene), "missing textures use the explicit fallback");
    auto image = shared->GetTextureImage();
    Expect(image && image == second->GetNormal().ValueMap->GetTextureImage() &&
               assets.fallbackReads == 1,
           "missing textures share a single fallback decode per loader");
    Expect(image && image->Width == 64 && image->Height == 64 && image->data &&
               image->pixel_format == PIXEL_FORMAT::RGBA8 &&
               image->GetR(4, 4) == 230 && image->GetG(4, 4) == 35 &&
               image->GetB(4, 4) == 155,
           "fallback retains the expected icon pixels and format");

    shared->SetName("unsupported");
    Expect(!resources.Load(scene) && !shared->GetTextureImage(),
           "unsupported format is an explicit load failure without stale data");
}

void TestEnvironmentTextures(MemoryAssets& assets) {
    SceneResourceLoader resources(assets);
    Scene scene("environment");
    scene.SkyBox->SetName("sky", "png");
    Expect(resources.Load(scene), "prepare skybox and terrain textures");
    for (auto* texture : scene.GetTextures()) {
        Expect(texture->GetTextureImage() != nullptr,
               "environment textures all receive images");
    }
    Expect(
        scene.GetTextures().size() == scene.SkyBox->GetTextures().size() +
                                          scene.Terrain->GetTextures().size(),
        "enumeration includes every skybox face and terrain tile");
}

class SelectiveAssets : public IAssetReader {
   public:
    SelectiveAssets(Buffer image, std::string prefix)
        : png(std::move(image)), prefix(std::move(prefix)) {}

    Buffer SyncOpenAndReadBinary(const char* filename) override {
        const std::string name(filename);
        if (name.rfind(prefix, 0) != 0) return {};
        ++reads;
        Buffer result(png.GetDataSize());
        std::memcpy(result.GetData(), png.GetData(), png.GetDataSize());
        return result;
    }
    std::string SyncOpenAndReadTextFileToString(const char*) override {
        throw std::logic_error("Texture loading must only read binary data");
    }

    Buffer png;
    std::string prefix;
    std::atomic<int> reads{0};
};

void TestInteriorCubemapAuthoring() {
    InteriorCubemapCache cache;
    auto apartment = cache.Resolve("apartment", "apt-1");
    Expect(apartment != nullptr, "apartment interior cubemap resolves");
    if (!apartment) return;
    Expect(apartment->name == "apartment@apt-1" &&
               apartment->roomType == "apartment" &&
               apartment->buildingInstance == "apt-1",
           "interior cubemap resolves by room type and building instance");
    Expect(cache.Misses() == 1 && cache.Hits() == 0 && cache.Size() == 1,
           "first resolve authors and caches one cubemap");
    Expect(apartment->Width() == 64 && apartment->Height() == 64 &&
               apartment->MipLevels() == 7 &&
               apartment->PixelFormat() == PIXEL_FORMAT::RGBA16,
           "authored cubemap is 64x64 linear RGBA16F with seven mips");
    std::string validationError;
    Expect(apartment->Validate(&validationError),
           "authored cubemap passes structural validation");

    uint32_t baseWidth = 64;
    size_t expectedOffset = 0;
    for (uint32_t level = 0; level < apartment->MipLevels(); ++level) {
        const auto& mip = apartment->faces[0]->mipmaps[level];
        Expect(mip.Width == baseWidth && mip.Height == baseWidth &&
                   mip.offset == expectedOffset &&
                   mip.pitch == static_cast<size_t>(baseWidth) * 8u &&
                   mip.data_size ==
                       static_cast<size_t>(baseWidth) * baseWidth * 8u,
               "authored mip chain is contiguous and complete");
        expectedOffset += mip.data_size;
        baseWidth = baseWidth > 1 ? baseWidth >> 1 : 1;
    }
    Expect(expectedOffset == apartment->faces[0]->data_size,
           "mip chain covers the face storage exactly");

    // Alpha is preserved through authoring: the daylight window on +Y has
    // fractional alpha while solid walls and ceiling stay opaque.
    const Image& streetFace = *apartment->faces[2];
    const uint8_t* windowPixel = streetFace.data + (20 * 64 + 22) * 8;
    uint16_t windowAlphaHalf;
    std::memcpy(&windowAlphaHalf, windowPixel + 6, 2);
    const float windowAlpha = HalfToFloat(windowAlphaHalf);
    Expect(windowAlpha > 0.75f && windowAlpha < 0.85f,
           "interior window face preserves fractional alpha");
    const Image& ceiling = *apartment->faces[4];
    uint16_t ceilingAlphaHalf;
    std::memcpy(&ceilingAlphaHalf, ceiling.data + 6, 2);
    Expect(HalfToFloat(ceilingAlphaHalf) == 1.0f,
           "opaque interior faces keep unit alpha");
    const float lightLuma = [&] {
        const uint8_t* lightPixel = ceiling.data + (32 * 64 + 32) * 8;
        float sum = 0.0f;
        for (uint32_t c = 0; c < 3; ++c) {
            uint16_t h;
            std::memcpy(&h, lightPixel + c * 2, 2);
            sum += HalfToFloat(h);
        }
        return sum;
    }();
    Expect(lightLuma > 3.0f,
           "ceiling light panel authors HDR interior illumination");
    const float mipAlphaWindow = [&] {
        const auto& mip = streetFace.mipmaps[4];  // 4x4, averages the window
        const uint8_t* pixel =
            streetFace.data + mip.offset + (2 * mip.Width + 2) * 8;
        uint16_t h;
        std::memcpy(&h, pixel + 6, 2);
        return HalfToFloat(h);
    }();
    Expect(mipAlphaWindow > 0.75f && mipAlphaWindow <= 1.0f,
           "filtered mips retain alpha without clamping away the opening");

    auto repeat = cache.Resolve("apartment", "apt-1");
    Expect(repeat == apartment && cache.Hits() == 1 && cache.Misses() == 1 &&
               cache.Size() == 1,
           "repeated resolve returns the cached cubemap without authoring");
    auto otherBuilding = cache.Resolve("apartment", "apt-2");
    Expect(otherBuilding && otherBuilding != apartment &&
               otherBuilding->name == "apartment@apt-2" &&
               otherBuilding->faces[0]->data_size ==
                   apartment->faces[0]->data_size,
           "building instance participates in the cache key");
    auto shop = cache.Resolve("shop");
    auto stockroom = cache.Resolve("stockroom");
    Expect(shop && stockroom && shop != apartment && stockroom != shop,
           "distinct room types resolve distinct cubemaps");
    Expect(std::memcmp(shop->faces[0]->data, apartment->faces[0]->data,
                       apartment->faces[0]->data_size) != 0,
           "room type changes authored cubemap content");

    InteriorCubemapCache second;
    auto same = second.Resolve("apartment", "apt-1");
    Expect(same && same != apartment &&
               std::memcmp(same->faces[0]->data, apartment->faces[0]->data,
                           apartment->faces[0]->data_size) == 0 &&
               std::memcmp(same->faces[5]->data, apartment->faces[5]->data,
                           apartment->faces[5]->data_size) == 0,
           "authoring is deterministic across cache instances");
}

void TestInteriorCubemapCacheLifetime() {
    InteriorCubemapCache cache(2);
    auto apartment = cache.Resolve("apartment");
    auto shop = cache.Resolve("shop");
    Expect(apartment && shop && cache.Size() == 2 && cache.Evictions() == 0,
           "cache fills to capacity");
    Expect(cache.FindSlice("apartment") == 0 && cache.FindSlice("shop") == 1,
           "slice indices keep insertion order");
    // Touch apartment so shop becomes the least-recently-used entry.
    Expect(cache.Resolve("apartment") == apartment &&
               cache.Hits() == 1 && cache.Misses() == 2,
           "cache hit refreshes recency");
    auto stockroom = cache.Resolve("stockroom");
    Expect(stockroom && cache.Size() == 2 && cache.Evictions() == 1 &&
               cache.Misses() == 3,
           "cache evicts the least-recently-used entry at capacity");
    Expect(cache.Find("shop") == nullptr &&
               cache.Find("apartment") == apartment &&
               cache.Find("stockroom") == stockroom,
           "eviction removes only the least-recently-used cubemap");
    Expect(cache.FindSlice("shop") == -1,
           "evicted cubemap no longer has a slice");
    Expect(apartment.use_count() >= 1 && apartment->Validate(),
           "external owners keep an evicted cubemap alive");

    auto kept = cache.Find("apartment");
    std::weak_ptr<const InteriorCubemap> weak = kept;
    cache.Clear();
    Expect(cache.Size() == 0 && cache.Hits() == 0 && cache.Misses() == 0 &&
               cache.Evictions() == 0,
           "Clear releases cache entries and counters");
    Expect(kept && kept->Validate(),
           "caller-held cubemap survives cache Clear");
    apartment.reset();
    shop.reset();
    stockroom.reset();
    kept.reset();
    Expect(weak.expired(),
           "cubemap lifetime ends when cache and scene owners release it");
}

void TestInteriorCubemapCaptureValidation() {
    auto source = InteriorCubemapCache{}.Resolve("apartment", "apt-1");
    Expect(source != nullptr, "fixture cubemap resolves");
    if (!source) return;

    std::string error;
    auto missingFace = InteriorCubemap::Create(
        "apartment", "apt-1", source->faces, &error);
    Expect(missingFace != nullptr, "captured faces pass identical validation");

    std::array<std::shared_ptr<Image>, kCubemapFaceCount> faces = source->faces;
    faces[3].reset();
    Expect(InteriorCubemap::Create("apartment", "apt-1", faces, &error) ==
               nullptr &&
               !error.empty(),
           "capture rejects a missing cube face");

    faces = source->faces;
    auto resized = std::make_shared<Image>();
    *resized = Image{};
    resized->Width = resized->Height = 32;
    resized->pixel_format = faces[0]->pixel_format;
    resized->bitcount = faces[0]->bitcount;
    resized->bitdepth = faces[0]->bitdepth;
    resized->pitch = 32 * 8;
    resized->data_size = 32 * 32 * 8;
    resized->is_float = faces[0]->is_float;
    resized->data = new uint8_t[resized->data_size]{};
    resized->mipmaps = faces[0]->mipmaps;
    for (auto& mip : resized->mipmaps) {
        mip.Width = mip.Height = (std::max)(1u, mip.Width >> 1);
        mip.pitch = static_cast<size_t>(mip.Width) * 8;
        mip.data_size = static_cast<size_t>(mip.Width) * mip.Height * 8;
    }
    faces[1] = resized;
    Expect(InteriorCubemap::Create("apartment", "apt-1", faces, &error) ==
               nullptr,
           "capture rejects faces with mismatched sizes and mips");

    faces = source->faces;
    auto wrongFormat = std::make_shared<Image>();
    *wrongFormat = Image{};
    wrongFormat->Width = wrongFormat->Height = 4;
    wrongFormat->pixel_format = PIXEL_FORMAT::RGBA8;
    wrongFormat->bitcount = 32;
    wrongFormat->bitdepth = 8;
    wrongFormat->pitch = 16;
    wrongFormat->data_size = 64;
    wrongFormat->data = new uint8_t[64]{};
    wrongFormat->mipmaps.emplace_back(4, 4, 16, 0, 64);
    faces[2] = wrongFormat;
    Expect(InteriorCubemap::Create("apartment", "apt-1", faces, &error) ==
               nullptr,
           "capture rejects faces outside linear RGBA16F");

    InteriorCubemapCache cache;
    Expect(!cache.Store(nullptr, &error) && !error.empty(),
           "cache rejects a null cubemap");
    auto captured = InteriorCubemap::Create("shop", "mall-1", source->faces,
                                            &error);
    Expect(captured != nullptr && cache.Store(captured, &error),
           "valid captured cubemap is accepted by the cache");
    Expect(cache.Resolve("shop", "mall-1") == captured,
           "stored captured cubemap is returned without re-authoring");
}

void TestInteriorCubemapSceneIntegration() {
    Scene scene("interior cubemap scene");
    scene.SkyBox.reset();
    scene.Terrain.reset();
    Expect(scene.Cubemaps && scene.ActiveInteriorCubemap.empty(),
           "scene owns an empty cubemap cache by default");

    Expect(scene.SetActiveInteriorCubemap("apartment", "apt-7"),
           "scene activates a resolved interior cubemap");
    Expect(scene.GetActiveInteriorCubemap() &&
               scene.GetActiveInteriorCubemap()->name == "apartment@apt-7",
           "scene exposes the active interior cubemap");
    Expect(scene.GetInteriorCubemaps().size() == 1 &&
               scene.FindInteriorCubemapSlice("apartment@apt-7") == 0,
           "scene enumerates upload slices in cache order");
    Expect(scene.FindInteriorCubemap("apartment@apt-7") != nullptr &&
               scene.FindInteriorCubemap("apartment@missing") == nullptr,
           "scene looks up cubemaps by resolved name");

    auto active = std::make_shared<SceneObjectMaterial>("active room");
    active->SetParam("interior_cubemap_mode", 1.0f);
    active->SetParam("interior_cubemap_intensity", 1.25f);
    auto window = std::make_shared<SceneObjectMaterial>("window");
    window->SetParam("interior_cubemap_mode", 2.0f);
    window->SetTexture("interior_cubemap", "shop@mall-1");
    window->SetParam("roughness", 0.12f);
    auto plain = std::make_shared<SceneObjectMaterial>("exterior wall");
    scene.Materials.emplace("active", active);
    scene.Materials.emplace("window", window);
    scene.Materials.emplace("wall", plain);

    AssetLoader files;
    auto png = files.SyncOpenAndReadBinary("Textures/texture_missing.png");
    Expect(png.GetDataSize() > 0, "interior cubemap asset fixture available");
    SelectiveAssets assets(std::move(png), "Textures/InteriorCubemaps/");
    SceneResourceLoader resources(assets);
    Expect(resources.Load(scene),
           "scene resource loading resolves interior cubemap materials");

    Expect(active->GetInteriorCubemapMode() == 1 &&
               active->GetInteriorCubemapIntensity() == 1.25f,
           "material retains interior cubemap mode and intensity");
    Expect(window->GetInteriorCubemapMode() == 2 &&
               window->GetInteriorCubemapName() == "shop@mall-1" &&
               window->GetRoughness().Value == 0.12f,
           "window material keeps interior name and glass roughness");
    Expect(plain->GetInteriorCubemapSlice() == -1,
           "unflagged exterior material does not sample interior cubemaps");
    Expect(scene.Cubemaps->Size() == 2,
           "active and material-named cubemaps share the scene cache");
    Expect(active->GetInteriorCubemapSlice() ==
               scene.FindInteriorCubemapSlice("apartment@apt-7"),
           "mode-only material binds the scene's active interior cubemap");
    Expect(window->GetInteriorCubemapSlice() ==
               scene.FindInteriorCubemapSlice("shop@mall-1") &&
               active->GetInteriorCubemapSlice() !=
                   window->GetInteriorCubemapSlice(),
           "building/room material binds its own cubemap slice");
    Expect(window->GetInteriorCubemapSlice() >= 0,
           "window material receives a valid slice index");

    // SelectiveAssets only serves the default Textures/InteriorCubemaps path,
    // so these entries were authored; alpha and RGBA16F survive.
    auto windowCubemap = scene.FindInteriorCubemap("shop@mall-1");
    Expect(windowCubemap &&
               windowCubemap->PixelFormat() == PIXEL_FORMAT::RGBA16 &&
               windowCubemap->MipLevels() == 7,
           "material cubemap keeps authored RGBA16F mip chain");

    // Explicit skybox-style asset source (prefix_face.ext) through AssetReader.
    Scene assetScene("asset cubemap scene");
    assetScene.SkyBox.reset();
    assetScene.Terrain.reset();
    assetScene.RegisterInteriorCubemapSource("apartment", "apt-9", "Custom/room",
                                             "png");
    assetScene.ActiveInteriorCubemap = "apartment@apt-9";
    SelectiveAssets assetFaces(files.SyncOpenAndReadBinary(
                                   "Textures/texture_missing.png"),
                               "Custom/room_");
    SceneResourceLoader assetResources(assetFaces);
    Expect(assetResources.Load(assetScene),
           "explicit cubemap asset source loads through the shared reader");
    Expect(assetFaces.reads == static_cast<int>(kCubemapFaceCount),
           "asset source reads exactly six named faces");
    auto loaded = assetScene.GetActiveInteriorCubemap();
    Expect(loaded && loaded->PixelFormat() == PIXEL_FORMAT::RGBA16 &&
               loaded->Width() == 64 && loaded->MipLevels() == 7,
           "PNG faces are converted to linear RGBA16F with mips");
    Expect(loaded && loaded->Validate(),
           "converted asset cubemap passes structural validation");
}

void TestUnavailableFallback() {
    MemoryAssets assets{Buffer()};
    assets.missingFallback = true;
    SceneResourceLoader resources(assets);
    Scene scene("missing fallback");
    scene.SkyBox.reset();
    scene.Terrain.reset();
    scene.GetMaterial("default")->SetTexture("diffuse", "missing.png");
    Expect(!resources.Load(scene),
           "unavailable fallback fails resource loading");
}
}  // namespace

int main() {
    AssetLoader files;
    if (files.Initialize() != 0) {
        std::cerr << "Failed to initialize the asset loader\n";
        return 1;
    }
    auto png = files.SyncOpenAndReadBinary("Textures/texture_missing.png");
    if (!png.GetDataSize()) {
        std::cerr << "Missing fallback test fixture\n";
        return 1;
    }
    MemoryAssets assets(std::move(png));
    TestResourceLoading(assets);
    TestEnvironmentTextures(assets);
    TestUnavailableFallback();
    TestInteriorCubemapAuthoring();
    TestInteriorCubemapCacheLifetime();
    TestInteriorCubemapCaptureValidation();
    TestInteriorCubemapSceneIntegration();
    return failures == 0 ? 0 : 1;
}
