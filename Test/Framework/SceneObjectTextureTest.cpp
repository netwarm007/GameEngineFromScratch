#include <atomic>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

#include "AssetLoader.hpp"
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
        if (!deniedPrefix.empty() &&
            name.compare(0, deniedPrefix.size(), deniedPrefix) == 0) {
            return {};
        }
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
    std::string deniedPrefix;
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

void TestDefaultEnvironmentUnchanged() {
    Scene scene("default environment");
    Expect(!scene.HasExplicitEnvironment(),
           "a scene without a selection keeps the implicit default");
    Expect(scene.SkyBox->GetTexture(0).GetName() ==
               "Textures/hdr/spruit_sunrise_posx.dds",
           "default visible faces keep their historical names");
    Expect(scene.SkyBox->GetTexture(17).GetName() ==
               "Textures/hdr/spruit_sunrise_radiance_negz.dds",
           "default radiance faces keep their historical names");
    Expect(scene.GetEnvironmentPrefix() == "Textures/hdr/spruit_sunrise" &&
               scene.GetEnvironmentExtension() == "dds",
           "the implicit default is still queryable");
}

void TestExplicitEnvironmentSelection(MemoryAssets& assets) {
    SceneResourceLoader resources(assets);
    Scene scene("explicit environment");
    scene.SetEnvironment("sky", "png");
    Expect(scene.HasExplicitEnvironment(), "explicit selection is recorded");
    Expect(scene.GetEnvironmentPrefix() == "sky" &&
               scene.GetEnvironmentExtension() == "png",
           "the selection is queryable");
    Expect(scene.SkyBox->GetTexture(0).GetName() == "sky_posx.png",
           "the selection renames the visible faces");
    Expect(scene.SkyBox->GetTexture(17).GetName() == "sky_radiance_negz.png",
           "the selection renames the radiance faces");
    Expect(resources.Load(scene), "a complete explicit environment loads");
    for (uint32_t index = 0; index < 18; ++index) {
        Expect(scene.SkyBox->GetTexture(index).GetTextureImage() != nullptr,
               "every selected environment face is prepared");
    }
}

void TestExplicitEnvironmentIncomplete(MemoryAssets& assets) {
    assets.deniedPrefix = "sky_";
    SceneResourceLoader resources(assets);
    Scene scene("incomplete environment");
    scene.SetEnvironment("sky", "png");
    const int fallbackBefore = assets.fallbackReads;
    Expect(!resources.Load(scene),
           "an incomplete explicit environment fails the load");
    Expect(scene.SkyBox->GetTexture(0).GetTextureImage() == nullptr,
           "a failed selection binds no partial environment");
    Expect(assets.fallbackReads == fallbackBefore,
           "an explicit environment never falls back to the shared texture");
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
    TestDefaultEnvironmentUnchanged();
    TestExplicitEnvironmentSelection(assets);
    TestExplicitEnvironmentIncomplete(assets);
    return failures == 0 ? 0 : 1;
}
