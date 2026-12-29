#include "SceneResourceLoader.hpp"

#include <algorithm>
#include <array>
#include <future>
#include <iostream>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ASTC.hpp"
#include "BMP.hpp"
#include "DDS.hpp"
#include "HDR.hpp"
#include "InteriorCubemap.hpp"
#include "JPEG.hpp"
#include "PNG.hpp"
#include "PVR.hpp"
#include "Scene.hpp"
#include "TGA.hpp"

using namespace My;
using namespace std;

namespace {
constexpr char kMissingTexturePath[] = "Textures/texture_missing.png";

shared_ptr<Image> ParseImage(const string& name, Buffer& buffer) {
    const auto dot = name.find_last_of('.');
    const string ext = dot == string::npos ? string() : name.substr(dot);
    Image image;
    if (ext == ".jpg" || ext == ".jpeg") {
        image = JfifParser().Parse(buffer);
    } else if (ext == ".png") {
        image = PngParser().Parse(buffer);
    } else if (ext == ".bmp") {
        image = BmpParser().Parse(buffer);
    } else if (ext == ".tga") {
        image = TgaParser().Parse(buffer);
    } else if (ext == ".dds") {
        image = DdsParser().Parse(buffer);
    } else if (ext == ".hdr") {
        image = HdrParser().Parse(buffer);
    } else if (ext == ".astc") {
        image = AstcParser().Parse(buffer);
    } else if (ext == ".pvr") {
        image = PVR::PvrParser().Parse(buffer);
    } else {
        cerr << "[SceneResourceLoader] Unsupported texture format: " << name
             << endl;
        return nullptr;
    }

    if (!image.Width || !image.Height || !image.data || !image.data_size) {
        cerr << "[SceneResourceLoader] Texture decoding failed: " << name
             << endl;
        return nullptr;
    }
    return make_shared<Image>(std::move(image));
}
}  // namespace

shared_ptr<Image> SceneResourceLoader::GetFallbackImage() {
    call_once(m_FallbackOnce, [this] {
        auto buffer = m_Assets.SyncOpenAndReadBinary(kMissingTexturePath);
        if (!buffer.GetDataSize()) {
            cerr << "[SceneResourceLoader] Fallback texture unavailable: "
                 << kMissingTexturePath << endl;
            return;
        }
        m_FallbackImage = ParseImage(kMissingTexturePath, buffer);
    });
    return m_FallbackImage;
}

shared_ptr<Image> SceneResourceLoader::LoadImage(const string& name) {
    auto buffer = m_Assets.SyncOpenAndReadBinary(name.c_str());
    if (!buffer.GetDataSize()) {
        cerr << "[SceneResourceLoader] Texture unavailable: " << name
             << "; using fallback texture " << kMissingTexturePath << endl;
        return GetFallbackImage();
    }
    return ParseImage(name, buffer);
}

namespace {
shared_ptr<Image> TryLoadInteriorFace(IAssetReader& assets,
                                      const string& name) {
    auto buffer = assets.SyncOpenAndReadBinary(name.c_str());
    if (!buffer.GetDataSize()) return nullptr;
    return ParseImage(name, buffer);
}

bool LoadInteriorCubemapAsset(IAssetReader& assets, Scene& scene,
                              const string& key) {
    if (!scene.Cubemaps || scene.Cubemaps->Find(key)) return true;
    string roomType;
    string buildingInstance;
    if (!ParseInteriorCubemapKey(key, roomType, buildingInstance)) return false;
    auto trySource = [&](const string& prefix, const string& extension) {
        if (prefix.empty() || extension.empty()) return false;
        const auto names = InteriorCubemapFaceNames(prefix, extension);
        array<shared_ptr<Image>, kCubemapFaceCount> faces;
        for (uint32_t face = 0; face < kCubemapFaceCount; ++face) {
            const auto image = TryLoadInteriorFace(assets, names[face]);
            if (!image) return false;
            faces[face] = detail::NormalizeInteriorFace(image);
            if (!faces[face]) return false;
        }
        string error;
        auto cubemap = InteriorCubemap::Create(roomType, buildingInstance,
                                               std::move(faces), &error);
        if (!cubemap) {
            cerr << "[SceneResourceLoader] Invalid interior cubemap asset "
                 << key << ": " << error << endl;
            return false;
        }
        return scene.Cubemaps->Store(cubemap, &error);
    };
    if (const auto explicitSource = scene.InteriorCubemapSources.find(key);
        explicitSource != scene.InteriorCubemapSources.end()) {
        return trySource(explicitSource->second.prefix,
                         explicitSource->second.extension);
    }
    // Reuse the skybox face naming/location convention: <prefix>_<face>.<ext>
    // resolved by the shared AssetReader.
    const string prefix = "Textures/InteriorCubemaps/" + key;
    return trySource(prefix, "dds") || trySource(prefix, "png");
}
}  // namespace

bool SceneResourceLoader::Load(Scene& scene) {
    vector<pair<SceneObjectTexture*, future<shared_ptr<Image>>>> pending;
    unordered_set<SceneObjectTexture*> visited;
    for (auto* texture : scene.GetTextures()) {
        if (!visited.insert(texture).second || texture->GetTextureImage()) {
            continue;
        }
        pending.emplace_back(
            texture, async(launch::async, [this, name = texture->GetName()] {
                return LoadImage(name);
            }));
    }

    bool loaded = true;
    for (auto& [texture, result] : pending) {
        auto image = result.get();
        if (!image) {
            cerr << "[SceneResourceLoader] Cannot prepare texture: "
                 << texture->GetName() << endl;
            loaded = false;
        } else {
            texture->SetTextureImage(std::move(image));
        }
    }

    // Resolve every material-requested interior cubemap before assigning
    // slice indices, so the scene-owned cache order stays stable.
    vector<shared_ptr<SceneObjectMaterial>> materials;
    if (const auto& defaultMaterial = scene.GetDefaultMaterial()) {
        materials.push_back(defaultMaterial);
    }
    for (const auto& [name, material] : scene.Materials) {
        (void)name;
        if (material && material != scene.GetDefaultMaterial()) {
            materials.push_back(material);
        }
    }
    vector<string> requestedKeys;
    if (!scene.ActiveInteriorCubemap.empty()) {
        requestedKeys.push_back(scene.ActiveInteriorCubemap);
    }
    for (const auto& material : materials) {
        string key = material->GetInteriorCubemapName();
        if (key.empty() && material->GetInteriorCubemapMode() != 0) {
            key = scene.ActiveInteriorCubemap;
        }
        if (!key.empty()) requestedKeys.push_back(key);
    }
    sort(requestedKeys.begin(), requestedKeys.end());
    requestedKeys.erase(unique(requestedKeys.begin(), requestedKeys.end()),
                        requestedKeys.end());
    for (const auto& key : requestedKeys) {
        // Missing assets fall back to the authored cubemap in Resolve().
        LoadInteriorCubemapAsset(m_Assets, scene, key);
    }

    bool cubemapsReady = true;
    for (const auto& material : materials) {
        const auto mode = material->GetInteriorCubemapMode();
        string key = material->GetInteriorCubemapName();
        if (key.empty() && mode != 0 && !scene.ActiveInteriorCubemap.empty()) {
            key = scene.ActiveInteriorCubemap;
        }
        if (key.empty()) {
            material->SetInteriorCubemapSlice(-1);
            continue;
        }
        string roomType;
        string buildingInstance;
        if (!ParseInteriorCubemapKey(key, roomType, buildingInstance)) {
            cerr << "[SceneResourceLoader] Invalid interior cubemap name: "
                 << key << endl;
            cubemapsReady = false;
            continue;
        }
        if (!scene.ResolveInteriorCubemap(roomType, buildingInstance)) {
            cerr << "[SceneResourceLoader] Cannot resolve interior cubemap: "
                 << key << endl;
            cubemapsReady = false;
        }
    }
    for (const auto& material : materials) {
        string key = material->GetInteriorCubemapName();
        if (key.empty() && material->GetInteriorCubemapMode() != 0) {
            key = scene.ActiveInteriorCubemap;
        }
        const auto slice =
            key.empty() ? -1 : scene.FindInteriorCubemapSlice(key);
        material->SetInteriorCubemapSlice(slice);
    }
    return loaded && cubemapsReady;
}
