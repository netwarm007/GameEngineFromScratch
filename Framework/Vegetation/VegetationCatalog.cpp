#include "VegetationCatalog.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <memory>
#include <regex>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

#include "FrameStructure.hpp"

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4100)
#endif
#include "IAssetReader.hpp"
#ifdef _MSC_VER
#pragma warning(pop)
#endif

namespace {

bool IsSafeAssetPath(const std::string& path) {
    if (path.empty() || path.front() == '/' || path.front() == '\\' ||
        path.find(':') != std::string::npos) {
        return false;
    }

    size_t segmentStart = 0;
    while (segmentStart <= path.size()) {
        const size_t segmentEnd = path.find_first_of("/\\", segmentStart);
        const size_t end =
            segmentEnd == std::string::npos ? path.size() : segmentEnd;
        const size_t segmentLength = end - segmentStart;
        if (segmentLength == 0 ||
            (segmentLength == 1 && path[segmentStart] == '.') ||
            (segmentLength == 2 &&
             path.compare(segmentStart, 2, "..") == 0)) {
            return false;
        }
        if (segmentEnd == std::string::npos) {
            break;
        }
        segmentStart = segmentEnd + 1;
    }
    return true;
}

std::string ResolveSiblingAssetPath(const std::string& manifestFile,
                                    const std::string& assetFile) {
    if (!IsSafeAssetPath(manifestFile) || !IsSafeAssetPath(assetFile)) {
        return {};
    }
    const size_t directoryEnd = manifestFile.find_last_of("/\\");
    if (directoryEnd == std::string::npos) {
        return assetFile;
    }
    return manifestFile.substr(0, directoryEnd + 1) + assetFile;
}

std::uint64_t ParseUnsigned(const std::string& text,
                            const std::string& key,
                            std::uint64_t fallback = 0) {
    const std::regex pattern(
        "\"" + key + "\"\\s*:\\s*(\\d+)");
    std::smatch match;
    if (std::regex_search(text, match, pattern)) {
        return std::stoull(match[1].str());
    }
    return fallback;
}

float ParseFloat(const std::string& text,
                 const std::string& key,
                 float fallback = 0.0f) {
    const std::regex pattern(
        "\"" + key + "\"\\s*:\\s*(-?(?:\\d+(?:\\.\\d*)?|\\.\\d+))");
    std::smatch match;
    if (std::regex_search(text, match, pattern)) {
        return std::stof(match[1].str());
    }
    return fallback;
}

std::string ParseString(const std::string& text,
                        const std::string& key) {
    const std::regex pattern(
        "\"" + key + "\"\\s*:\\s*\"([^\"]*)\"");
    std::smatch match;
    if (std::regex_search(text, match, pattern)) {
        return match[1].str();
    }
    return {};
}

}  // namespace

namespace My {

bool VegetationCatalog::LoadFromAssets(
    IAssetReader& assets,
    const std::string& catalogManifestFile) {
    if (!IsSafeAssetPath(catalogManifestFile)) {
        return false;
    }
    VegetationCatalog loaded;
    const std::string catalogText =
        assets.SyncOpenAndReadTextFileToString(catalogManifestFile.c_str());
    if (!loaded.LoadCatalogManifest(catalogText)) {
        return false;
    }

    for (const auto& [speciesId, entry] : loaded.m_Species) {
        if (!IsSafeAssetPath(entry.manifestFile)) {
            return false;
        }
        const std::string speciesText =
            assets.SyncOpenAndReadTextFileToString(entry.manifestFile.c_str());
        if (!loaded.LoadSpeciesManifest(speciesId, speciesText)) {
            return false;
        }
        auto& species = loaded.m_Species.at(speciesId);
        species.engineSceneFile =
            ResolveSiblingAssetPath(entry.manifestFile,
                                    species.engineSceneFile);
        if (species.engineSceneFile.empty()) {
            return false;
        }
    }

    m_Species = std::move(loaded.m_Species);
    return true;
}

bool VegetationCatalog::LoadCatalogManifest(const std::string& text) {
    if (text.empty()) {
        return false;
    }
    if (text.find("\"gefs.vegetation-catalog.v1\"") == std::string::npos) {
        return false;
    }

    const std::regex entryPattern(
        "\\{\\s*\"id\"\\s*:\\s*\"([^\"]+)\""
        "\\s*,\\s*\"manifest\"\\s*:\\s*\"([^\"]+)\"");
    std::unordered_map<std::string, VegetationSpecies> speciesEntries;
    for (std::sregex_iterator it(text.begin(), text.end(), entryPattern), end;
         it != end; ++it) {
        const std::string id = (*it)[1].str();
        const std::string manifestFile = (*it)[2].str();
        if (id.empty() || manifestFile.empty() ||
            speciesEntries.find(id) != speciesEntries.end()) {
            return false;
        }
        VegetationSpecies species;
        species.id = id;
        species.manifestFile = manifestFile;
        speciesEntries.emplace(id, std::move(species));
    }
    if (speciesEntries.empty()) {
        return false;
    }
    m_Species = std::move(speciesEntries);
    return true;
}

bool VegetationCatalog::LoadSpeciesManifest(const std::string& speciesId,
                                             const std::string& text) {
    if (speciesId.empty() || text.empty()) {
        return false;
    }
    if (text.find("\"gefs.vegetation.v1\"") == std::string::npos) {
        return false;
    }

    VegetationSpecies species;
    species.id = ParseString(text, "species");
    if (species.id.empty()) {
        species.id = speciesId;
    }
    if (species.id != speciesId) {
        return false;
    }
    const auto existing = m_Species.find(speciesId);
    if (existing != m_Species.end()) {
        species.manifestFile = existing->second.manifestFile;
    }
    species.engineSceneFile = ParseString(text, "engine_scene");
    try {
        species.seed = ParseUnsigned(text, "seed");
        species.height = ParseFloat(text, "height");
        species.radius = ParseFloat(text, "radius");
        const auto wind = ParseString(text, "wind");
        if (wind == "none") {
            species.wind = VegetationWindMode::kNone;
        } else if (wind == "trunk") {
            species.wind = VegetationWindMode::kTrunk;
        } else if (wind == "branch") {
            species.wind = VegetationWindMode::kBranch;
        } else if (wind == "leaf") {
            species.wind = VegetationWindMode::kLeaf;
        } else if (!wind.empty()) {
            return false;
        }

        const std::regex lodObjectPattern("\\{[^{}]*\"lod\"[^{}]*\\}");
        for (std::sregex_iterator it(text.begin(), text.end(), lodObjectPattern),
             end;
             it != end; ++it) {
            const std::string object = (*it)[0].str();
            if (object.find("\"lod\"") == std::string::npos) {
                continue;
            }
            VegetationLod lod;
            lod.lod = static_cast<uint32_t>(ParseUnsigned(object, "lod"));
            lod.file = ParseString(object, "file");
            lod.vertices = ParseUnsigned(object, "vertices");
            lod.triangles = ParseUnsigned(object, "triangles");
            lod.distance = ParseFloat(object, "distance");
            species.lods.push_back(std::move(lod));
        }
    } catch (const std::invalid_argument&) {
        return false;
    } catch (const std::out_of_range&) {
        return false;
    }

    if (species.height <= 0.0f || species.radius <= 0.0f ||
        !std::isfinite(species.height) || !std::isfinite(species.radius) ||
        species.lods.size() != 3) {
        return false;
    }
    for (size_t i = 0; i < species.lods.size(); ++i) {
        const auto& lod = species.lods[i];
        if (lod.lod != i || lod.file.empty() || lod.vertices == 0 ||
            lod.triangles == 0 || !std::isfinite(lod.distance) ||
            (i == 0 && lod.distance != 0.0f)) {
            return false;
        }
        if (i > 0 &&
            (lod.distance <= species.lods[i - 1].distance ||
             lod.vertices >= species.lods[i - 1].vertices ||
             lod.triangles >= species.lods[i - 1].triangles)) {
            return false;
        }
    }
    m_Species[speciesId] = std::move(species);
    return true;
}

const VegetationSpecies* VegetationCatalog::Find(
    const std::string& speciesId) const {
    const auto it = m_Species.find(speciesId);
    return it == m_Species.end() ? nullptr : &it->second;
}

uint32_t SelectVegetationLod(const VegetationSpecies& species,
                             float cameraDistance) {
    if (!std::isfinite(cameraDistance) || cameraDistance < 0.0f) {
        return 0;
    }
    std::uint32_t selected = 0;
    float selectedDistance = -1.0f;
    for (const auto& lod : species.lods) {
        if (lod.distance <= cameraDistance &&
            lod.distance > selectedDistance) {
            selected = lod.lod;
            selectedDistance = lod.distance;
        }
    }
    return selected;
}

bool BuildVegetationInstanceTransform(
    const VegetationPlacement& placement,
    std::array<float, 16>& transform) noexcept {
    if (!std::isfinite(placement.x) || !std::isfinite(placement.y) ||
        !std::isfinite(placement.z) || !std::isfinite(placement.scale) ||
        placement.scale <= 0.0f || !std::isfinite(placement.yawRadians)) {
        return false;
    }

    const float cosine = std::cos(placement.yawRadians);
    const float sine = std::sin(placement.yawRadians);
    const float scale = placement.scale;
    transform = {cosine * scale, 0.0f, -sine * scale, 0.0f,
                 0.0f, scale, 0.0f, 0.0f,
                 sine * scale, 0.0f, cosine * scale, 0.0f,
                 placement.x, placement.y, placement.z, 1.0f};
    return true;
}

bool BuildVegetationInstanceTransforms(
    const VegetationInstanceBatch& batch,
    std::vector<std::array<float, 16>>& transforms,
    std::string& error) {
    std::vector<std::array<float, 16>> result;
    result.reserve(batch.placements.size());
    for (size_t index = 0; index < batch.placements.size(); ++index) {
        const auto* placement = batch.placements[index];
        std::array<float, 16> transform{};
        if (!placement ||
            !BuildVegetationInstanceTransform(*placement, transform)) {
            error = "invalid vegetation instance at batch offset " +
                    std::to_string(index);
            return false;
        }
        result.push_back(transform);
    }
    transforms.swap(result);
    error.clear();
    return true;
}

std::vector<VegetationInstanceBatch> BatchVegetationInstances(
    const std::vector<VegetationPlacement>& placements,
    const VegetationCatalog& catalog,
    float cameraX,
    float cameraY,
    float cameraZ) {
    return BatchVegetationInstances(placements, catalog.Species(), cameraX,
                                    cameraY, cameraZ);
}

std::vector<VegetationInstanceBatch> BatchVegetationInstances(
    const std::vector<VegetationPlacement>& placements,
    const std::unordered_map<std::string, VegetationSpecies>& speciesById,
    float cameraX,
    float cameraY,
    float cameraZ) {
    struct BatchKey {
        std::string_view speciesId;
        std::string_view chunkId;
        uint32_t lod;

        bool operator==(const BatchKey&) const = default;
    };
    struct BatchKeyHash {
        size_t operator()(const BatchKey& key) const {
            size_t hash = std::hash<std::string_view>{}(key.speciesId);
            hash ^= std::hash<std::string_view>{}(key.chunkId) +
                    0x9e3779b9 + (hash << 6) + (hash >> 2);
            hash ^= std::hash<uint32_t>{}(key.lod) +
                    0x9e3779b9 + (hash << 6) + (hash >> 2);
            return hash;
        }
    };

    std::vector<VegetationInstanceBatch> batches;
    std::unordered_map<BatchKey, size_t, BatchKeyHash> batchIndices;
    for (const auto& placement : placements) {
        const auto species = speciesById.find(placement.speciesId);
        if (species == speciesById.end()) {
            continue;
        }
        const float dx = placement.x - cameraX;
        const float dy = placement.y - cameraY;
        const float dz = placement.z - cameraZ;
        const float distance = std::sqrt(dx * dx + dy * dy + dz * dz);
        const uint32_t lod = SelectVegetationLod(species->second, distance);

        const BatchKey key{placement.speciesId, placement.chunkId, lod};
        const auto [it, inserted] =
            batchIndices.try_emplace(key, batches.size());
        if (inserted) {
            batches.push_back(VegetationInstanceBatch{
                placement.speciesId, placement.chunkId, lod, {}});
        }
        batches[it->second].placements.push_back(&placement);
    }
    return batches;
}

bool PrepareVegetationFrameInstanceTransforms(
    Frame& frame,
    const std::unordered_map<std::string, VegetationSpecies>& species,
    const std::vector<VegetationPlacement>& placements,
    float cameraX,
    float cameraY,
    float cameraZ,
    std::string& error) {
    using Transform = std::array<float, 16>;

    for (const auto& placement : placements) {
        if (species.find(placement.speciesId) == species.end()) {
            error = "unknown vegetation species in placement: " +
                    placement.speciesId;
            return false;
        }
    }

    using LodTransforms =
        std::unordered_map<uint32_t, std::shared_ptr<std::vector<Transform>>>;
    std::unordered_map<std::string, LodTransforms> transformsBySpecies;
    for (const auto& batch :
         BatchVegetationInstances(placements, species, cameraX, cameraY,
                                  cameraZ)) {
        std::vector<Transform> batchTransforms;
        if (!BuildVegetationInstanceTransforms(batch, batchTransforms, error)) {
            return false;
        }
        auto& transforms =
            transformsBySpecies[batch.speciesId][batch.lod];
        if (!transforms) {
            transforms = std::make_shared<std::vector<Transform>>();
        }
        transforms->insert(transforms->end(), batchTransforms.begin(),
                           batchTransforms.end());
    }

    static const auto emptyTransforms =
        std::make_shared<const std::vector<Transform>>();
    std::vector<std::shared_ptr<const std::vector<Transform>>> batchSources;
    batchSources.reserve(frame.batchContexts.size());
    for (size_t batchIndex = 0; batchIndex < frame.batchContexts.size();
         ++batchIndex) {
        const auto& batch = frame.batchContexts[batchIndex];
        if (!batch || !batch->node) {
            error = "vegetation frame contains a draw batch without a node at " +
                    std::to_string(batchIndex);
            return false;
        }
        const auto& speciesId = batch->node->GetVegetationSpeciesId();
        if (speciesId.empty()) {
            batchSources.push_back(nullptr);
            continue;
        }

        const auto speciesTransforms = transformsBySpecies.find(speciesId);
        if (speciesTransforms == transformsBySpecies.end()) {
            batchSources.push_back(emptyTransforms);
            continue;
        }
        const auto lodTransforms =
            speciesTransforms->second.find(batch->meshLOD);
        batchSources.push_back(lodTransforms == speciesTransforms->second.end()
                                   ? emptyTransforms
                                   : lodTransforms->second);
    }

    frame.batchInstanceTransforms.swap(batchSources);
    error.clear();
    return true;
}

}  // namespace My
