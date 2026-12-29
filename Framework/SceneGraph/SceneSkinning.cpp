#include "SceneSkinning.hpp"

#include <cmath>

#include "Scene.hpp"

using namespace My;

Matrix4X4f My::GetSceneNodeWorldTransform(const BaseSceneNode& node) {
    auto result = *node.GetCalculatedTransform();
    auto* parent = node.GetParent();
    while (parent) {
        const auto* sceneParent = dynamic_cast<const BaseSceneNode*>(parent);
        if (sceneParent) result = result * *sceneParent->GetCalculatedTransform();
        parent = parent->GetParent();
    }
    return result;
}

bool My::DeformSkin(const Scene& scene, const SceneGeometryNode& node,
                    const SceneObjectMesh& mesh, SkinnedVertexStreams& output,
                    std::string& error) {
    const auto* skin = mesh.GetSkin();
    if (!skin) {
        error = "mesh has no skin";
        return false;
    }
    if (skin->boneNames.empty() || skin->inverseBoneBinds.size() != skin->boneNames.size()) {
        error = "invalid skin skeleton";
        return false;
    }
    auto inverseMeshWorld = GetSceneNodeWorldTransform(node);
    if (!InverseMatrix4X4f(inverseMeshWorld)) {
        error = "skinned mesh world transform is singular";
        return false;
    }
    std::vector<Matrix4X4f> palette;
    palette.reserve(skin->boneNames.size());
    for (size_t i = 0; i < skin->boneNames.size(); ++i) {
        const auto it = scene.BoneNodes.find(skin->boneNames[i]);
        const auto bone = it == scene.BoneNodes.end() ? nullptr : it->second.lock();
        if (!bone) {
            error = "missing skin bone " + skin->boneNames[i];
            return false;
        }
        palette.push_back(skin->meshBind * skin->inverseBoneBinds[i] *
                          GetSceneNodeWorldTransform(*bone) * inverseMeshWorld);
    }
    const auto vertexCount = mesh.GetVertexCount();
    if (skin->boneCounts.size() != vertexCount) {
        error = "skin vertex count differs from mesh";
        return false;
    }
    output.attributes.clear();
    output.attributes.resize(mesh.GetVertexPropertiesCount());
    bool hasPositions = false;
    bool hasNormals = false;
    for (size_t i = 0; i < output.attributes.size(); ++i) {
        const auto& array = mesh.GetVertexPropertyArray(i);
        const auto& name = array.GetAttributeName();
        if (name != "position" && name != "normal" && name != "tangent") continue;
        // Tangent may be float4 (glTF handedness w) or legacy float3; position
        // and normal stay float3.
        const auto type = array.GetDataType();
        const bool tangent4 =
            name == "tangent" && type == VertexDataType::kVertexDataTypeFloat4;
        if ((type != VertexDataType::kVertexDataTypeFloat3 && !tangent4) ||
            array.GetVertexCount() != vertexCount || !array.GetData()) {
            error = "unsupported skinned vertex stream " + name;
            return false;
        }
        hasPositions |= name == "position";
        hasNormals |= name == "normal";
        output.attributes[i].resize(vertexCount * (tangent4 ? 4 : 3));
    }
    if (!hasPositions) {
        error = "skinned mesh has no position stream";
        return false;
    }

    size_t offset = 0;
    for (size_t vertex = 0; vertex < vertexCount; ++vertex) {
        Matrix4X4f blended;
        float weightSum = 0.0f;
        for (size_t j = 0; j < skin->boneCounts[vertex]; ++j) {
            const auto index = offset + j;
            if (index >= skin->boneWeights.size() ||
                index >= skin->boneIndices.size() ||
                skin->boneIndices[index] >= palette.size()) {
                error = "invalid skin influence";
                return false;
            }
            const auto weight = skin->boneWeights[index];
            if (!std::isfinite(weight) || weight < 0.0f) {
                error = "invalid skin weight";
                return false;
            }
            weightSum += weight;
            const auto& matrix = palette[skin->boneIndices[index]];
            for (size_t row = 0; row < 4; ++row)
                for (size_t column = 0; column < 4; ++column)
                    blended[row][column] += matrix[row][column] * weight;
        }
        offset += skin->boneCounts[vertex];
        if (!std::isfinite(weightSum) || std::abs(weightSum - 1.0f) > 1e-4f) {
            error = "skin weights are not normalized";
            return false;
        }
        Matrix3X3f inverseTranspose;
        if (hasNormals) {
            Matrix3X3f normalMatrix;
            for (size_t row = 0; row < 3; ++row)
                for (size_t column = 0; column < 3; ++column)
                    normalMatrix[row][column] = blended[row][column];
            if (!InverseMatrix3X3f(normalMatrix)) {
                error = "singular blended skin transform";
                return false;
            }
            Transpose(inverseTranspose, normalMatrix);
        }

        for (size_t i = 0; i < output.attributes.size(); ++i) {
            auto& target = output.attributes[i];
            if (target.empty()) continue;
            const auto& array = mesh.GetVertexPropertyArray(i);
            const auto& name = array.GetAttributeName();
            const size_t components = target.size() / vertexCount;
            const auto* source =
                static_cast<const float*>(array.GetData()) + vertex * components;
            for (size_t column = 0; column < 3; ++column) {
                float value = name == "position" ? blended[3][column] : 0.0f;
                for (size_t row = 0; row < 3; ++row) {
                    value += source[row] * (name == "normal" ? inverseTranspose[row][column]
                                                              : blended[row][column]);
                }
                if (!std::isfinite(value)) {
                    error = "non-finite skinned vertex";
                    return false;
                }
                target[vertex * components + column] = value;
            }
            if (components == 4) {
                // Tangent handedness (glTF bitangent sign) is invariant under
                // skinning; pass w through unchanged.
                target[vertex * components + 3] = source[3];
            }
        }
    }
    if (offset != skin->boneIndices.size() || offset != skin->boneWeights.size()) {
        error = "skin influence count mismatch";
        return false;
    }
    return true;
}
