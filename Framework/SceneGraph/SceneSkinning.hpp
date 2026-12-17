#pragma once

#include <string>
#include <vector>

#include "geommath.hpp"

namespace My {
class BaseSceneNode;
class Scene;
class SceneGeometryNode;
class SceneObjectMesh;

struct SkinnedVertexStreams {
    std::vector<std::vector<float>> attributes;
};

Matrix4X4f GetSceneNodeWorldTransform(const BaseSceneNode& node);
bool DeformSkin(const Scene& scene, const SceneGeometryNode& node,
                const SceneObjectMesh& mesh, SkinnedVertexStreams& output,
                std::string& error);
}  // namespace My
