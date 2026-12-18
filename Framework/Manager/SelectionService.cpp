#include "SelectionService.hpp"

#include <algorithm>
#include <vector>

#include "BaseSceneNode.hpp"
#include "ISceneManager.hpp"

using namespace My;

namespace {

// Ancestor names of `node` below the scene root, outermost first. The root
// itself is excluded so the path does not depend on the root's name.
std::vector<std::string> AncestorsBelowRoot(const BaseSceneNode& node) {
    std::vector<std::string> segments;
    const TreeNode* current = node.GetParent();
    while (current && current->GetParent()) {
        segments.push_back(
            static_cast<const BaseSceneNode*>(current)->GetName());
        current = current->GetParent();
    }
    // segments were collected innermost-first
    std::reverse(segments.begin(), segments.end());
    return segments;
}

std::string JoinPath(const std::vector<std::string>& segments) {
    std::string path;
    for (const auto& segment : segments) {
        path += '/';
        path += segment;
    }
    return path;
}

// Walk `parentPath` from the scene root and return the reached node, or
// nullptr when any segment fails to resolve.
const BaseSceneNode* ResolveParentPath(const ISceneManager& scene,
                                       const std::string& parentPath) {
    auto root = scene.GetRootNode().lock();
    if (!root) return nullptr;
    const BaseSceneNode* current = root.get();
    size_t begin = 0;
    if (!parentPath.empty() && parentPath.front() == '/') begin = 1;
    while (begin < parentPath.size()) {
        const size_t end = parentPath.find('/', begin);
        const std::string segment =
            parentPath.substr(begin, end == std::string::npos
                                         ? std::string::npos
                                         : end - begin);
        const auto children = current->GetChildNodes();
        const BaseSceneNode* next = nullptr;
        for (const auto& child : children) {
            if (child->GetName() == segment) {
                next = child.get();
                break;
            }
        }
        if (!next) return nullptr;
        current = next;
        if (end == std::string::npos) break;
        begin = end + 1;
    }
    return current;
}

}  // namespace

std::optional<SceneNodeKey> My::MakeSceneNodeKey(const ISceneManager& scene,
                                                 const BaseSceneNode& node,
                                                 uint64_t sceneRevision) {
    if (!node.GetParent()) {
        return std::nullopt;  // the scene root is not selectable
    }
    // Uniqueness validation (design section 5.2), three conditions:
    // (a) sibling names are unique - two same-name siblings would produce
    // identical keys;
    const auto* parent = static_cast<const BaseSceneNode*>(node.GetParent());
    const auto siblings = parent->GetChildNodes();
    size_t nameMatches = 0;
    for (const auto& sibling : siblings) {
        if (sibling->GetName() == node.GetName()) ++nameMatches;
    }
    if (nameMatches != 1) return std::nullopt;
    // (b) the name lookup resolves back to this node, so name-based
    // resolution cannot select a different node;
    if (scene.GetSceneGeometryNode(node.GetName()).lock().get() != &node) {
        return std::nullopt;
    }
    // (c) the built path re-resolves from this scene's root to the node's
    // parent, so the key is resolvable in the live scene (an orphan
    // subtree or a LUT/tree divergence fails here).
    const auto segments = AncestorsBelowRoot(node);
    const std::string parentPath = JoinPath(segments);
    if (ResolveParentPath(scene, parentPath) != node.GetParent()) {
        return std::nullopt;
    }
    return SceneNodeKey{sceneRevision, node.GetName(), parentPath};
}

std::optional<SceneNodeKey> My::MakeSceneNodeKey(const ISceneManager& scene,
                                                 const std::string& nodeName,
                                                 uint64_t sceneRevision) {
    const auto node = scene.GetSceneGeometryNode(nodeName).lock();
    if (!node) return std::nullopt;
    return MakeSceneNodeKey(scene, *node, sceneRevision);
}

std::shared_ptr<BaseSceneNode> My::ResolveSceneNode(
    const ISceneManager& scene, const SceneNodeKey& key) {
    if (key.sceneRevision != scene.GetSceneRevision()) return nullptr;
    const auto node = scene.GetSceneGeometryNode(key.name).lock();
    if (!node) return nullptr;
    if (JoinPath(AncestorsBelowRoot(*node)) != key.parentPath) return nullptr;
    return node;
}

void SelectionService::OnSceneRevision(uint64_t revision) {
    if (revision == m_ObservedRevision) return;
    m_ObservedRevision = revision;
    m_Selection.reset();
    m_RevealRequest.reset();
}

bool SelectionService::Select(const SceneNodeKey& key) {
    if (key.sceneRevision != m_ObservedRevision) return false;
    m_Selection = key;
    return true;
}

void SelectionService::Clear() {
    m_Selection.reset();
    m_RevealRequest.reset();
}

bool SelectionService::IsSelected(const SceneNodeKey& key) const {
    return m_Selection && *m_Selection == key;
}

void SelectionService::RequestReveal(const SceneNodeKey& key) {
    m_RevealRequest = key;
}

std::optional<SceneNodeKey> SelectionService::ConsumeRevealRequest() {
    std::optional<SceneNodeKey> request = std::move(m_RevealRequest);
    m_RevealRequest.reset();
    return request;
}
