#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace My {

class BaseSceneNode;
class ISceneManager;

// Stable selection identity (scene-object-picking design section 5.2): the
// scene revision plus the node's name and its root-relative parent path.
// The path is the design's fallback stable id (the parser assigns no node
// ids); pointers and draw-batch indices are never part of the key.
struct SceneNodeKey {
    uint64_t sceneRevision = 0;
    std::string name;
    // Ancestor path below the scene root, "/a/b"; "" = child of the root.
    std::string parentPath;

    friend bool operator==(const SceneNodeKey&,
                           const SceneNodeKey&) = default;
};

// Build the key for `node` under `sceneRevision`. Uniqueness validation
// (design section 5.2): the built path is re-resolved from the scene root
// and must land on the node's parent, so a LUT/tree divergence (duplicate
// sibling names) yields nullopt instead of a key that cannot be resolved
// later. The scene root itself is not selectable.
std::optional<SceneNodeKey> MakeSceneNodeKey(const ISceneManager& scene,
                                             const BaseSceneNode& node,
                                             uint64_t sceneRevision);

// LUT name lookup followed by the same validation; nullopt when the name is
// absent or the path diverges.
std::optional<SceneNodeKey> MakeSceneNodeKey(const ISceneManager& scene,
                                             const std::string& nodeName,
                                             uint64_t sceneRevision);

// Resolve a key against the live scene: the revision must be current, the
// name must resolve, and its root-relative path must match. Returns nullptr
// for stale or diverged keys.
std::shared_ptr<BaseSceneNode> ResolveSceneNode(const ISceneManager& scene,
                                                 const SceneNodeKey& key);

// Owns the single-selection state, the observed scene revision and the tree
// reveal request (design sections 5.1/5.4). Pure state: picking and key
// resolution stay in the provider/owner layers.
class SelectionService {
   public:
    // Owner hook, normally once per frame: a revision change clears the
    // selection and any pending reveal request (design section 5.4).
    void OnSceneRevision(uint64_t revision);
    [[nodiscard]] uint64_t GetObservedRevision() const {
        return m_ObservedRevision;
    }

    // Accepts only keys stamped with the observed revision; stale keys are
    // rejected and the current selection is replaced.
    bool Select(const SceneNodeKey& key);
    void Clear();

    [[nodiscard]] bool IsSelected(const SceneNodeKey& key) const;
    [[nodiscard]] const std::optional<SceneNodeKey>& GetSelection() const {
        return m_Selection;
    }

    // Reveal request for the tree UI: set by a pick, consumed exactly once.
    void RequestReveal(const SceneNodeKey& key);
    [[nodiscard]] std::optional<SceneNodeKey> ConsumeRevealRequest();

   private:
    uint64_t m_ObservedRevision = 0;
    std::optional<SceneNodeKey> m_Selection;
    std::optional<SceneNodeKey> m_RevealRequest;
};

}  // namespace My
