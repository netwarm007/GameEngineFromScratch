#include <iostream>
#include <map>
#include <memory>
#include <string>

#include "ISceneManager.hpp"
#include "SceneGeometryNode.hpp"
#include "SelectionService.hpp"

using namespace My;
using namespace std;

namespace {
int g_failures = 0;

void Expect(bool condition, const char* what) {
    if (!condition) {
        cerr << "FAILED: " << what << endl;
        g_failures++;
    }
}

// root -> group -> widget, root -> lone; the LUT mirrors the tree.
class FakeScenes : _implements_ ISceneManager {
   public:
    FakeScenes() {
        m_Root = make_shared<BaseSceneNode>("root");
        m_Group = make_shared<SceneGeometryNode>("group");
        m_Widget = make_shared<SceneGeometryNode>("widget");
        m_Lone = make_shared<SceneGeometryNode>("lone");
        m_Group->AppendChild(static_pointer_cast<TreeNode>(m_Widget));
        m_Root->AppendChild(static_pointer_cast<TreeNode>(m_Group));
        m_Root->AppendChild(static_pointer_cast<TreeNode>(m_Lone));
        m_LUT["group"] = m_Group;
        m_LUT["widget"] = m_Widget;
        m_LUT["lone"] = m_Lone;
    }

    const shared_ptr<BaseSceneNode>& Root() const { return m_Root; }
    const shared_ptr<SceneGeometryNode>& Widget() const { return m_Widget; }
    void SetRevision(uint64_t revision) { m_Revision = revision; }

    int Initialize() override { return 0; }
    void Finalize() override {}
    void Tick() override {}
    int LoadScene(const char*) override { return 0; }
    uint64_t GetSceneRevision() const override { return m_Revision; }
    const shared_ptr<Scene> GetSceneForRendering() const override {
        return {};
    }
    const shared_ptr<Scene> GetSceneForPhysicalSimulation() const override {
        return {};
    }
    void ResetScene() override { ++m_Revision; }
    weak_ptr<BaseSceneNode> GetRootNode() const override { return m_Root; }
    weak_ptr<SceneGeometryNode> GetSceneGeometryNode(
        const string& name) const override {
        auto it = m_LUT.find(name);
        if (it != m_LUT.end()) return it->second;
        return {};
    }
    weak_ptr<SceneObjectGeometry> GetSceneGeometryObject(
        const string&) const override {
        return {};
    }

   private:
    shared_ptr<BaseSceneNode> m_Root;
    shared_ptr<SceneGeometryNode> m_Group;
    shared_ptr<SceneGeometryNode> m_Widget;
    shared_ptr<SceneGeometryNode> m_Lone;
    map<string, shared_ptr<SceneGeometryNode>> m_LUT;
    uint64_t m_Revision = 1;
};

// root -> parent -> dup(first), dup(second); the LUT keeps only the second
// node, the divergence the uniqueness validation must catch.
class DuplicateNameScenes : _implements_ ISceneManager {
   public:
    DuplicateNameScenes() {
        m_Root = make_shared<BaseSceneNode>("root");
        auto parent = make_shared<BaseSceneNode>("parent");
        m_First = make_shared<SceneGeometryNode>("dup");
        m_Second = make_shared<SceneGeometryNode>("dup");
        parent->AppendChild(static_pointer_cast<TreeNode>(m_First));
        parent->AppendChild(static_pointer_cast<TreeNode>(m_Second));
        m_Root->AppendChild(static_pointer_cast<TreeNode>(parent));
        m_LUT["dup"] = m_Second;  // parser keeps one entry per name
    }

    int Initialize() override { return 0; }
    void Finalize() override {}
    void Tick() override {}
    int LoadScene(const char*) override { return 0; }
    uint64_t GetSceneRevision() const override { return 1; }
    const shared_ptr<Scene> GetSceneForRendering() const override {
        return {};
    }
    const shared_ptr<Scene> GetSceneForPhysicalSimulation() const override {
        return {};
    }
    void ResetScene() override {}
    weak_ptr<BaseSceneNode> GetRootNode() const override { return m_Root; }
    weak_ptr<SceneGeometryNode> GetSceneGeometryNode(
        const string& name) const override {
        auto it = m_LUT.find(name);
        if (it != m_LUT.end()) return it->second;
        return {};
    }
    weak_ptr<SceneObjectGeometry> GetSceneGeometryObject(
        const string&) const override {
        return {};
    }

   private:
    shared_ptr<BaseSceneNode> m_Root;
    shared_ptr<SceneGeometryNode> m_First;
    shared_ptr<SceneGeometryNode> m_Second;
    map<string, shared_ptr<SceneGeometryNode>> m_LUT;
};
}  // namespace

int main() {
    FakeScenes scenes;
    const uint64_t revision = scenes.GetSceneRevision();

    // Key construction: nested node carries the root-relative parent path.
    const auto widgetKey =
        MakeSceneNodeKey(scenes, *scenes.Widget(), revision);
    Expect(widgetKey.has_value(), "widget key builds");
    if (widgetKey) {
        Expect(widgetKey->sceneRevision == revision, "key carries revision");
        Expect(widgetKey->name == "widget", "key carries node name");
        Expect(widgetKey->parentPath == "/group", "key carries parent path");
    }

    // Direct child of the scene root has an empty parent path.
    const auto loneKey = MakeSceneNodeKey(scenes, "lone", revision);
    Expect(loneKey.has_value(), "lone key builds by name");
    if (loneKey) {
        Expect(loneKey->parentPath == "", "root child has empty path");
    }

    // The scene root itself is not selectable.
    Expect(!MakeSceneNodeKey(scenes, *scenes.Root(), revision),
           "scene root rejected");

    // Resolution: current revision + matching path lands on the same node.
    if (widgetKey) {
        Expect(ResolveSceneNode(scenes, *widgetKey) == scenes.Widget(),
               "resolve returns the same node");

        SceneNodeKey wrongPath = *widgetKey;
        wrongPath.parentPath = "/absent";
        Expect(!ResolveSceneNode(scenes, wrongPath),
               "wrong path does not resolve");

        SceneNodeKey staleRevision = *widgetKey;
        staleRevision.sceneRevision = revision + 1;
        Expect(!ResolveSceneNode(scenes, staleRevision),
               "stale revision does not resolve");
    }

    SceneNodeKey unknownName;
    unknownName.sceneRevision = revision;
    unknownName.name = "ghost";
    Expect(!ResolveSceneNode(scenes, unknownName),
           "unknown name does not resolve");

    // Uniqueness: sibling duplicates (and LUT divergence) are rejected.
    DuplicateNameScenes duplicates;
    Expect(!MakeSceneNodeKey(duplicates, "dup", duplicates.GetSceneRevision()),
           "duplicate sibling names rejected");

    // Selection state machine (design section 5.4).
    SelectionService selection;
    selection.OnSceneRevision(revision);
    Expect(selection.GetObservedRevision() == revision,
           "observed revision recorded");
    if (widgetKey && loneKey) {
        Expect(selection.Select(*widgetKey), "select accepted");
        Expect(selection.IsSelected(*widgetKey), "selected key reports true");
        Expect(!selection.IsSelected(*loneKey), "other key reports false");

        SceneNodeKey foreign = *widgetKey;
        foreign.sceneRevision = revision + 7;
        Expect(!selection.Select(foreign), "foreign revision rejected");
        Expect(selection.IsSelected(*widgetKey),
               "rejected select keeps previous selection");

        Expect(selection.Select(*loneKey), "reselect replaces");
        Expect(!selection.IsSelected(*widgetKey), "previous key cleared");

        // A revision change clears selection and pending reveal state.
        selection.RequestReveal(*loneKey);
        selection.OnSceneRevision(revision + 1);
        Expect(!selection.GetSelection().has_value(),
               "revision change clears selection");
        Expect(!selection.ConsumeRevealRequest().has_value(),
               "revision change clears reveal request");

        SceneNodeKey fresh = *widgetKey;
        fresh.sceneRevision = revision + 1;
        Expect(selection.Select(fresh), "select after revision change");
        Expect(selection.IsSelected(fresh), "new revision selection holds");
        selection.Clear();
        Expect(!selection.GetSelection().has_value(), "clear empties selection");
    }

    // Reveal request is consumed exactly once.
    if (widgetKey) {
        selection.OnSceneRevision(revision);
        selection.RequestReveal(*widgetKey);
        const auto first = selection.ConsumeRevealRequest();
        Expect(first.has_value() && *first == *widgetKey,
               "reveal request delivered once");
        Expect(!selection.ConsumeRevealRequest().has_value(),
               "second consume is empty");
    }

    if (g_failures) {
        cerr << g_failures << " failure(s)" << endl;
        return 1;
    }
    cout << "SelectionService tests passed" << endl;
    return 0;
}
