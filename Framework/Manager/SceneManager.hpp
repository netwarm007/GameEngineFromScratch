#pragma once
#include "IAssetReader.hpp"
#include "ISceneManager.hpp"
#include "ISceneParser.hpp"
#include "ISceneResourceLoader.hpp"
#include "geommath.hpp"

namespace My {
class SceneManager : _implements_ ISceneManager {
   public:
    SceneManager(IAssetReader& assets, ISceneParser& parser,
                 ISceneResourceLoader& resources)
        : m_Assets(assets), m_Parser(parser), m_Resources(resources) {}
    ~SceneManager() override;

    int Initialize() override;
    void Finalize() override;

    void Tick() override;

    int LoadScene(const char* scene_file_name) override;
    int LoadVegetationSpecies(const char* catalog_file_name,
                              const char* species_id) override;
    // The caller supplies a fully prepared scene; publication does not load assets.
    void PublishScene(std::shared_ptr<Scene> scene);

    uint64_t GetSceneRevision() const override { return m_nSceneRevision; }

    const std::shared_ptr<Scene> GetSceneForRendering() const override;
    const std::shared_ptr<Scene> GetSceneForPhysicalSimulation() const override;

    void ResetScene() override;

    std::weak_ptr<BaseSceneNode> GetRootNode() const override;
    std::weak_ptr<SceneGeometryNode> GetSceneGeometryNode(
        const std::string& name) const override;
    std::weak_ptr<SceneObjectGeometry> GetSceneGeometryObject(
        const std::string& key) const override;

   protected:
    std::shared_ptr<Scene> m_pScene;
    uint64_t m_nSceneRevision = 0;

   private:
    IAssetReader& m_Assets;
    ISceneParser& m_Parser;
    ISceneResourceLoader& m_Resources;
};
}  // namespace My
