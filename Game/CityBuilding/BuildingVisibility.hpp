#pragma once

#include <array>
#include <filesystem>
#include <functional>
#include <iosfwd>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace My {
class BuildingVisibility {
   public:
    using Point = std::array<double, 3>;
    using Mask = std::vector<bool>;
    using DoorState = std::function<std::optional<double>(const std::string&)>;
    struct View {
        Point eye, forward, right, up;
        double tanHorizontal, tanVertical;
    };

    explicit BuildingVisibility(const std::filesystem::path& path);
    explicit BuildingVisibility(std::istream& input);
    Mask VisibleCells(const View& view, const DoorState& doorState) const;
    bool BatchVisible(const std::string& chunk, const std::string& name, const Mask& visible) const;
    const std::vector<size_t>* BatchCells(const std::string& chunk, const std::string& name) const;
    // Visible owners rank ahead of owners one open interior portal away.
    int DetailPriority(const std::string& chunk, const View& view, const Mask& visible,
                       const DoorState& doorState) const;
    size_t CellCount() const { return m_Cells.size(); }
    const std::string& CellName(size_t index) const { return m_Cells.at(index).name; }
    std::optional<size_t> FindCell(std::string_view name) const;

   private:
    using Rect = std::array<double, 4>;
    struct Cell {
        std::string name;
        Point low, high;
        std::vector<size_t> portals;
    };
    void Read(std::istream& input);
    struct Blocker {
        std::string door;
        double pivotX, pivotY, slide, turn, slideZ;
        Point low, high;
    };
    struct Portal {
        size_t a, b;
        int axis;
        int sideA;
        double plane;
        Rect bounds;
        std::vector<Blocker> blockers;
    };
    static std::vector<Rect> Openings(const Portal& portal, const Point& eye, const DoorState& doorState);
    std::vector<Cell> m_Cells{{"exterior", {}, {}, {}}};
    std::vector<Portal> m_Portals;
    std::map<std::pair<std::string, std::string>, std::vector<size_t>> m_Batches;
    std::map<std::string, std::vector<size_t>> m_ChunkCells;
};
}  // namespace My
