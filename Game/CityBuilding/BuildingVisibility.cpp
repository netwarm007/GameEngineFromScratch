#include "BuildingVisibility.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <ranges>
#include <set>
#include <stdexcept>

using namespace My;

namespace {
using Point = BuildingVisibility::Point;
using Vec2 = std::array<double, 2>;
using Polygon = std::vector<Vec2>;
constexpr double kEpsilon = 1e-8;

template <size_t N>
bool ReadNumbers(std::istream& input, std::array<double, N>& values) {
    return std::ranges::all_of(values, [&](double& value) {
        return static_cast<bool>(input >> value) && std::isfinite(value);
    });
}

double Dot(const Point& a, const Point& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

template <size_t N, class Distance>
std::vector<std::array<double, N>> Clip(const std::vector<std::array<double, N>>& poly,
                                       Distance distance) {
    std::vector<std::array<double, N>> out;
    if (poly.empty()) return out;
    auto prev = poly.back();
    auto d0 = distance(prev);
    for (const auto& next : poly) {
        const auto d1 = distance(next);
        if ((d0 < 0) != (d1 < 0)) {
            std::array<double, N> crossing{};
            const auto t = d0 / (d0 - d1);
            for (size_t i = 0; i < N; ++i) crossing[i] = std::lerp(prev[i], next[i], t);
            out.push_back(crossing);
        }
        if (d1 >= 0) out.push_back(next);
        prev = next;
        d0 = d1;
    }
    return out;
}

double Side(const Vec2& a, const Vec2& b, const Vec2& p) {
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
}

double Area(const Polygon& poly) {
    double area = 0;
    for (size_t i = 1; i + 1 < poly.size(); ++i) area += Side(poly[0], poly[i], poly[i + 1]);
    return area;
}

Polygon Intersect(Polygon poly, const Polygon& window) {
    for (size_t i = 0; i < window.size() && !poly.empty(); ++i) {
        const auto& a = window[i];
        const auto& b = window[(i + 1) % window.size()];
        poly = Clip(poly, [&](const Vec2& p) { return Side(a, b, p); });
    }
    return poly;
}

bool Contains(const Polygon& outer, const Polygon& inner) {
    for (size_t i = 0; i < outer.size(); ++i) {
        const auto& a = outer[i];
        const auto& b = outer[(i + 1) % outer.size()];
        if (std::ranges::any_of(inner, [&](const auto& p) { return Side(a, b, p) < -kEpsilon; })) return false;
    }
    return true;
}
}  // namespace

BuildingVisibility::BuildingVisibility(const std::filesystem::path& path) {
    std::ifstream input(path);
    Read(input);
}

BuildingVisibility::BuildingVisibility(std::istream& input) {
    Read(input);
}

void BuildingVisibility::Read(std::istream& input) {
    std::string tag;
    int version;
    const auto invalid = [] { return std::runtime_error("Invalid GEFS visibility data"); };
    if (!(input >> tag >> version) || tag != "GEFS_VISIBILITY" || (version != 1 && version != 2)) throw invalid();
    std::set<std::string> names{"exterior"};
    while (input >> tag) {
        if (tag == "cell") {
            Cell cell{};
            if (!(input >> cell.name) || !names.insert(cell.name).second || !ReadNumbers(input, cell.low) ||
                !ReadNumbers(input, cell.high)) throw invalid();
            for (size_t k = 0; k < 3; ++k) if (cell.low[k] >= cell.high[k]) throw invalid();
            m_Cells.push_back(std::move(cell));
        } else if (tag == "portal") {
            Portal p{};
            if (!(input >> p.a >> p.b >> p.axis >> p.plane) || p.a == p.b ||
                p.a >= m_Cells.size() || p.b >= m_Cells.size() || p.axis < 0 || p.axis > 2 ||
                !std::isfinite(p.plane) || !ReadNumbers(input, p.bounds) ||
                p.bounds[0] >= p.bounds[2] || p.bounds[1] >= p.bounds[3]) throw invalid();
            const auto& inside = m_Cells[p.a != 0 ? p.a : p.b];
            const auto side = std::abs(inside.low[p.axis] - p.plane) < kEpsilon ? 1 : -1;
            if (side == -1 && std::abs(inside.high[p.axis] - p.plane) >= kEpsilon) throw invalid();
            p.sideA = p.a != 0 ? side : -side;
            m_Cells[p.a].portals.push_back(m_Portals.size());
            m_Cells[p.b].portals.push_back(m_Portals.size());
            m_Portals.push_back(std::move(p));
        } else if (tag == "blocker" || (tag == "blocker_z" && version >= 2)) {
            size_t index;
            Blocker box{};
            std::array<double, 4> pose;
            if (!(input >> index >> box.door) || index >= m_Portals.size() ||
                m_Portals[index].axis == 2 || !ReadNumbers(input, pose) ||
                (tag == "blocker_z" && (!(input >> box.slideZ) || !std::isfinite(box.slideZ))) ||
                !ReadNumbers(input, box.low) ||
                !ReadNumbers(input, box.high)) throw invalid();
            for (size_t k = 0; k < 3; ++k) if (box.low[k] >= box.high[k]) throw invalid();
            box.pivotX = pose[0];
            box.pivotY = pose[1];
            box.slide = pose[2];
            box.turn = pose[3];
            m_Portals[index].blockers.push_back(std::move(box));
        } else if (tag == "batch") {
            std::string chunk, mesh;
            size_t count;
            if (!(input >> chunk >> mesh >> count) || count == 0 || count > m_Cells.size()) throw invalid();
            std::vector<size_t> cells(count);
            for (auto& index : cells) if (!(input >> index) || index >= m_Cells.size()) throw invalid();
            auto& owners = m_ChunkCells[chunk];
            owners.insert(owners.end(), cells.begin(), cells.end());
            if (!m_Batches.emplace(std::pair{chunk, mesh}, std::move(cells)).second) throw invalid();
        } else {
            throw invalid();
        }
    }
    if (!input.eof() || m_Cells.size() == 1) throw invalid();
    for (auto& [chunk, owners] : m_ChunkCells) {
        std::ranges::sort(owners);
        owners.erase(std::unique(owners.begin(), owners.end()), owners.end());
    }
}

std::vector<BuildingVisibility::Rect> BuildingVisibility::Openings(const Portal& portal,
                                                                const Point& eye, const DoorState& doorState) {
    std::vector<Rect> open{portal.bounds};
    for (const auto& box : portal.blockers) {
        const auto amount = doorState(box.door);
        if (!amount || !std::isfinite(*amount)) continue;
        const double cos = std::cos(box.turn * *amount), sin = std::sin(box.turn * *amount);
        const double plane = portal.axis == 0 ? box.pivotX : box.pivotY;
        const double depth = plane - eye[portal.axis];
        if (std::abs(depth) < kEpsilon) continue;
        const double scale = (portal.plane - eye[portal.axis]) / depth;
        if (scale <= 0) continue;
        const auto move = [&](double x, double y) -> Vec2 {
            x -= box.pivotX;
            y -= box.pivotY;
            return {box.pivotX + cos * x - sin * y + box.slide * *amount,
                    box.pivotY + sin * x + cos * y};
        };
        const std::array corners{move(box.low[0], box.low[1]), move(box.high[0], box.low[1]),
                                 move(box.high[0], box.high[1]), move(box.low[0], box.high[1])};
        double left = std::numeric_limits<double>::infinity(), right = -left;
        const auto u = 1 - portal.axis;
        // A slice at the closed leaf plane finds gaps without treating off-plane doors as walls.
        for (size_t i = 0; i < corners.size(); ++i) {
            const auto& a = corners[i];
            const auto& b = corners[(i + 1) % corners.size()];
            const auto d0 = a[portal.axis] - plane;
            const auto d1 = b[portal.axis] - plane;
            if (std::abs(d0) < kEpsilon) {
                left = std::min(left, a[u]);
                right = std::max(right, a[u]);
            }
            if ((d0 < 0) != (d1 < 0)) {
                const double hit = std::lerp(a[u], b[u], d0 / (d0 - d1));
                left = std::min(left, hit);
                right = std::max(right, hit);
            }
        }
        if (right <= left) continue;
        left = eye[u] + (left - eye[u]) * scale;
        right = eye[u] + (right - eye[u]) * scale;
        const double bottom = eye[2] + (box.low[2] + box.slideZ * *amount - eye[2]) * scale;
        const double top = eye[2] + (box.high[2] + box.slideZ * *amount - eye[2]) * scale;
        std::vector<Rect> remaining;
        for (const auto& [a, b, c, d] : open) {
            const double x = std::max(a, left), y = std::max(b, bottom);
            const double u1 = std::min(c, right), v = std::min(d, top);
            if (x >= u1 || y >= v) {
                remaining.push_back({a, b, c, d});
                continue;
            }
            for (auto rect : {Rect{a, b, x, d}, Rect{u1, b, c, d}, Rect{x, b, u1, y}, Rect{x, v, u1, d}}) {
                if (rect[0] < rect[2] && rect[1] < rect[3]) remaining.push_back(rect);
            }
        }
        open = std::move(remaining);
    }
    return open;
}

BuildingVisibility::Mask BuildingVisibility::VisibleCells(const View& view, const DoorState& doorState) const {
    const auto all = [&] { return Mask(m_Cells.size(), true); };
    if (!(view.tanHorizontal > 0 && view.tanVertical > 0)) return all();
    Mask visible(m_Cells.size());
    const Polygon full{{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
    struct Visit { size_t cell, incoming; Polygon window; };
    std::vector<Visit> pending;
    std::vector<std::vector<Polygon>> reached(m_Cells.size());
    const auto add = [&](size_t cell, size_t incoming, const Polygon& window) {
        auto& windows = reached[cell];
        if (std::ranges::any_of(windows, [&](const auto& outer) { return Contains(outer, window); })) return;
        windows.push_back(window);
        visible[cell] = true;
        pending.push_back({cell, incoming, window});
    };
    for (size_t i = 1; i < m_Cells.size(); ++i) {
        const auto& cell = m_Cells[i];
        bool inside = true;
        for (size_t k = 0; k < 3; ++k) {
            if (view.eye[k] < cell.low[k] - kEpsilon || view.eye[k] > cell.high[k] + kEpsilon) inside = false;
        }
        if (inside) add(i, m_Portals.size(), full);
    }
    if (pending.empty()) add(0, m_Portals.size(), full);
    for (const auto& portal : m_Portals) {
        if (portal.a != 0 && portal.b != 0) continue;
        const int u = portal.axis == 0 ? 1 : 0, v = portal.axis == 2 ? 1 : 2;
        if (std::abs(view.eye[portal.axis] - portal.plane) < kEpsilon &&
            view.eye[u] >= portal.bounds[0] && view.eye[u] <= portal.bounds[2] &&
            view.eye[v] >= portal.bounds[1] && view.eye[v] <= portal.bounds[3]) {
            add(0, m_Portals.size(), full);
            break;
        }
    }

    std::vector<std::optional<std::vector<Polygon>>> projected(m_Portals.size());
    size_t visited = 0;
    while (!pending.empty()) {
        if (++visited > 2048) return all();
        auto [cell, incoming, window] = std::move(pending.back());
        pending.pop_back();
        for (const auto index : m_Cells[cell].portals) {
            if (index == incoming) continue;
            const auto& portal = m_Portals[index];
            const auto next = portal.a == cell ? portal.b : portal.a;
            const auto side = portal.a == cell ? portal.sideA : -portal.sideA;
            // A ray can only cross this plane from the side containing its eye.
            if (side * (view.eye[portal.axis] - portal.plane) < -kEpsilon) continue;
            auto& cache = projected[index];
            if (!cache) {
                cache.emplace();
                const int u = portal.axis == 0 ? 1 : 0, v = portal.axis == 2 ? 1 : 2;
                for (const auto& [a, b, c, d] : Openings(portal, view.eye, doorState)) {
                    std::vector<Point> camera;
                    for (const auto& xy : {Vec2{a, b}, Vec2{c, b}, Vec2{c, d}, Vec2{a, d}}) {
                        Point p{};
                        p[portal.axis] = portal.plane;
                        p[u] = xy[0];
                        p[v] = xy[1];
                        for (size_t k = 0; k < 3; ++k) p[k] -= view.eye[k];
                        camera.push_back({Dot(view.right, p), Dot(view.up, p), Dot(view.forward, p)});
                    }
                    Polygon poly;
                    for (const auto& p : Clip(camera, [](const Point& p) { return p[2] - 1e-5; })) {
                        poly.push_back({p[0] / (p[2] * view.tanHorizontal), p[1] / (p[2] * view.tanVertical)});
                    }
                    if (Area(poly) < 0) std::ranges::reverse(poly);
                    poly = Intersect(std::move(poly), full);
                    if (Area(poly) > kEpsilon) cache->push_back(std::move(poly));
                }
            }
            for (const auto& poly : *cache) {
                auto region = Intersect(poly, window);
                if (Area(region) > kEpsilon) add(next, index, region);
            }
        }
    }
    return visible;
}

const std::vector<size_t>* BuildingVisibility::BatchCells(const std::string& chunk, const std::string& name) const {
    const auto match = m_Batches.find({chunk, name});
    return match == m_Batches.end() ? nullptr : &match->second;
}

bool BuildingVisibility::BatchVisible(const std::string& chunk, const std::string& name, const Mask& visible) const {
    const auto* cells = BatchCells(chunk, name);
    return !cells || visible.size() != m_Cells.size() ||
           std::ranges::any_of(*cells, [&](size_t index) { return visible[index]; });
}

std::optional<size_t> BuildingVisibility::FindCell(std::string_view name) const {
    const auto it = std::ranges::find(m_Cells, name, &Cell::name);
    if (it == m_Cells.end()) return std::nullopt;
    return static_cast<size_t>(it - m_Cells.begin());
}

int BuildingVisibility::DetailPriority(const std::string& chunk, const View& view, const Mask& visible,
                                       const DoorState& doorState) const {
    const auto owners = m_ChunkCells.find(chunk);
    if (owners == m_ChunkCells.end() || visible.size() != m_Cells.size() ||
        !(view.tanHorizontal > 0 && view.tanVertical > 0) ||
        std::ranges::all_of(visible, [](bool cell) { return cell; })) return 0;
    for (const auto cell : owners->second) if (cell && visible[cell]) return 2;
    for (const auto cell : owners->second) {
        if (!cell) continue;
        for (const auto index : m_Cells[cell].portals) {
            const auto& portal = m_Portals[index];
            const auto neighbor = portal.a == cell ? portal.b : portal.a;
            if (!neighbor || !visible[neighbor]) continue;
            const int side = portal.a == neighbor ? portal.sideA : -portal.sideA;
            if (side * (view.eye[portal.axis] - portal.plane) < -kEpsilon) continue;
            const int u = portal.axis == 0 ? 1 : 0, v = portal.axis == 2 ? 1 : 2;
            if (std::ranges::any_of(portal.blockers, [&](const Blocker& blocker) {
                    return !(doorState(blocker.door).value_or(0) > 0);
                })) continue;
            for (const auto& aperture : Openings(portal, view.eye, doorState)) {
                Point offset{};
                offset[portal.axis] = portal.plane - view.eye[portal.axis];
                offset[u] = std::clamp(view.eye[u], aperture[0], aperture[2]) - view.eye[u];
                offset[v] = std::clamp(view.eye[v], aperture[1], aperture[3]) - view.eye[v];
                constexpr double distanceSquared = 3. * 3.;
                if (Dot(offset, offset) <= distanceSquared && Dot(offset, view.forward) >= -kEpsilon) {
                    return 1;
                }
            }
        }
    }
    return 0;
}
