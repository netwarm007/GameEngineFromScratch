#pragma once

#include <cstdint>

namespace My {
inline uint32_t InteriorMapAllFloorMask(int floors) {
    if (floors <= 0) return 0;
    return floors >= 32 ? 0xffffffffu : ((uint32_t{1} << floors) - 1u);
}

inline uint32_t InteriorMapVisibleFloorMask(uint32_t floorMask, uint32_t residentFloorMask) {
    return floorMask & ~residentFloorMask;
}
}  // namespace My
