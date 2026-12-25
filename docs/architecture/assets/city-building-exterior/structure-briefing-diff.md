# Structure briefing diff — appearance-authority (2026-12-25)

Scope: appearance seat re-design executed against the locked structure brief.
Input consumed: `structure-brief.json`, `structure-brief.md`,
`structure-brief.lock.json` only. No structure values were edited.

## 1. Lock verification (pre-change)

All SHA-256 hashes in `structure-brief.lock.json` were recomputed and match:

| File | SHA-256 |
| --- | --- |
| `structure-brief.md` | `aab27d88a4e0dcf289e0061ff3dcdce5d1526870a9b8f3eaa26271ec1394f556` |
| `structure-brief.json` | `bff7f41bc24a3a41262095c62b9fbc8639a4ea0c6d4ecc55dd023e3ef84df22c` |
| `scripts/city_building/layout.py` (pre-change) | `80fb0f5bd674d0e746c9e1940b9f5e1844efd9a550b6a210cb8bd2e306d40b3a` |
| `scripts/city_building/export.py` | `156a997f1dfa936e78bac57e20a4c7e04b65fdba349502b7161d8796d2c51ca3` |
| `scripts/city_building/metadata.py` | `45077ba5f65fa20ac3180946a7781fc430396ff60d22f7c24a32ff02c8daddb8` |
| `scripts/city_building/walkup_interior.py` | `86e5a2ecbd3eb9364c0c246cedb7b0b89ac562b3521bf0c26ee2f48613efa978` |
| `docs/architecture/procedural-city-building.md` | `5761ab4c88d28413ef446463008ee06edd60841f56093368d1ce9c412166f7bd` |
| `docs/architecture/assets/city-building-exterior/style-card.md` (pre-change) | `730c473ff60595e0a28ae7af6ce678ae027515beaf3b107fbdeb93853a6b53fb` |

## 2. Locked structure fields — unchanged (verified by tests + package audit)

- Footprint `14.4 × 15.6 m`; `4` storeys × `3.0 m`; elevations `0/3/6/9`; eave `12.0 m`.
- Core `x 5.45–8.95`, stair `x 7.15–8.95 / y 8.0–13.6`; no added columns/beams.
- Front window centres `[1.60, 5.05, 9.10, 12.55]`, openings `1.25 × 1.65 m`,
  sill `0.90 m`, head `2.55 m` on all four storeys.
- Entrance axis `7.20 m`, clear opening `1.90 × 2.50 m` (`x 6.25–8.15`);
  leaf `1.10 × 2.20 m`; recess unchanged.
- Rear windows `2.725 / 7.200 / 11.675`; side exhaust vents unchanged.
- Central blind relief `0.55 × 1.85 m` at `x = 7.20 m` on floors 2–4; three
  `roof_seam` vertical bars at `x = 7.04 / 7.20 / 7.36`; no wall cut.
- Roof `shallow_hip_standing_seam`: eave `12.0`, ridge `14.24`, rise `2.24`,
  overhang `0.45`, pitch `16.02°`, two `0.80 × 1.10 m` skylights.
- Room/unit footprints, doors, 10 routes, collision classification, vegetation
  placements and no-collision proxy unchanged.

## 3. Appearance-only additions/changes (accepted)

| Area | Change | Source | Lock check |
| --- | --- | --- | --- |
| Warm sandstone brick | colour `(0.80,0.60,0.43)`, mortar `(0.86,0.77,0.61)`, contrast `1.40`, extra UV repeat `(0.92,0.86) m` | `scripts/city_building/appearance.py` | material only |
| Limestone trim | colour `(0.96,0.85,0.70)`; upper belts floors 2–4 changed to `limestone` 0.09 m high / 0.03 m projection | `appearance.py`, `layout.py:WARM_SANDSTONE_FACADE` | finish inside wall envelope |
| Dark charcoal plinth | `basalt` `(0.18,0.17,0.16)`; geometry unchanged (5 segments, 0.82 m, 0.04 m projection) | `appearance.py` | locked plinth untouched |
| Pine metal / seams | `pine_metal` `(0.19,0.29,0.26)`, `roof_seam` `(0.125,0.195,0.18)`, `smoked_glass` `(0.30,0.40,0.46)` opacity 0.42 | `appearance.py` | material only |
| Central blind relief | pine frame 0.012–0.055 m projection, warm `infill` backing, small `fixture_diffuser` lamp sliver, 3 locked `roof_seam` bars | `layout.py:_walkup_central_axis` | blind, no wall cut |
| Main roof trim | `roof_seam` eave fascia/gutter band 0.10 m high inside 0.45 m overhang perimeter (front/rear/sides) | `layout.py:_walkup_roof_trim` | no overhang/ridge/eave change |
| Entrance surround | limestone jambs 0.08 m wide and lintel 0.12 m high outside locked opening edges | `layout.py:_walkup_entry_surround` | clear opening 1.90×2.50 unchanged |

## 4. Rejected directions

- No change to footprint, storey count/height, core/stair, opening centres/sizes,
  entrance axis/opening, rear/side openings, roof eave/ridge/overhang/pitch,
  unit/room bounds, doors, routes, collision classification or vegetation
  bounds/proxy rule.
- No balconies, no thick guard brackets/square beams, no real stair window cut,
  no mirror/sky-reflection glass path, no geometry derived from concept A.

## 5. Perspective rule and measurement limits

- `concept-A-warm-sandstone-pine.png` is used for colour/material/tone reference
  only; all dimensions cite the locked brief or exported package.
- Viewer (D3D12) exposes only a fixed 70.5° vertical-FOV perspective camera.
  True orthographic S1/S2/S4 are rendered from exported `building.blend` via a
  Blender orthographic camera (ortho_scale 23.5/29/31, 1600×1200, closed-door
  variant `walkup-closed-door`, same geometry/appearance as `walkup`).
- Real D3D12 in-app framebuffer readback is captured for all perspective views
  and close-ups from `walkup` (and closed-door entry from `walkup-closed-door`).
- D3D12 pixel checks: window frame 112 × 148 px = 1.3214 aspect at 4 m front
  close; brick `#9A8269` vs concept sample `#A48B75/#967758`; plinth `#363532`
  vs concept `#403D3C`; belt sample `#AB9881`.
- Limits: D3D12 thin glass has no environment reflection, so rendered glass
  reads darker (`#333D40`) than concept A's sky reflections (`#5F7185`);
  colours shift with sun angle; Blender ortho uses EEVEE specular, which shows
  roof sheen differently from D3D12. These are disclosed, not hidden.

## 6. Evidence

See `build/walkup-appearance-authority-20261225/acceptance-summary.json`,
`package-verification.json`, `geometry-audit.json`, `pixel-measurements.json`,
`layout-tests.log`, `citybuildingwalk.log`, `viewer-control.log`,
`ortho-S*.png` and `viewer-*.png`.
