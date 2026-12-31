# Multi-source asset unified lifecycle — provenance & versioning spec (draft)

Status: **draft for review** (K-51 / D48) | author: 专项worker(程序化建筑研究) 79ddc370 |
date: 2026-12-28 | review: 司需 (content-level) → user final | not law, engineering criteria only.

Labels: `[F]` verified repository fact, `[A]` proposal/decision, `[U]` unverified/awaiting evidence.

## 1. Three-source current-state gap [F]

- **Manual sources**: imported directly; provenance only by convention (K-42 workflow
  documents "import manual assets and textures with recorded provenance"); no standard fields.
- **AI-generated sources**: K-47 established the fullest pattern — per-artifact
  `asset-manifest.json` (tool+version, seed/params, per-file SHA-256, license row id
  pointing into the verified table) + `THIRD_PARTY_NOTICES.md` registration
  ([ai-character-workflow-plan.md](ai-character-workflow-plan.md) §6.2, verified 2026-12-26).
- **Procedural sources**: K-42 generators (deterministic double-run 151/151 byte-identical
  evidence) + Infinigen pilot (offline bake chain end-to-end; per-object provenance incl.
  upstream commit + BSD-3-Clause).

Gap = three parallel ad-hoc manifest dialects; no unified field set, no lifecycle events
(import → verify → invalidate → redo).

## 2. Provenance minimal field set [A]

```
source_class ∈ {manual, ai, procedural}
tool      { name, version, upstream }        # repo URL / commit / model card, pinned
params    { seed?, algo_id?, prompt?/input_ref? }
files[]   { path, sha256 }
license   { row_id → license fact table, verdict { commercial_ok, redistribute_output, notes }, verified_date }
review    { seat, criteria, conclusion, timestamp }
status    ∈ { candidate, accepted, superseded, blocked }
```

Structurally this is the K-47 `asset-manifest.json` shape merged with the K-42 double-run
hash ledger, not a newly invented schema.

## 3. License-compliance rows

Precedent cited from [ai-character-workflow-plan.md](ai-character-workflow-plan.md) §6.2
(verified 2026-12-26), read first-hand from the file:

- `SDXL base` — CreativeML OpenRAIL++-M: commercial allowed with use restrictions; outputs
  usable/redistributable; must not train competing models ⇒ **per-image self-check against
  use restrictions, then pass** [F-table row 4].
- `SD 1.5` — OpenRAIL-M: same pattern (row 5).
- `FLUX.1-dev` — non-commercial model license ⇒ **forbidden in asset line** (row 8).
- `Tencent Hunyuan3D 2.x` — output distribution barred in EU/UK/KR; outputs may not improve
  other models ⇒ **excluded** (row 13).
- `SMPL body model` — research license, commercial rights unproven ⇒ **excluded** (row 19).
- `SD3.5 Large / Stable Fast 3D` — Stability Community License USD-1M annual-revenue
  threshold ⇒ allowed **with threshold status recorded** (rows 9, 12).
- `Blender 4.x` — GPL attaches to the tool, not user-created data ⇒ outputs free (row 1).
- **FAIPL-family (e.g. Pony Diffusion V6 XL, animagine-xl-3.1 early cards)** — verdict
  `[U]`: these models' cards exist in the K-47 license-verification worksheet (window
  session, 2026-12-26; recorded as CONDITIONAL: modified FAIPL-1.0-SD forbids paid
  inference services and places outputs outside the license grant), **but no
  repository-visible row exists in §6.2 yet**. Per the card's original criteria
  ("FAIPL 类 BLOCKED") the safe engineering default while `[U]` stands is
  **do-not-accept into the asset line**; a §6.2 table row (file+line) must be added by
  the K-47 seat before this clause can be marked verified. (Awaiting: license fact table
  row addition — 待许可事实表补行.)

Rule [A]: any asset row missing `license.row_id` or `review` ⇒ cannot reach `accepted`.
Table updates go through PR content-level review (K-47 process precedent, verified-date system).

## 4. Versioning / reproducibility calibers [A]

- Deterministic (procedural): **double-run byte-identical = PASS** (K-42 151/151 precedent).
  Any tool/param change ⇒ new manifest row; old row → `superseded`, never deleted.
- Non-reproducible artifacts (AI images, timestamp-embedded .blend): **hash-as-identity**,
  registered once, immutable (K-42 precedent: same-size blend with embedded session UUID
  honestly recorded as unreproducible). Registration format baseline: K-41 catalog SHA-256
  list precedent; per-file rows like K-47 manifest.
- Large binaries: Release attachments, not repository commits (user directive 2026-12-23).

## 5. Streaming boundary and non-goals

This spec governs asset-level origin/verification/lifecycle only. Chunk residency, LOD,
package/streaming formats remain owned by `CityBuildingStream`/OpenGEX boundaries — not
redefined here. Non-goals: universal asset database, automatic cross-source dedup, legal
opinion, DRM.

## 6. Rollout (siju ruling 2026-12-28, `k51-impl-slice1`)

- **Step 1 (approved)**: K-42 later packages and K-47 later outputs adopt §2 schema on their
  own export sides (~20-40 lines each), implemented by the two seats independently; siju
  verifies at closure.
- Step 2: one real round on each line, collect schema-friction list.
- **Step 3 (not yet approved)**: merge tooling — deferred until the two lines demonstrate
  the schema actually flattens differences.

Compliance statement: engineering criteria, not legal advice.
