# K-61 GOOD 基线切换入仓报告（四候选入仓 + 对照数据包，2027-01-01）

> 卡 K-61 / D74（2027-01-03 23:59，GOOD 基线切换 + scorer 阈值重标定）切换前置硬门①②的内容产出。
> 本件产出仅两个文件：本 md（`docs/verification/k61-good-baseline-switch-intake-20270101.md`）
> ＋测量 json（`build-nprcheck/flatpipe/outline-good-baseline-measure.json`）；未改任何产线件、
> 现行 GOOD 基线本身、thresholds 或 git 状态。
> 口径工具（均相对仓库根）：`build-nprcheck/flatpipe/outline_noborder_batch_measure.py`
> （sha256 `0ab15b51d082fadf9bbfa042d94503dd6a8a040aaf493aa9f33c127652472c07`）、
> `build-nprcheck/flatpipe/outline_clean.py`
> （sha256 `4751417f2551d902f91ba513cd7dca8d15ab065211a77623a0f314ece3e484f7`）。

## ① 四候选清单（入仓对象）

基准目录 `out/char/p01/refs/`；下表路径均相对仓库根。四件 sha256 与父席预核前缀一致
（front `cebac626…`／back `d4a62e22…`／left `48df8456…`／right `e4461050…`）。

### 候选件

| 视图 | 相对路径 | sha256 | bytes |
|---|---|---|---|
| front | `out/char/p01/refs/n1-noborder-B2-front-2048.png` | `cebac626f09fe79743243d9fd694819b36804f952bd1047ab2914a73524894be` | 2517551 |
| back | `out/char/p01/refs/n1-noborder-B2-back-2048.png` | `d4a62e2272895c1d99eecf394beb835fbf5e331a2990e8e49009fb18ae34ce55` | 2905157 |
| left | `out/char/p01/refs/n1-noborder-B2-left-2048.png` | `48df8456920ebb0caed1a1aefc86ac6ef79829d631d1b79069d2200a64834209` | 3016064 |
| right | `out/char/p01/refs/n1-noborder-B2-right-2048.png` | `e4461050e823315b17a06613ddb45f6cce5fb7eeee6c9c39d701728d24f4d95b` | 3314123 |

### figure 与 meta sidecar

| 视图 | figure 相对路径 | sha256 | meta 相对路径 | sha256 |
|---|---|---|---|---|
| front | `out/char/p01/refs/n1-noborder-B2-front-2048-figure.png` | `5ab814a84c35ece57faaa97fb480be834b3b8fc8605957d674ce3c9dc4d5691d` | `out/char/p01/refs/n1-noborder-B2-front-2048.png.meta.json` | `7ad158aeba15635a1823cacb7fe3a29662706f76d26dc0d17381ad8bb7babc99` |
| back | `out/char/p01/refs/n1-noborder-B2-back-2048-figure.png` | `692436cd93664ab21886e1ae80764accdd9efa65f545c7c119df10fe549ed964` | `out/char/p01/refs/n1-noborder-B2-back-2048.png.meta.json` | `39d5c02bd1b630167efa8ec60e53553b25427cab330c1cc85e299e0ed4bb6865` |
| left | `out/char/p01/refs/n1-noborder-B2-left-2048-figure.png` | `64b1204fad6cfb47117d88d4450c5f3f4f89e4074f288a6881ad9d102a2b86ff` | `out/char/p01/refs/n1-noborder-B2-left-2048.png.meta.json` | `bc6b5aca49f55aa780a6cfb7f22f5fc1c9b69f3399e833a12a042b3fff0cbdfb` |
| right | `out/char/p01/refs/n1-noborder-B2-right-2048-figure.png` | `1edafb34b48fd7f63269bf30d37660d277768a35019714552c0da9745b702172` | `out/char/p01/refs/n1-noborder-B2-right-2048.png.meta.json` | `daa39481e589b24cfc8dd4dde33cde9dc566babea27665cb3ece8b6b109a9e37` |

meta 关键字段（四件同构）：`produced_by=outline_noborder_batch.py (K-47 noborder-batch,
candidate only, NOT a baseline switch)`、`model=qwen-image-3.0-pro`、`prompt_tag=B2`、
`size=[2048,2048]`、`identity_input_ok=true`、`source`＝各视 N1（front
`orthof-front-flat-n1-20261230-132944.png`，back `orthof-back-flat-n1-20261230-132951.png`，
left `orthof-left-flat-n1-20261230-132958.png`，right `orthof-right-flat-n1-20261230-133006.png`）。
四件 meta 自带 `content_sha256` 与实测文件 sha256 逐一比对一致。

r1 归档件（同目录，非本次入仓对象，仅登记）：

- `out/char/p01/refs/n1-noborder-B2-front-2048-r1.png`（sha256
  `b9a18d518455c85aa884db0d1db9a38d30fd38caaf8953070413708176edf0ef`，2467750 bytes）＋
  `out/char/p01/refs/n1-noborder-B2-front-2048-r1-figure.png`（sha256
  `d3af6fa759c7ec158f792279c15e7cc9c0eba12f7e6b21a7fd2fcd3a0e5074e6`）
- `out/char/p01/refs/n1-noborder-B2-back-2048-r1.png`（sha256
  `2016b967ce0f0abe2fc5fd9543177f7133fdfa8ad7d24d7249a863357acf22e8`，2743598 bytes）＋
  `out/char/p01/refs/n1-noborder-B2-back-2048-r1-figure.png`（sha256
  `2b87ea9a2cdb22f22f43dd1402eea270249eb8e640b08a8f533110e7699fa115`）
- left／right 无 r1 归档件。

## ② 双记口径结论（司需写死原文，逐字照录）

> **「数值门 front/back 未过（描边三口径／线保留 90.26%）＋用户目视放行，判据＝2048 全面优于 1024」**

- 双记＝数值门与目视终裁并存记录；本件不作全称肯定表述（不宣称数值门全部通过）：
  - left／right 数值门全过（描边三门 ≥70、线保留 ≥94 均 ✓）。
  - front 数值门未过：描边三口径 34.06%／8.93%／16.98% 均 <70（总基准降幅／census strong
    降幅／字本体降幅）；线保留 118.78% 过门。
  - back 数值门未过：描边三口径 −60.0%／−53.89%／−65.39% 均未过，且线保留 90.26% <94
    （原文"线保留 90.26%"即指此值）。

## ③ 对照数据包全表（现行 GOOD vs 四候选，同一检测器与口径）

### 数据源

| 读数 | 相对路径 | sha256 | bytes | 测量 ts |
|---|---|---|---|---|
| 四候选（既有） | `build-nprcheck/flatpipe/outline-noborder-batch-measure.json` | `e901bc7fa5321a6383304a6decc5232540069247364e9f7601c4aa1e2099be24` | 12149 | 2027-01-01T09:05:46+0800 |
| 现行 GOOD（本件新测） | `build-nprcheck/flatpipe/outline-good-baseline-measure.json` | `f998ef0544e064cda07bb4f1e7fb5eaa39be5e5b202bf88203d3ad04cecd69ed` | 11861 | 2027-01-01T11:37:19+0800 |

- 同一套代码路径：GOOD 测量直接 import `outline_noborder_batch_measure`，复用其
  `line_stats / census / ring_luminance / main_component` 与 `outline_clean.build`，
  逐视参数同源（`load_measured()` 读 `outline-valley-measure.json`）。
- **共用基准逐位一致（同口径成立的校验点）**：两份 json 中四视 N1 ref 读数完全相同——
  `ref_center_px` 1016／890／660／654，`ref_repair_px` 14057／7785／5699／4897，
  census ref profiles 3001／4273／2537／2304，ring ref sd1 156.78／133.56／125.21／115.92，
  fg ref_px 148719／168961／95244／94438，internal ref（segments／total_px／continuity）
  逐位一致。
- 生成链同源：四视 GOOD 与四候选均自同一 N1 生成（各视 `flatpipe-*-orthof.png.run.json` 的
  `input.path`＝对应 N1，input sha 前缀 4784a6ae／332529e6／68f32c59／326eabab 与 N1 实测
  sha256 前缀一致；候选 meta `source`＝同一 N1）。

### 被测件与基准清单

| 视图 | 现行 GOOD（被测件） | sha256 | bytes | mtime | N1 基准（共用） | N1 sha256 |
|---|---|---|---|---|---|---|
| front | `out/char/p01/refs/flatpipe-front-orthof.png` | `58b385fb9955c4ed763bd4172035b4a622cae1d3d18cc2dd25291c2aa26700ba` | 190525 | 2026-12-30 23:34:15 | `out/char/p01/refs/orthof-front-flat-n1-20261230-132944.png` | `4784a6aed33a824dcb7246c5c7216d0f953e93a77f7175306af201ed7b7b67d3` |
| back | `out/char/p01/refs/flatpipe-back-orthof.png` | `d15fba673aec116f63ec2865210860b215bdf02ff05f7e3442c441b108953b74` | 175708 | 2026-12-30 23:34:26 | `out/char/p01/refs/orthof-back-flat-n1-20261230-132951.png` | `332529e63aec534849ba0aad44b6e84eae69ad2dc073afdf0c8ce037345f49c4` |
| left | `out/char/p01/refs/flatpipe-left-orthof.png` | `906faa3934225228747041ac80d2991219d321846b29fd8a8fc44cc64ea1c878` | 127292 | 2026-12-30 23:34:40 | `out/char/p01/refs/orthof-left-flat-n1-20261230-132958.png` | `68f32c59b4037e3fbf16adbcb9bd16ee0b5b9b4332c9a5aa256e3569f8fea47a` |
| right | `out/char/p01/refs/flatpipe-right-orthof.png` | `f065b10e82c46ea522be18d1d98e888f210867d8e94fca9899caa1f34cffe2db` | 135320 | 2026-12-31 13:42:12 | `out/char/p01/refs/orthof-right-flat-n1-20261230-133006.png` | `326eabab6adca8ea993335b348466b65748bdda77ace1caef96991316d2a9d14` |

GOOD meta（`flatpipe-*-orthof.png.meta.json`）四件均 `produced_by=flatpipe.run_view`、
`size=[1024,1024]`，自带 `content_sha256` 与实测文件 sha256 逐一一致。
注意：right 视 mtime 与另三视不同（2026-12-31 13:42 批 vs 2026-12-30 23:34 批），
按现存文件原样测量（见 ⑤）。

### 对照表口径

- GOOD 列＝1024 原生直接测量；候选列＝主口径 BOX 2048→1024 后测量（right-B2 先例）；
  两列均对同一 N1 在 1024 检测。
- "同阈值门"行＝候选验收阈值（描边三门 ≥70：总基准降幅／census strong 降幅／字本体降幅；
  线保留 ≥94）在两件上的参考读数；顺序固定为「描边三门（总｜census｜字本体）｜线保留」，
  thresholds 未改，GOOD 非候选、其门读数不构成验收。

### front 视对照表

| 指标（口径） | 现行 GOOD（1024 原生） | 四候选（2048→BOX 1024） | 候选−GOOD |
|---|---|---|---|
| size（原生） | 1024×1024 | 2048×2048 | 主口径同在 1024 测 |
| N1 ref_center_px（总基准） | 1016 | 1016 | 0（同一 N1） |
| N1 ref_center_px（字本体 gap=60） | 807 | 807 | 0 |
| 被测 center_px（detector centerline） | 746 | 670 | −76 |
| 描边 center 降幅（vs 总基准） | 26.57% | 34.06% | +7.49 pp |
| 描边 center 降幅（vs 字本体基准） | 7.56% | 16.98% | +9.42 pp |
| repair（ref→被测） | 14057→11652（降幅 17.11%） | 14057→8436（降幅 39.99%） | +22.88 pp |
| census strong（ref→被测） | 25.32%→20.37% | 25.32%→23.06% | — |
| census strong 降幅 | 19.55% | 8.93% | −10.62 pp |
| 浅色区强谷 occurrence（ref→被测） | 15.61%→15.78% | 15.61%→25.03% | — |
| 浅色区强谷降幅 | −1.09% | −60.35% | −59.26 pp |
| 环带 ring_sd1_mean_lum（ref→被测） | 156.78→152.96（Δ−3.82） | 156.78→146.33（Δ−10.45） | 候选更亮 6.63 |
| 环带 band_mean_lum（ref→被测） | 137.03→133.84（Δ−3.19） | 137.03→133.65（Δ−3.38） | −0.19 |
| 内部线保留 retention_pct | 147.75% | 118.78% | −28.97 pp |
| 内部线连续性 Δ（vs ref） | +4.479% | +0.744% | — |
| 密度保留（参考，非门） | 146.90% | 99.97% | — |
| fg IoU vs N1 | 0.9618 | 0.8462 | −0.1156 |
| fg delta_pct | −2.35% | +10.51% | +12.86 pp |
| native 2048 读数 | 无此列（1024 原生） | 描边 42.75%／线保留 108.26%／密度 90.92% | — |
| 同阈值门（描边三门≥70｜线保留≥94，参考） | ✗✗✗｜✓ | ✗✗✗｜✓ | — |

### back 视对照表

| 指标（口径） | 现行 GOOD（1024 原生） | 四候选（2048→BOX 1024） | 候选−GOOD |
|---|---|---|---|
| size（原生） | 1024×1024 | 2048×2048 | 主口径同在 1024 测 |
| N1 ref_center_px（总基准） | 890 | 890 | 0（同一 N1） |
| N1 ref_center_px（字本体 gap=60） | 861 | 861 | 0 |
| 被测 center_px（detector centerline） | 824 | 1424 | +600 |
| 描边 center 降幅（vs 总基准） | 7.42% | −60.0% | −67.42 pp |
| 描边 center 降幅（vs 字本体基准） | 4.30% | −65.39% | −69.69 pp |
| repair（ref→被测） | 7785→7678（降幅 1.37%） | 7785→8876（降幅 −14.01%） | −15.38 pp |
| census strong（ref→被测） | 28.67%→28.27% | 28.67%→44.12% | — |
| census strong 降幅 | 1.40% | −53.89% | −55.29 pp |
| 浅色区强谷 occurrence（ref→被测） | 40.30%→48.63% | 40.30%→89.78% | — |
| 浅色区强谷降幅 | −20.67% | −122.78% | −102.11 pp |
| 环带 ring_sd1_mean_lum（ref→被测） | 133.56→137.12（Δ+3.56） | 133.56→114.38（Δ−19.18） | 方向相反（GOOD 更亮） |
| 环带 band_mean_lum（ref→被测） | 122.46→124.30（Δ+1.84） | 122.46→112.98（Δ−9.48） | 方向相反 |
| 内部线保留 retention_pct | 121.59% | 90.26% | −31.33 pp |
| 内部线连续性 Δ（vs ref） | +7.133% | −159.053% | — |
| 密度保留（参考，非门） | 123.40% | 90.78% | — |
| fg IoU vs N1 | 0.9632 | 0.9670 | +0.0038 |
| fg delta_pct | −2.71% | −1.86% | +0.85 pp |
| native 2048 读数 | 无此列（1024 原生） | 描边 15.79%／线保留 83.27%／密度 83.63% | — |
| 同阈值门（描边三门≥70｜线保留≥94，参考） | ✗✗✗｜✓ | ✗✗✗｜✗ | — |

### left 视对照表

| 指标（口径） | 现行 GOOD（1024 原生） | 四候选（2048→BOX 1024） | 候选−GOOD |
|---|---|---|---|
| size（原生） | 1024×1024 | 2048×2048 | 主口径同在 1024 测 |
| N1 ref_center_px（总基准） | 660 | 660 | 0（同一 N1） |
| N1 ref_center_px（字本体 gap=60） | 576 | 576 | 0 |
| 被测 center_px（detector centerline） | 661 | 42 | −619 |
| 描边 center 降幅（vs 总基准） | −0.15% | 93.64% | +93.79 pp |
| 描边 center 降幅（vs 字本体基准） | −14.76% | 92.71% | +107.47 pp |
| repair（ref→被测） | 5699→4956（降幅 13.04%） | 5699→765（降幅 86.58%） | +73.54 pp |
| census strong（ref→被测） | 30.90%→33.85% | 30.90%→4.34% | — |
| census strong 降幅 | −9.55% | 85.95% | +95.50 pp |
| 浅色区强谷 occurrence（ref→被测） | 59.05%→68.12% | 59.05%→4.26% | — |
| 浅色区强谷降幅 | −15.36% | 92.79% | +108.15 pp |
| 环带 ring_sd1_mean_lum（ref→被测） | 125.21→123.25（Δ−1.96） | 125.21→141.16（Δ+15.95） | 候选更亮 |
| 环带 band_mean_lum（ref→被测） | 115.05→114.36（Δ−0.69） | 115.05→129.72（Δ+14.67） | 候选更亮 |
| 内部线保留 retention_pct | 112.94% | 95.19% | −17.75 pp |
| 内部线连续性 Δ（vs ref） | +5.489% | +5.685% | — |
| 密度保留（参考，非门） | 113.56% | 92.88% | — |
| fg IoU vs N1 | 0.9322 | 0.8999 | −0.0323 |
| fg delta_pct | −4.66% | −1.88% | +2.78 pp |
| native 2048 读数 | 无此列（1024 原生） | 描边 83.40%／线保留 89.35%／密度 87.00% | — |
| 同阈值门（描边三门≥70｜线保留≥94，参考） | ✗✗✗｜✓ | ✓✓✓｜✓ | — |

### right 视对照表

| 指标（口径） | 现行 GOOD（1024 原生） | 四候选（2048→BOX 1024） | 候选−GOOD |
|---|---|---|---|
| size（原生） | 1024×1024 | 2048×2048 | 主口径同在 1024 测 |
| N1 ref_center_px（总基准） | 654 | 654 | 0（同一 N1） |
| N1 ref_center_px（字本体 gap=60） | 638 | 638 | 0 |
| 被测 center_px（detector centerline） | 709 | 148 | −561 |
| 描边 center 降幅（vs 总基准） | −8.41% | 77.37% | +85.78 pp |
| 描边 center 降幅（vs 字本体基准） | −11.13% | 76.80% | +87.93 pp |
| repair（ref→被测） | 4897→5030（降幅 −2.72%） | 4897→1693（降幅 65.43%） | +68.15 pp |
| census strong（ref→被测） | 32.42%→35.41% | 32.42%→9.68% | — |
| census strong 降幅 | −9.22% | 70.14% | +79.36 pp |
| 浅色区强谷 occurrence（ref→被测） | 61.87%→69.60% | 61.87%→8.37% | — |
| 浅色区强谷降幅 | −12.49% | 86.47% | +98.96 pp |
| 环带 ring_sd1_mean_lum（ref→被测） | 115.92→114.61（Δ−1.31） | 115.92→123.48（Δ+7.56） | 候选更亮 |
| 环带 band_mean_lum（ref→被测） | 108.45→108.50（Δ+0.05） | 108.45→120.44（Δ+11.99） | 候选更亮 |
| 内部线保留 retention_pct | 116.80% | 94.67% | −22.13 pp |
| 内部线连续性 Δ（vs ref） | +8.795% | −2.946% | — |
| 密度保留（参考，非门） | 116.97% | 90.93% | — |
| fg IoU vs N1 | 0.9520 | 0.9010 | −0.0510 |
| fg delta_pct | −3.89% | +0.21% | +4.10 pp |
| native 2048 读数 | 无此列（1024 原生） | 描边 44.23%／线保留 87.41%／密度 83.71% | — |
| 同阈值门（描边三门≥70｜线保留≥94，参考） | ✗✗✗｜✓ | ✓✓✓｜✓ | — |

### 四视关键差值一览（候选−GOOD）

| 视图 | 描边降幅（总） | 描边降幅（字本体） | census strong 降幅 | 浅色强谷降幅 | 线保留 | fg IoU |
|---|---|---|---|---|---|---|
| front | +7.49 pp（34.06 vs 26.57） | +9.42 pp（16.98 vs 7.56） | −10.62 pp（8.93 vs 19.55） | −59.26 pp | −28.97 pp（118.78 vs 147.75） | −0.1156（0.8462 vs 0.9618） |
| back | −67.42 pp（−60.0 vs 7.42） | −69.69 pp（−65.39 vs 4.30） | −55.29 pp（−53.89 vs 1.40） | −102.11 pp | −31.33 pp（90.26 vs 121.59） | +0.0038（0.9670 vs 0.9632） |
| left | +93.79 pp（93.64 vs −0.15） | +107.47 pp（92.71 vs −14.76） | +95.50 pp（85.95 vs −9.55） | +108.15 pp | −17.75 pp（95.19 vs 112.94） | −0.0323（0.8999 vs 0.9322） |
| right | +85.78 pp（77.37 vs −8.41） | +87.93 pp（76.80 vs −11.13） | +79.36 pp（70.14 vs −9.22） | +98.96 pp | −22.13 pp（94.67 vs 116.80） | −0.0510（0.9010 vs 0.9520） |

读法：现行 GOOD 对 N1 几乎不减描边（四视总基准降幅 −8.41%～+26.57%，字本体口径
−14.76%～+7.56%），内部线保留四视均 >100%（112.94%～147.75%）——它保留了整圈外描边；
候选 left/right 描边三口径大幅优于 GOOD 且过 ≥70 门；front 总／字本体口径优于 GOOD、
census 略逊，三口径均未过 70 门；back 描边反向（比 N1 更重）且线保留 90.26% 未过 94——
与 ② 双记结论逐项吻合。
构图贴合（fg IoU vs N1）除 back 外候选略低于 GOOD（GOOD 为 N1 的直系处理件，构图漂移小）。

## ④ 取样口径说明

- **检测器**：`outline_clean.build(img, bg, mp)`（既有描边检测器：center/core/band/repair
  分量）。逐视参数 `mp` 经 `load_measured()` 读自
  `build-nprcheck/flatpipe/outline-valley-measure.json`（sha256
  `b01c0ba2c0a10716d1b33ed8df0406d809bb9c9982525e647efa514e1f2806a8`）；候选与 GOOD 两次
  测量共用同一参数集：`t_side`＝front 12／back 24／left 41／right 56，
  `core_half_px` 3／2／2／2，`expand_px` 10／9／9／8，centerline 窗口 provenance＝
  strong-valley t_bottom p10/p90（n＝1123／1048／803／824，源 outline-valley-profiles.csv），
  sd＝t+1。
- **字本体口径**：`outline_clean.character_mask(fg, gap=60)`——保留 bbox 与主连通域 bbox
  外扩 60px 相接的连通域（裙下腿、靴、手等保留），剔除水印/logo 孤岛；用于字本体降幅基准、
  census、ring、internal 的 restrict。总基准（含水印）读数并列保留于两 json 的 `watermark`
  块（N1 水印污染 center px：front 209／back 29／left 84／right 16）。
- **主口径与降采样**：候选主口径＝`Image.Resampling.BOX` 2048→1024（right-B2 先例）后在
  1024 测；GOOD 为 1024 原生、不重采样；native 2048 列仅候选有，GOOD 无此列（1024 原生）。
- **描边读数**：`primary_1024.ref/cand_center_px`（detector centerline px）与
  `outer_stroke_reduction_pct`＝1−cand/ref；字本体降幅＝
  `watermark.ref_center_character_only_reduction_pct`（ref 字本体＝center ∩
  dilate(main, 7×7)）。
- **census**：`outline_measure.sample_profiles / valley` 在 sd==1 环上按 stride 取样
  （目标 ≤2500 条，实际 n 见下表）；strong＝depth ≥ `t_side`；浅色＝inner > 200；
  报 `strong_per_profile_pct`、`light_strong_occurrence_pct` 及各自降幅。
- **环带亮度**：`ring_sd1`（sd==1，描边所在环）与 `band`（|sd|≤3）平均亮度，restrict＝
  字本体 mask；越亮＝描边越浅。
- **内部线**：`dept≥3` 且 `|sd|>REF_ZONE=5` 的 ridge px → `line_metrics`
  （segments／total_px／continuity）；`retention_pct`＝cand/ref total_px；密度保留＝单位
  非轮廓区面积 ridge px 之比（按父席 ruling 2 已从门撤下，仅参考）。
- **fg IoU**：全 silhouette（不加字本体 mask）对 N1 的 IoU 与 delta_pct。
- **门读数**：与候选同阈值（描边三门 ≥70、线保留 ≥94、size_2048）仅作参考读数，
  thresholds 未改；GOOD 非候选，其门读数不构成验收。

### n 值（样本计数）

| 视图 | census n（N1／GOOD／候选） | 内部线 zone px（N1／GOOD／候选） | fg px（N1／GOOD／候选） |
|---|---|---|---|
| front | 3001／2794／4641 | 120143／120832／142754 | 148719／145218／164345 |
| back | 4273／3696／3545 | 149195／147000／148343 | 168961／164383／165810 |
| left | 2537／2369／2421 | 79760／79321／81744 | 95244／90810／93455 |
| right | 2304／2327／2375 | 79643／79527／82916 | 94438／90768／94633 |

## ⑤ 局限与未测项

- GOOD 无 native 2048 列（1024 原生）；候选 native 列为参考读数，不参与对照差值。
- 本件未产 GOOD 侧 figure 对照件（任务边界＝只落本 md ＋测量 json；候选 figure 四件已入
  ① 清单）。
- N1 基准含水印孤岛：总基准降幅含水印污染，字本体口径降幅已单列，两口径并存（对照表均给）。
- right 视 GOOD 件 mtime 2026-12-31 13:42:12 与另三视（2026-12-30 23:34 批）不同；
  按现存文件原样测量，未重生成、未替换。
- GOOD↔候选 直接互 IoU 未测（同构口径为各自 vs N1）。
- 未做新的目视验收（用户已四视目视终裁；本件纯数值）。
- scorer 阈值重标定（D74 本体）不在本件范围；本件只提供原始读数与取样口径。

## ⑥ 敏感六类自检与用量

| 类别 | 命中数 |
|---|---|
| 会话 UUID | 0 |
| IP 地址（点分四段） | 0 |
| 绝对路径（盘符／UNC／主目录） | 0（全文仅相对路径） |
| 令牌与密钥 | 0 |
| 账户标识 | 0 |
| 云访问密钥前缀 | 0 |

- 自检方法：对本 md 全文执行六类**值**模式检索——会话 UUID（8-4-4-4-12 hex 段）、点分四段
  IP、盘符／UNC／主目录绝对路径、令牌与密钥值、账户标识值、云访问密钥前缀——交付前复核
  全部 0 命中。类名以等义中文列出，避免类名本身触发字面检索。
- 用量：纯本地测量（Python＋Pillow＋SciPy，本机执行），零 API 调用、零积分、零现金。
