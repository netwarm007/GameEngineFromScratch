# K-47 平涂流水线参数清单（返工11·任务A，2026-12-30）

> 判据：`docs/architecture/k47-character-modeling-playbook.md` §9.1 三类分治。
> 独立 review：`build-nprcheck/flatpipe/REVIEW-independence-20261230.md`（24 项锚定清单 + Top5）。
> 本清单是"85 行阈值型常数"的逐项台账，行号为**返工11 重构后**的行号（基线快照见分支提交 `chore(k47): r11-A baseline snapshot`；台账定稿于 `feat(k47): r11-A deliverables 4/6 ...`，其后如有微调行号可能±数行，以文件内注释锚点为准）。

## 0. 三类分治与状态图例

| 类 | 含义 | 落地方式 |
|---|---|---|
| **导出** | 色/亮度阈值 | 每次运行从当次输入实测（中位数±MAD / Otsu / 簇间距），值写入 `qc["params_export"]`（maskgate 为 `g["params_export"]`） |
| **锚定** | 几何窗 / 绝对 px | 锚当次实测几何（HH/WW/边界距离/hem 行）+ 按 `area_scale=(H·W)/ref_size²` 归一（`paramlib.px`） |
| **契约** | 验收/预算/QC 常数 | 集中 `build-nprcheck/flatpipe/thresholds.yaml`，`paramlib.contract()` 读取，**缺键即 KeyError**（禁字面量回退） |

状态图例：`yaml` 已迁 thresholds.yaml ｜ `exp` 已迁实测导出 ｜ `norm` 已按分辨率/HH·WW 归一 ｜ `cfg` 已外置到 `flatpipe-palette.json` ｜ `todo` **待迁** ｜ `B` 让渡给返工11 任务B（压平 pass 领地） ｜ `dead` 死代码。

**红线（§9.1）**：diff 新增裸阈值 = 打回。自检：`git diff <baseline-commit>..HEAD -- build-nprcheck/flatpipe | grep -E '^\+.*[<>]=? *[0-9]'`，人工确认每一行要么来自 `PL.contract(...)`、要么来自 `PL.px(...)`/`ex[...]` 导出值。

## 1. 统计

| 文件 | 项数 | yaml | exp | norm | cfg | todo | B | dead |
|---|---|---|---|---|---|---|---|---|
| flatpipe.py | 46 | 6 | 12 | 14 | 5 | 3 | 5 | 1 |
| flatpipe_orthof.py | 14 | 4 | 0 | 4 | 1 | 5 | 0 | 0 |
| maskgate_formal.py | 12 | 7 | 3 | 2 | 0 | 2 | 0 | 0 |
| maskread.py | 7 | 1 | 0 | 1 | 0 | 5 | 0 | 0 |
| detail_orthof_enhance2.py | 14 | 0 | 1 | 2 | 6 | 5 | 0 | 1 |
| flatbake/identity.py | 5 | 0 | 0 | 1 | 1 | 3 | 0 | 0 |
| **合计** | **98** | **18** | **16** | **24** | **13** | **23** | **5** | **2** |

（>85 是因为 review 逐行核对结论"85 行只少不多"，本表把同型谓词逐条拆开计数。）

## 2. flatpipe.py（主链）

### 2.1 已落地

| 行 | 当前值/逻辑 | 类 | 状态 | 出处 / 备注 |
|---|---|---|---|---|
| 97 | bg 采样环宽 `fr` | 锚定 | norm | `anchor.border_ring_px=16`（ref_size 基准），review #14 |
| 103-105 / 144 | fg/valid 分界（原 `>24`，两处） | 导出 | exp | `export_fg_method=ring_margin`：`min(ring_q75+6·max(q75−q50,1), otsu)`；当次值 7.0-15.0；**valid24 打地鼠项** |
| 117-118 | 卡片 blob `>4000` px | 锚定 | norm | `anchor.card_blob_min_px`，review #10；原始出处待补 |
| 113 | 卡片近白 `min>195`、`chroma<30` | 导出 | todo | seq2742 defect #4（放宽 195）；应改实测白点 |
| 121 / 140-141 | 卡片矩形 `0.76h·0.42w`、水印 `0.84h·0.55w` | 锚定 | norm | 分数锚（分辨率无关），review #10 |
| 145 | `fill_holes` 恢复"裙灰≈bg 灰" | 方法 | cfg | 设计注释；依赖 fg 分界 |
| 164 | 簇间距 `‖c−cc‖>24` | 导出 | todo | §9.1"簇间距"应实测（当前仍固定 RGB 距离） |
| 165-166 | 簇最小份额 `0.0008`、簇上限 `40` | 方法 | cfg | 直方图聚类参数 |
| 208 / 210 / 214 | 中性灰带 `chroma<12, 22<l<62`；`l>45`；`l>55, chroma<52` | 导出 | todo | L3 先验；p01 角色语义，review #13 |
| 222 / 619 | 手区 `0.30·fig_w`、偏移 `0.30·width` | 锚定 | norm | 分数锚（HH/WW 归一同族） |
| 224 / 226 | `cool>=4`、`warm>=10` | 导出 | todo | L3 脖/辫温度先验（p01） |
| 230-233 | 暗对 `l<=24`、`l<=11`、`11<l<=24` | 导出 | todo | coat/boots 暗度带 |
| 239 | 远色 `dist>90` | 导出 | todo | 调色板距离拒绝带 |
| 305-310 / 314 / 318-319 | cons_ok 十一族谓词（`r0<=12`、`lum<=130`、`lum<=160`、`lum>=195`、`lum>=135`、`r0>=25/lum>=110`、`b−r>=28`、`lum>=150/ch<=18`…） | 导出 | todo | review #16；应按各类实测色心±MAD |
| 311-313 / 366 | 暖肤 `r0>=10 & lum>=_wl`（legs/hands/face + hands 裁剪） | 导出 | **exp** | 原 `>=145`（原 `>=140`）→ 当次 Otsu(暖候选) 160.7-189.7 |
| 335 / 343 | 区信任 `consistency<0.5`、`gold_as_hair>=0.6` | 契约 | **yaml** | rework-8 信任层；**用户 2027-01-01 19:03 废止无据救济方向：gold→hair 合并类"猜意图"处置改为停机上报人工确认（playbook 总原则 9），改法入 6f739852 段2** |
| 342 / 357 | 冷判 `r−b<=12`、金判 `rg−bg>=25 & rg>=110` | 导出 | todo | 同族色距谓词 |
| 359 / 368 | 裁剪保留下限 `region_trim_min_px=300` | 锚定 | norm | 原 300 px |
| 372 | socks 合并 `>100` px | 锚定 | todo | 未缩放，下批补 |
| 393 | 饱和下限 `rs>=8`（mul/add 分界） | 方法 | cfg | HLS 变换分支 |
| 457-497 | **压平 pass**（`hemrow−12`、`0.075·figH`、`deep>400`、`dip>=6`、`open(9,9)`、`shadow_px>200`、`selm>0.15`、`corr clip 20`、`σ1.5/gain1.4`） | 锚定 | **B** | 领地=返工11 任务B；本 worktree 版本已按 hem 行锚定（rework-10 20:02 注释"NOT 30px euclid"），review #4 的 `distance_transform_edt(~Msk)<=30` 行号对应另一副本；常数已登记 `thresholds.yaml deferred.shadow_flatten` |
| 605 | face npz `sum>200` | 锚定 | todo | 未缩放 |
| 607-642 | 暖白残留（原 `>245/>235/>225, r−b>=8`） | 导出 | **exp** | 实测亮中性色心 + `export.warm_white_dist_tol=16`；出处=自认 #FDF5EC 样本色 |
| 626-630 | `r0>=10 / r0<=−4 / −4<r0<10`、`lumP>92 / |r0|<=4` | 导出 | todo | 亮三族像素级重分类 |
| 659-670 | 亮度守卫（原 `>150/>125/<=120/<=140` 四连） | 导出 | **exp** | **mskirt125 打地鼠项** → 单一实测 `figure_lum_split`（Otsu 120.4-136.2）；出处 defect-3（150→125） |
| 697-706 | 小块合并 `<30` px | 锚定 | norm | `anchor.noise_merge_px` |
| 740 | 金线保护 `>60` RGB 距 | 导出 | todo | L2b notgold |
| 755-775 | L2b 线恢复（`window 7`、`dmin 12`、`chroma_max 45`、`bridge 1`） | 导出 | **cfg** | 已在 `flatpipe-palette.json` line 节 |
| 779-795 | 脸部保护（`min_dist 20`、`ridge_min 10`、`chroma_min 30`、`feather 1.6`、`base_feather 1.2`、`head_top 0.01`、`half_width 0.17`） | 导出/锚定 | **cfg** | 已在 palette `face_protect` 节 |
| 800 | 边带 `edge_band_px=2` | 锚定 | **cfg** | palette 配置 |
| 834-835 | gold QC 带 `h=[20,65] l=[40,85] s_min=12` | 契约 | **yaml** | `gold_qc`；原始裁定 seq 待补 |
| 531-537 / 808-811 | 导出与几何审计位 | — | **exp/norm** | `qc["params_export"]`、`qc["geometry"]` |
| 546-549 | 行先验 `0.185/0.40/0.62·HH`、`0.035·HH`、`0.20·HH`、`±0.02·HH`、`0.06·fig_h` | 锚定 | norm | 分数锚（p01 角色行先验，review #13 建议拆角色配置层） |
| 96-118 | L0 读图 | 锚定 | norm | 见上 |

### 2.2 让渡 / 待办

- `B`：压平 pass 全部常数（任务B 领地，**本席未改其算法**，只在 yaml 登记出处）。
- `todo` 下一批：cons_ok 十一族色距谓词、L3 温度/暗度带、簇间距 24、卡片白点、`socks>100`、`face npz>200`。

## 3. flatpipe_orthof.py（mask 生成/应用链）

| 行 | 当前值/逻辑 | 类 | 状态 | 出处 / 备注 |
|---|---|---|---|---|
| 44 | 生成分辨率 `SIZE`（原写死 `1024*1024`） | 锚定 | **yaml** | `anchor.gen_size` + `FP_GEN_SIZE` 覆盖；review #9 |
| 88-97 | 现金护栏 `2.50` | 契约 | **yaml** | `budget.task_cash_max`；现金冻结令 |
| 153 | 应用链 fg `>24`（角部中位数 bg） | 导出 | todo | 与 valid24 同族，生成链未迁 |
| 155 / 171 | 头带 `0.24·HH`、tipzone `0.10-0.45·HH / 0.24·WW` | 锚定 | **norm** | 已按 HH/WW 归一（review #20 正面样板） |
| 165 | 暖肤 `r−b>=10 & lum>=145` | 导出 | todo | 与主链同族 |
| 174 | 手裁 `r−b>=12 & r>=150` | 导出 | todo | 同上 |
| 185 / 187 | `skinI(140,4,6,16,140)`、`darkI<=120` | 导出 | todo | review #19：四文件重复，应单点实现+实测 |
| 203 | `face_vs_skin >=0.5` | 契约 | todo | 应进 yaml（同 `region_trust.consistency_min` 族） |
| 224 | socks 兜底厚度 `<=45` px | 锚定 | todo | 绝对 px，2048 会假阴；review V7 兜底待报批 |
| 234-237 | `iou>=0.80`、`legs/skirt>800`、`boots>400` | 契约+锚定 | **yaml+norm** | review #7；计数按 `area_scale` 缩放 |
| 4-5 / 46 | docstring 宣称 fallback qwen-2.0-pro 而 MODELS 只剩一项 | 文档 | todo | review V7 文档漂移 |
| 197-219 | socks 列向兜底（defect-2 fallback） | 锚定 | todo | review V7：未获批残留，需报批 |

## 4. maskgate_formal.py（正式闸）

| 行 | 当前值/逻辑 | 类 | 状态 | 出处 / 备注 |
|---|---|---|---|---|
| 63-65 | bg 角部色（原 `[181,178,179]`）+ fg `>24` | 导出 | **exp** | review #5；`export_corner_bg` + `export_fg_threshold`，当次 bg=(177,174,173)、阈值 8-15 |
| 66-69 | `figure_lum_split`（原 `cool_dark<=130`）、`warm_skin_lum`（原 `>=145`） | 导出 | **exp** | 当次 119.4-136.2 / 160.7-190.0 |
| 76-78 | 几何审计位 `g["geometry"]`（bbox/HH/WW/area_scale） | 锚定 | **norm** | §9.1 ② 证据 |
| 95-102 | `render_dE` 默认 25、hair 40 | 契约 | **yaml** | 16:07 返工单6 A2；17:4x 提议/18:3x 复核（**render_dE25 打地鼠项**） |
| 106-111 | face `300`、hands `600`、blob `120` px | 锚定 | **norm** | 16:07 A1/A2；`PL.px` 按面积缩放（review #8） |
| 116-124 | 位置带 `0.10-0.45·HH`、外侧 `0.24·WW` | 锚定 | **norm** | 已归一（review #20 样板） |
| 118-119 | warm share `>=0.5`、coat share `<=0.2` | 契约 | **yaml** | 16:07 A2 |
| 141-144 | 裙门 `0.002·fg`、neutral `>=0.45`、质心 `>0.45·HH` | 契约 | **yaml** | rework-10 |
| 151 | 裙中性谓词 `|r−b|<=14, 120<=lum<=230` | 导出 | todo | 注释自称"measured from THIS view"但仍是字面量，应实测 |
| 166-176 | 视图闸 back `face<=300 / ribbon<=1500 / shirt<=3000` | 契约+锚定 | **yaml+norm** | 16:13 基准+余量，**余量待重标定**（review #8） |
| 82 | `skinI` 谓词（16/140/−6） | 导出 | todo | 与 identity/orthof 重复（review #19） |

## 5. maskread.py（mask 唯一读入口）

| 行 | 当前值/逻辑 | 类 | 状态 | 出处 / 备注 |
|---|---|---|---|---|
| 38-40 | 角采样 `20×20` px | 锚定 | todo | 应按分辨率比例（review #14） |
| 46 / 82 | 置信门 `conf<90`、`conf2<80` | 导出 | todo | review #15：应按本次 legend 色距分布（MAD）导出 |
| 56 / 86 | 投票强度 `>0.45`（两处） | 导出 | todo | 同上 |
| 65-66 | 有效图例核 `>300` / `<200` px | 锚定 | todo | 计数类应锚分辨率（review #15） |
| docstring | render dE 报告阈 25 → flag | 契约 | **yaml** | 与 `render_dE` 同源（maskread 只报告不判定） |

## 6. detail_orthof_enhance2.py（细节增强）

| 行 | 当前值/逻辑 | 类 | 状态 | 出处 / 备注 |
|---|---|---|---|---|
| 30-37 | `BG=[181,178,179]`、`GOLD_HEX`、`SKIN_HEX`、`FAM` 六族 hex **复制自 palette** | 契约 | todo | review #11 双源：palette 一改此文件即静默错 → 改读 json 单源 |
| 39 | bg 分离 `>24`（bg 已用实测 median） | 导出 | **exp 待迁** | 阈值本身仍字面量；bg 已实测 |
| 62 | `glob(orthof-*-flat-n1-*)+mtime` 选件 | 输入 | — | review N4（非本席六项，另案） |
| 73 / 85 | ridge `>=8`（被 85 行 `>=7` 覆盖） | 方法 | **dead** | review #18：死代码 |
| 85 | ridge `>=7` | 方法 | todo | 线宽检测 |
| 106 | gold 带 `<80 & ch>=22` | 导出 | todo | |
| 112 | `ch<=65`、hair `lum<=205` | 导出 | todo | |
| 129 / 131 | gold 存在 `<100` 距、深度 `>=3` | 导出/锚定 | todo | |
| 141 / 153 | 加强 `gap>=2` | 方法 | todo | |
| 162 | 暖白 `r−b>=10, r−g>=4, lum>=175` | 导出 | todo | 与主链暖白同族 |
| 165 | blush 候选 `80..4000` px | 锚定 | todo | 绝对 px，review #18 |
| 201-202 | 白参考 `r>=200, 12<=r−b<=70, n>50` | 导出 | todo | 可复用 `export_bright_neutral_rgb` |

## 7. flatbake/identity.py（图身份）

| 行 | 当前值/逻辑 | 类 | 状态 | 出处 / 备注 |
|---|---|---|---|---|
| 49-50 | 绝对路径写死本机 | 配置 | todo | review #24（可移植性），主链两文件已改仓库相对默认 |
| 64 | alpha `>128` | 方法 | todo | |
| 66-67 | `skinI` 重复谓词、`eye(b>r+25, b>=110, g>r)` | 导出 | todo | review #19 单点化 |
| 78-84 | fingerprint 字段、comp sidecar `size=[1024,1024]` 写死 | 锚定 | todo | review V11：size 应取实测 |

## 8. 运行时证据位（可审计性）

| 位置 | 内容 |
|---|---|
| `qc-<view><sfx>.json → params_export` | `fg_thresh`（方法+值+bg 环统计）、`figure_lum_split`、`warm_skin_lum`、`bright_neutral_ref`（含 method/n_px） |
| `qc → geometry` | `H/W/y0/y1/x0/x1/HH/WW/fg_px/ref_size/area_scale` |
| `masks/gates/maskgate-formal.json → params_export` | `bg_corner`、`fg_thresh`、`figure_lum_split`、`warm_skin_lum` |
| 同文件 → `geometry` | bbox + HH/WW + area_scale |
| `regress/<tag>.json` | 每次四视回归的输入名、输出 sha256、QC 指标 |
| `regress/drift-report*.json` | 跨版本参数漂移（限值、逐项 old/new/drift/alarm） |

## 9. 遗留（明确挂账，不蒸发）

1. **契约类未迁**：`flatpipe_orthof.face_vs_skin>=0.5`、enhance2 的 palette 双源 hex。
2. **导出类未迁**（23 项，见各表 `todo`）：cons_ok 十一族色距、L3 温度/暗度带、maskread 置信门 90/80 与投票 0.45、maskgate 裙中性谓词、生成链 fg/warm/skinI/darkI。
3. **锚定类未缩放**（5 项）：`socks>100`、`face npz>200`、maskread `20×20` 角与 `300/200` 核、orthof socks 兜底 `<=45px`、identity sidecar size。
4. **任务B 领地**：压平 pass 常数（yaml `deferred.shadow_flatten` 已登记，代码迁移归任务B）。
5. **review N 系（输入选择层，另案）**：mtime-max 选件、`FP_REGIONS/FP_SFX` 环境变量、QC 覆盖写（已由追加项"产物版本化"接手）。
6. `thresholds.yaml` 中 `gold_qc` 与 `anchor.card_blob_min_px` 的**原始裁定出处待补**（已在 yaml 内注明）。
