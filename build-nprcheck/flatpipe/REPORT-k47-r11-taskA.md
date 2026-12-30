# K-47 返工11·任务A（参数重构席）全文回报

- 席位：参数重构席（本 worktree `k47-r11-params`，分支 `agents/k47-r11-params`）
- 日期：2026-12-30 ｜ 全程本地、¥0、未 push
- 输入：`build-nprcheck/flatpipe/REVIEW-independence-20261230.md`（独立 review 24 项 + Top5）、playbook §9（9.1/9.2/9.3/9.5）
- 分支提交（7 个，全部在本地）：
  `5380b287` 基线快照 → `bca06336` 批1 契约 → `a458f372` 批2 导出 → `9fbb9e52` 批3 几何 → `4d2080cb` 批4 fg 加固+漂移脚本 → `035559f8` 交付4/6+版本化+自检 → `3cd365d6` 自检收尾

---

## ① thresholds.yaml 首版 + 迁移阈值数

`build-nprcheck/flatpipe/thresholds.yaml`（schema 1）

- **契约叶键 48 个**，全部带出处；代码读取点 **34 处**（flatpipe 21 / maskgate 8 / flatpipe_orthof 3 / drift 2），`paramlib.contract()` **缺键即 KeyError**——不存在"字面量回退"这条暗道。
- 迁移明细（review 点名项全数落地）：
  - `render_dE` default 25（16:07 返工单6 A2）/ hair 40（17:4x 提议、18:3x 复核）
  - `view_consistency` back face≤300 / ribbon≤1500 / shirt≤3000（16:13 基准+余量，**余量待重标定**）
  - `mask_presence` face300 / hands600 / blob120（16:07 A1/A2）
  - `hands_share` 0.5 / 0.2（16:07 A2）｜ `maskapply` iou0.80 + 800/800/400 ｜ `skirt_gate` 0.002/0.45/0.45（rework-10）
  - `budget.task_cash_max` 2.50 ｜ `gold_qc` h[20,65] l[40,85] s_min12 ｜ `region_trust` 0.5/0.6
  - `anchor`：ref_size1024、gen_size、border_ring16、corner_ring20、card4000、region 150/60/300/50/30、ring_min4（10 键）
  - `export`：fg_method/fg_noise_spread_k/min_spread/warm_white_dist_tol/bright_neutral_mad_k + 收编字面量 8 键（warm_r0_min10、warm_white_r0_min8、cool_dark_r0_max18、bright_chroma_max30、bright_lum_min190、neutral_chroma_max40、bright_q0.99、min_sample_px50）
- `deferred.shadow_flatten`（9 键）：压平 pass 常数**只登记不迁移**——领地归任务B，本席未动其算法。
- 出处待补项已显式挂账：`gold_qc`、`anchor.card_blob_min_px`。

## ② 四打地鼠阈值导出示例（QC 截取，qc-front-r11-after-e.json）

```json
"params_export": {
 "fg_thresh":        {"method":"min(bg_ring_q75 + 6*max(q75-q50,1), otsu)",
                      "value":7.0, "bg_ring_q75":1.0, "bg_ring_q999":3.0, "replaces":24.0},
 "figure_lum_split": {"method":"otsu(lum | region)", "value":129.72,
                      "region_median":109.89, "region_mad":65.23},
 "warm_skin_lum":    {"method":"otsu(lum | r-b>=10, figure)", "value":189.72,
                      "candidates_median":225.16, "replaces":145.0},
 "bright_neutral_ref":{"method":"median RGB of top 1% neutral figure px",
                      "ref":[241.0,240.0,239.0], "n_px":2000}
}
"geometry": {"HH":915,"WW":789,"fg_px":170013,"ref_size":1024,"area_scale":1.0}
```

- **valid24**（flatpipe:95/134）→ 每次实测导出，四视当次值 7.0/7.0/7.0/7.0（旧值 24）。
- **mskirt125**（原 :623，连同 150/120/140）→ 单一实测暗/亮边界 `figure_lum_split` 120.4–136.2（四视）。
- **压平30px** → 本 worktree 版本已是 hem 行 + 0.075·figH 锚定（rework-10 20:02 注释明写 "NOT 30px euclid"）；review #4 行号对应另一副本。**代码迁移让渡任务B**，常数已入 yaml `deferred`。
- **render_dE25** → 契约类，入 yaml（非导出）。
- maskgate 侧同帧导出：`bg_corner`(177,174,173)（原写死 181,178,179）、`fg_thresh`、`figure_lum_split`、`warm_skin_lum`，并新增 `g["geometry"]`。
- 四视回归中每视导出值随输入变化——这正是"换批样本还成立吗"的机器回答。

## ③ 参数清单文档

`docs/architecture/k47-pipeline-params.md`：**98 项**逐项标类（导出/锚定/契约）+ 当前值 + 状态（yaml/exp/norm/cfg/todo/B/dead）+ 出处，覆盖 flatpipe.py、flatpipe_orthof.py、maskgate_formal.py、maskread.py、detail_orthof_enhance2.py、identity.py；附运行时审计位地图与"不蒸发"遗留清单。D65 脱敏：无本机绝对路径、无会话全 id、无 IP。

## ④ 跨版本漂移脚本跑通输出

`build-nprcheck/flatpipe/param_drift_check.py`（同一脚本跑 `refs/orthof-*-flat-n1` vs `_archive/superseded-inputs/orthof-*-flat-p3`，输入按文件名排序，非 mtime）

- **限值 20%（playbook 判据）：56 项对比，0 报警，exit 0** → 两版输入间导出/锚定参数稳定。
  报告 `regress/drift-report.json`。
- **限值 10%（报警路径演示）：8 项报警，exit 1**：
  `front WW −13.8%`、`front skirt_lum_split −13.9%`、`front warm_skin_lum +19.2%`、
  `back bright_neutral_b −14.5%`、`back skirt_lum_split +19.1%`、`left skirt_lum_split +13.3%`、
  `right bright_neutral_b +10.9% / g +10.0%`。
- **脚本第一跑就抓到导出方法自身缺陷**：旧版 p3 输入人物贴边，环 q99.9=54 → 公式得 372 → 空图 IndexError。据此把估计量改为 `min(ring_q75 + k·max(q75−q50,1), otsu)`（q75 取 bg 主导段、otsu 封顶防污染），`geometry()` 对空图 fail loud。这是"跨版本回归=可重复性机器判据"的第一个实证收益。

## ⑤ 分批回归对照表（regress4.py，四视，输入显式清单）

| 批 | 提交 | 四视结果（vs 前一版） | 关键指标（vs 基线 5380b287） |
|---|---|---|---|
| A1 契约→yaml | `bca06336` | **4/4 bit-identical**（sha256 相同，ΔE 0） | maskgate ALLPASS exit0 |
| A2 导出阈值 | `a458f372` | 非 identical（预期内） | cov 100→100；ΔE_mean 0.006–0.031；p95=0；dE>20 像素 6/9/37/95；line_px ↑ |
| A3 几何归一 | `9fbb9e52` | back bit-identical；front 56px / left 1367 / right 120 | 批内效应极小，裁剪目视无差 |
| A4 fg 加固+漂移 | `4d2080cb` | 非 identical | **终态 vs 基线**：cov 100→100；ΔE_mean 0.0074–0.0502；p95=0；line_px 15759→16831 / 10727→11687 / 9165→10173 / 9322→9979（全升） |
| 收编字面量 | `035559f8` | **4/4 bit-identical**（对 after-d） | 行为零变化，maskgate ALLPASS |

- 终态 vs 基线最大改动：front 裙区 +20643 px 从"刷成背景灰"变为"标为裙族"（`#B5B2B3` vs `#BAB7B7`，差 5/255，裁剪目视无差）；back bg +3606（贴边噪声出图）。
- 弃用实验留档 `regress/`：`fg_method=otsu` 会把银发切出图（hair 8200→1px）——Otsu 全图法**不可用**，仅作可选方法保留。

## ⑥ 自检：diff 新增裸阈值 = 0

`git diff 5380b287..HEAD -- build-nprcheck/flatpipe` 逐行扫描：
**新增数值比较全部解析为 `paramlib.contract(...)` / `paramlib.px(...)` / 当次导出值 / CLI 参数，裸阈值 0 处。**
首轮扫描曾命中 11 处（r0≥10、r−b≥8、r0≤18、chroma≤40、lum≥190、q=0.99、px<50、ring=20、max(4,…)），已全部收编进 yaml 并复跑验证（after-e 对 after-d **bit-identical**）。余留 `1e-9`（除零保护）、`1<<20`（IO 块）、直方图 bin 数等方法常数，非阈值。

---

## 追加项：产物版本化（用户 22:15 裁定 / review N7）

设计说明：`docs/architecture/k47-artifact-versioning.md`；实现：`build-nprcheck/flatpipe/runversion.py`。

- **选型理由（二选一取"写前归档"）**：下游仍读规范名（改名+指针要动 10+ 读点）、Windows 符号链接需提权、且与 `refs/_archive/` 既有约定同源；在"同样能回答第几版"前提下改动面最小。
- **runid** = `UTC时间戳 + sha256(thresholds.yaml)前6位`（例 `20261230T145144Z-b2b137`）——契约一改 runid 必变，同秒重复写自动加序号。
- **同帧 sidecar `<产物>.run.json`**：`runid / ts_utc / thresholds_sha256 / input{path, content_sha256} / gate{...} / archived_previous`——一次回答"第几版、输入是什么、过没过"。
- **接入写点**：flatpipe run_view（png+qc+crop）、report.json、maskgate-formal.json、regress4 清单、flatpipe_orthof verify json+compare png。QC/report 采用"归档"方案（N7 二选一）。
- **一次重跑归档演示**（同命令连跑两次）：
  ```
  out/char/p01/refs/_archive/versions/20261230T145144Z-b2b137/flatpipe-{front,back,left,right}-r11-after-d.png
  build-nprcheck/flatpipe/_archive/versions/20261230T145144Z-b2b137/qc-*-r11-after-d.json + crop-*-torso-*.png
  build-nprcheck/flatpipe/regress/_archive/versions/20261230T145144Z-b2b137/after-d.json
  build-nprcheck/flatpipe/masks/gates/_archive/versions/20261230T145222Z-b2b137/maskgate-formal.json
  + 各产物同帧 qc-*.run.json / after-d.json.run.json（内容见 ② 上方结构）
  两次输出 sha256 相同 → 版本化零行为差异
  ```
- 与人工账 `refs/VERSIONS.md`：人工账降级为抽查账（非脚本产物才补记）。
- 挂账：`detail_*` 系写点未接；`FP_SFX/FP_REGIONS` 环境变量选件（review N5）另案，sidecar 已可事后判定输入身份。

## 边界遵守

- 只读写本 worktree；**未触碰** flatpipe region_field 压平 pass（领地任务B）；未读写 k47-ai-character / k47-colorfix；未 push；¥0；源件只读。
- `build*/` 被 `.gitignore` 忽略（第 34 行 `build*/`），交付文件用 `git add -f` 纳入分支，否则回收 worktree 即丢失——**是否长期纳管请父会话裁定**。
- 未跑 CircleCI：本次为本地 commit、按令不 push；推送后由父会话按项目规则触发全平台验证（改动为 Python 脚本/文档，不参与 C++ 构建，但按规则仍属"非文档-only"提交）。

## 遗留（已写入 params 文档 §9，不蒸发）

1. 契约未迁 2 项：`flatpipe_orthof.face_vs_skin>=0.5`、enhance2 的 palette 双源 hex。
2. 导出未迁 23 项（cons_ok 十一族色距、L3 温度/暗度带、maskread 置信门 90/80 与投票 0.45、maskgate 裙中性谓词、生成链 fg/warm/skinI/darkI 等）。
3. 锚定未缩放 5 项（socks>100、face npz>200、maskread 20×20 角与 300/200 核、orthof socks 兜底 ≤45px、identity sidecar size）。
4. 压平 pass 常数：任务B。
5. 输入选择层（mtime-max、env 切换、QC 覆盖）：Top5 #1 / N1-N5 另案（QC 覆盖已由版本化解决）。
