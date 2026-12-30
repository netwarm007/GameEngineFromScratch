# K-47 图身份断言覆盖表（任务C 交付件，2026-12-31）

- 席位：断言闸席（worktree `k47-assert-gate`，分支 `agents/k47-assert-gate`）
- 判据：`docs/architecture/k47-character-modeling-playbook.md` §9.3/§9.4 + `build-nprcheck/flatpipe/REVIEW-independence-20261230.md` ④表 / Top5 第 3、4 项
- 范围：只动 identity 接线、断言添加、`maskgate_check.py` / `detail_maskapply.py`、本覆盖表；**maskread.py 算法、flatpipe.py 压平段(439-498)、阈值/yaml 未触碰**
- 机器可跑证据：`python test_identity_gates.py`（30 checks）、`python backfill_identity.py`、四视回归（下文 5 节）

---

## 1. fail-loud 改点（diff 摘要）

| 文件 | 改点 | 旧行为 | 新行为 |
|---|---|---|---|
| `flatpipe_orthof.py:26-32` | `try: import identity / except ImportError: identity=None` | import 失败=**无闸且无人知道** | `SystemExit("IDENTITY REJECT: identity module unavailable …")` |
| `flatpipe_orthof.py:247` | `if identity: identity.assert_view(FLAT, VIEW)` | 无 identity 时静默跳过 | 无条件断言 |
| `flatpipe_orthof.py:277-280` | `except SystemExit: fg={"PASS": False}` 包住 maskgate_formal.check | **会吞掉 IDENTITY REJECT** | 仅非 identity 的 SystemExit 转 PASS=False；`IDENTITY REJECT` 一律 `raise` |
| `gen_orthoflat.py:22-27` | `except ImportError: identity=None` + `if identity:` / `identity and …` | 写侧 sidecar 与断言都可能静默消失 | import 失败=SystemExit；`write_meta`/`assert_view` 无条件执行，且断言前移到读字节之前（:112） |
| `flatpipe.py` / `maskgate_formal.py` / `detail_orthof_enhance2.py` / `maskgate_check.py` / `detail_maskapply.py` / `maskread.py` | 无 identity 依赖 | — | 统一 `except ImportError → SystemExit` fail-loud 装载（9 个模块全覆盖，见 §4.3） |
| `identity.py` `assert_view`（**写侧未动**） | 只校验 view+hash | sidecar `size` 是死数据(V11) | `size` 存在即校验（PNG 类），npz 无 size 跳过；拒绝消息仍以 `IDENTITY REJECT` 开头 |

**没有任何 try-except 吞掉断言失败**：全链 `except SystemExit` 仅两处——`identity.py:71`（自带 rejecttest 夹具）与 `flatpipe_orthof.py:277`（已改为 identity 必须 re-raise）。

辅助接线（identity 写侧函数本身未改）：
- `flatpipe.py:847` `run_view` 保存输出同帧 `write_meta`（§9.4 生成同帧写入）；
- `flatpipe_orthof.py:116` gen_mask 落盘同帧 `write_meta`；`:288-289` 拒收改名时 sidecar 随文件一起移动（元数据永不与字节分离）；`:237` regions npz 落盘同帧 `write_meta`；
- 新增 `backfill_identity.py`：为存量 canonical mask / regions npz / flatpipe 输出回填 sidecar（幂等，已有 sidecar 保留其出处字段）。

## 2. 覆盖表（复制自 REVIEW ④4a 表 16 点，逐点标注；行号为改后实测）

| # | 文件:行（改后） | 读取对象 | 状态 | 证据 / 理由 |
|---|---|---|---|---|
| 1 | `flatpipe.py:100`（load_l0，原:88） | VIEWS 四个 R2 主链输入 | **已断言** | `identity.assert_view(path, view)` 于 `Image.open` 之前；view=None 也拒（sidecar view 永不为 None）；测试 S1。本 worktree 四件已归档 `refs/_archive/legacy-chain/` → 回归不走该链，见 §6 遗留 |
| 2 | `flatpipe.py:266` region_field（原:254-257） | `masks/canonical/mask-<view>-orthof.png` | **已断言** | 断言收进 maskread 引擎（`maskread.py:58`），region_field 无论谁调用都过闸；测试 S5/S10/S11 |
| 3 | `flatpipe.py:366 / 587 / 630`（原:351/564/606） | regions `np.load` ×3 | **已断言 + content hash** | 三处均 `assert_view(npz, view)`（sidecar=view+sha256，`backfill_identity.py` 回填）；测试 S3a/S3b/S3c（S3c 与 S3b 同路径同表达式，真实链路 `_rzp` 先触发） |
| 4 | `flatpipe_orthof.py:247`（原:235） | FLAT（n1 输入） | **已断言** | 静默门已删，无条件断言；测试 S4 |
| 5 | `flatpipe_orthof.py:116`（原:108） | urlretrieve AI mask 落盘 | **写侧已接线** | 落盘同帧 `write_meta`，读侧由 maskread 断言覆盖；拒收改名时 sidecar 同步移动（:288-289） |
| 6 | `flatpipe_orthof.py:314` make_compare（原:294） | outp/mp/FLAT 三件拼图 | **豁免** | 纯可视化对比图输出，不进任何下游消费；其三件输入本身均已在 1/2/4 点断言 |
| 7 | `maskread.py:58`（原:35） | 任意 mask（唯一解码引擎入口） | **已断言** | `read(mpath, MK, view=None)`：view 由调用方传入，缺省从文件名解析，解析失败=`SystemExit` 拒载（不静默）；测试 S5/S5b |
| 8 | `maskgate_formal.py:61`（原:45） | `flat_of(v)` 闸门输入 | **已断言** | `assert_view(fp, v)` 于 `Image.open` 前；测试 S6 |
| 9 | `maskgate_formal.py:84`（原:67） | regions npz | **已断言 + hash** | 测试 S7 |
| 10 | `detail_orthof_enhance2.py:71`（原:62） | flat n1（增强源） | **已断言** | 测试 S8 |
| 11 | `detail_orthof_enhance2.py:78`（原:67） | `flatpipe-<view>-orthof.png`（增强目标） | **已断言** | 测试 S9；sidecar 由 `flatpipe.py:847` 同帧写入 + 回填 |
| 12 | `identity.py:88`（原:63） | ortho-src 四件 | **豁免（写侧）** | backfill 写侧函数，本席未改写侧语义；其产出 comp/n1 已在读侧（#10/S17）被断言 |
| 13 | `detail_maskapply.py:44/70`（原:38） | `mask-<view>.png` + `flatpipe-<view>.png` | **已断言** | 本地简化解码器已删除→`maskread.read(..., view=view)`（引擎断言）；目标输出另加 `assert_view`；测试 S11/S12 |
| 14 | `maskgate_check.py:45/56`（原:25/43） | canonical mask + flat | **已断言** | 同上改调 maskread + flat `assert_view`；测试 S10。**注**：flat 选件 glob 仍指已归档的 `*-flat-p3-*`（选件治理=Top5-1，不在本席边界）→ 脚本在选件行即失败，改动前同样失败 |
| 15 | `r1_front.py:41-55`、`rework7_hardware.py:48-54` | flat、mask、输出 | **部分豁免** | mask 读取经 maskread → **已断言**；flat/输出读取=**豁免**：一次性复盘诊断脚本（r1/rework7），不进产线、无下游消费；若复活须补断言（已在此挂账） |
| 16 | `mask_from_flat.py:34` | flat n1 | **豁免（guard 已覆盖）** | `:3-5` 执行即 `SystemExit`（det mask 禁令），读图点不可达 |

**canonical 读图点（#1-#14、#16）= 15/15 已断言或有豁免理由；#15 为诊断脚本，mask 半边已断言。断言点 0 处带"可配置跳过"开关；0 处裸阈值新增（§9.1 红线）。**

## 3. 双解码器处置（Top5-4）

**处置 = 改调用（不是 deprecated 拒跑）**，理由：
1. 两文件的输入语义仍有效（canonical mask / flat 输出都在），改调成本各约 6 行，低于写并维护一份 deprecated 说明的成本；
2. 保留旧解码器即使加 SystemExit 也仍把"第二套 seg 语义"留在仓库里——本任务的目标正是让 `maskread` 成为**唯一**语义来源；
3. 改调后两脚本可被测试直接驱动（S10/S11/S12），deprecated 拒跑则永远无法验证。

改动：
- `maskgate_check.py`：删除本地 `seg_of` 解码器 → `maskread.read(mpath, MK, view=view)`；顶层循环收进 `main()` + `__main__` 守卫（否则无法 import 测试）；缺类按 maskgate_formal 语义取 0 像素（maskread 的有效图例可能不含该类）。
- `detail_maskapply.py`：删除本地 `load_mask` 解码器 → `maskread.read(..., view=view)`；目标输出加断言。
- **maskread.py 算法未动**（只在入口前加身份断言与 view 解析）。

差异说明（反例测试 ② 输出，4 张 canonical mask 全测）：

| view | 联合分类像素中标签不一致 | 仅 maskread 判出 | 仅旧解码器判出 |
|---|---|---|---|
| front | 0.01% | 2701 px | 126 px |
| back | 0.06% | 1721 px | 43 px |
| left | 0.01% | 1961 px | 139 px |
| right | 0.02% | 1757 px | 37 px |

解读：不一致集中在**弱置信/细线像素**——旧解码器 `conf<80` 单点最近图例、无 5×5 多数投票、无有效图例自校准，会把 AA/细线散到邻类（maskread 立册原因）。back 视图旧解码器多出 2 个"类"（12 vs 10）= 有效图例校准判定该类在本图不存在，旧解码器却给出 phantom 类。**两文件已不含本地解码器（测试 ② 仓库检查通过）**，故"同一 mask 不同脚本读出不同 seg"的架构谎言已消除。

## 4. 反例测试输出（`python test_identity_gates.py` → **30 checks, 0 failed, exit 0**）

### 4.1 ① 喂错视图 → 每个新断言点 IDENTITY REJECT（17/17）
```
[PASS] S1 flatpipe.load_l0            sidecar view=front expected=back
[PASS] S5 maskread.read(view=)        sidecar view=front expected=back
[PASS] S5b maskread.read(unparseable name)  cannot derive view … pass view= explicitly
[PASS] S6 maskgate_formal flat input  sidecar view=front expected=back
[PASS] S7 maskgate_formal regions npz sidecar view=front expected=back
[PASS] S3a flatpipe.region_field npz  sidecar view=front expected=back
[PASS] S3b flatpipe.run_view npz (_rzp)      sidecar view=front expected=back
[PASS] S3c flatpipe npz assert (expression)  sidecar view=front expected=back
[PASS] S4 flatpipe_orthof.main FLAT   sidecar view=front expected=back
[PASS] S8 enhance2.load_flat          sidecar view=front expected=back
[PASS] S9 enhance2.run target         sidecar view=front expected=back
[PASS] S10 maskgate_check.seg_of      sidecar view=front expected=back
[PASS] S11 detail_maskapply.load_mask sidecar view=front expected=back
[PASS] S12 detail_maskapply target    sidecar view=back expected=front
[PASS] S17 gen_orthoflat src (expression)   sidecar view=front expected=back
[PASS] S18 no sidecar                 no sidecar for …\orphan.png
[PASS] S19 size drift                 size 1024x1024 != sidecar [512, 512]
```
正面控制：24 个 canonical 文件在**本 view 下全部 PASS**（闸门不误杀），maskread 自 view 解码正常（12 类）。

### 4.2 ② maskread vs 两旧解码器
见 §3 表（4/4 视图均有差异 + 仓库内已无第二解码器，2 checks PASS）。

### 4.3 ③ import 断链模拟 → fail-loud（9/9）
子进程以 meta_path 钩子让 `identity` 抛 `ImportError("simulated identity breakage")`，再 import 各模块：
```
[PASS] maskread / flatpipe / flatpipe_orthof / maskgate_formal /
       detail_orthof_enhance2 / maskgate_check / detail_maskapply /
       gen_orthoflat / backfill_identity
       — exit=1, continued=False, stderr=IDENTITY REJECT: identity module
       unavailable (simulated identity breakage) …
```
即：任一模块在 identity 断链时**进程退出、打印 IDENTITY REJECT、不打印 CONTINUED**；改动前 `flatpipe_orthof`/`gen_orthoflat` 会 `CONTINUED`（identity=None 静默放行）。

## 5. 四视回归（不回退数）

同一命令、同一输入，改动前（base）vs 改动后（post）：
- `maskgate_formal.check` ×4 视图：**4/4 PASS → 4/4 PASS**；结果 JSON SHA256 **完全一致** `9B8B8BE991B59484B7AAF3921F7A87DD790FD3AC167C20717DB49F9B56CCA4EC`（`maskgate-base.json` vs `maskgate-post.json`）。
- `flatpipe.run_view` ×4 视图（`FP_REGIONS=regions-orthof-<v>.npz`）：结果 JSON SHA256 **完全一致** `00AA51E20F51E16958AACFBD4D9BD1DBD2867BFC8FD13105D15D44711418AA5D`。
  - 关键指标逐视图相同：`region_mode=mask`、`coverage_pct=100.0`、`orientation_ok=True`、`line_px` 15759/10727/9165/9322、`face_px` 4354/3645/3724/3735、drift/bleed 全同。
- 输出 PNG SHA256 逐视图相同（bit 级一致）：
  - front `76CF9CFC…15C640`、back `75BDCDD0…C2891829`、left `B656B954…B834969`、right `3F59C5A8…3F4BCC6`（base 与 post 各一次，值相同）。
- 冒烟：`python flatpipe_orthof.py front` → `FLAT input … regions already exist` exit 0（S4 断言通过）；`python detail_maskapply.py` → 4×`mask-missing` exit 0（存量输入缺失，行为与改前一致）。
- 全程 ¥0（无任何 API/生成调用），未读写其它 worktree（`K47_WORKTREE` 显式指向本 worktree；默认值未改）。

## 6. 遗留与交接（诚实挂账）

1. **legacy VIEWS 四输入缺 sidecar**：本 worktree 内 `R2*.png` 已在 `refs/_archive/legacy-chain/`，refs 根无副本 → `python flatpipe.py` 主链在本 worktree 本就不可跑（改动前即缺输入）；在 k47-ai-character worktree 合并后，四件在 refs 根但无 sidecar → 会按 §9.4 **拒载**，需执行一次 `python backfill_identity.py`（`LEGACY` 映射已内置）后恢复。这是刻意行为：拒载 > 静默放行。
2. **`maskgate_check.py` 的 flat 选件仍指 `*-flat-p3-*`（已归档）**：脚本在选件行 IndexError（改前同样失败，非本次引入）；输入清单/glob 治理属 Top5-1，未越界改动。其 mask 侧已由测试 S10 直接驱动验证。
3. **fingerprint 字段仍未进入断言内容**：本席把 `size` 从死数据变活（S19 覆盖），fingerprint（head_skin_px/eye_blue/fig_cx）复算需要与 backfill 完全同口径的谓词，口径漂移会造成假阴性——挂账给下一迭代（复用 `identity.py __main__` 的实测口径实现 `assert_fingerprint`），不在本任务边界内宣称完成。
4. `r1_front.py` / `rework7_hardware.py` 的 flat/输出读取豁免（#15），复活时须补断言。
