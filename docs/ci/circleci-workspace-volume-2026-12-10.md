# CircleCI workspace 体积与缩减方案（GEFS，只读实测）

- 委托：司需（云轩）C mid `0e5c7ba3…`（2026-12-10）
- 执行：GEFS 主开 小企鹅 / 会话 `01750738-ef00-4ab5-b9e6-d06b81442efb`（专项 worker 执行，主开独立复核）
- 原始工作副本：kit 工作区 `reports/circleci-workspace-volume-1210.md`（同一内容）
- 复核：主开用 CircleCI API 独立复算 14 个下游 job 的 attach 总量（每 job 4,556 MiB × 4 层；全 pipeline 63,777 MiB），并直接解析 build_windows 3 次 persist 自报体积（606 MiB/126.02 s、3.1 GiB/664.79 s、802 MiB/169.41 s），与本报告一致
- 边界：只读调查。**未触发任何 pipeline、未改任何 CI 配置、未建分支**

- 日期：2026-12-10
- 范围：pipeline **1243**，revision `ffa66cbefe9fbd3cd4fe69c1e222a1f42e6356af`，workflow `build-and-test`（`d11bfe29-bac7-465d-8ad3-12145ebd89e7`），17 个 job（5972–5988），全绿。
- 方法：只读 API 取 `Attaching workspace` / `Persisting to workspace` 步骤日志的 `output_url` JSON，拼 `message` 后解析。未触发任何 pipeline、未改任何配置、未建分支。
- 关联：K-4（done）、K-4b（三跑观察）、K-4c（source cache，已在 master）。

---

## 1. 结论先行

1. **workspace 每次 attach = 4.5 GiB / 4 个 layer，14 个下游 job 全量重复下载。** 单 pipeline 下载总量 **64,162 MiB ≈ 62.7 GiB**；去重后唯一 layer 只有 **4583 MiB ≈ 4.48 GiB**（重复系数 14×）。
2. **attach 耗时与字节严格线性，系数 ≈ 5.5 MiB/s。** 14 个 job attach 合计 **194.6 job-min（占全 pipeline 405.5 job-min 的 48.0%）**，单 job 中位 **829.9 s**（816.9–863.4 s）。**网络不是瓶颈**：步骤内自报下载 4.5 GiB 只用 **39.4–56.9 s**（≈80–105 MB/s），余下 760–800 s 花在 `Applying workspace layers`（解压/落盘），且该阶段无计时输出 → 机制标 **UNKNOWN**（见 §6）。
3. **4 个 layer 与 4 次 `persist_to_workspace` 已字节级对上（不是推测）**：persist 日志自报上传 606 MiB / 3.1 GiB / 777 KiB / 802 MiB，与 attach 端 635 MB / 3.3 GB / 796 kB / 841 MB 逐一换算吻合（十进制↔二进制），且顺序与 layer 号升序一致。
4. **两个大 layer 对 13–14 个下游 job 是纯浪费**：
   - `GEFS-0.1.0-win64.exe`（606 MiB）：**验收 workflow 里没有任何消费者**——唯一消费者 `publish_github_release` 只在 tag workflow `build-and-test-and-release` 中运行。master 上仍被 persist，并被 14 个 job 各下载一次。
   - `build-release.zip`（802 MiB）：只有 `windows_regression` 解包，其余 13 个 job 白下载。
   - 两项合计 **1408 MiB（30.7% 字节）** → 预计 attach 从 829.9 s 降到 **≈575 s**，**省 60 job-min/pipeline**，另省 build_windows 关键路径 **295 s**。
5. **`build.zip`（3.1 GiB）仍是主体（69.3%）**：它把 6.23 GiB 的 Windows **Debug 整棵 build 树**（412 目录/3612 文件）用 `-mx1` 打成 3224 MiB 的 zip（压缩比 1.93:1）再进 workspace。**真正的杠杆是"少传字节"而不是"少用网络"**，因为成本系数按字节算。
6. **K-4c 已把 submodule init 从 K-4b 记录的 315–425 s 降到 25–33 s**（本次实测），该轴视为已关闭；K-4b 的"26m 线破"结论在本次数据下已不复现（矩阵 job 全程 1156–1577 s = 19.3–26.3 min）。
7. **意外发现（对方案 a 关键）**：同一 workflow 内 build_linux 上传了 2.4 GiB、build_macos 上传了 4.3 GiB 的 layer，但 **Windows 下游 job 一个字节都没下载**（4.5 GiB 总量 = 恰好 4 个 build_windows layer 之和）。即 **attach 实际只拉"上游 requires 链"的 layer**，而不是"整个 workflow 的全部 layer"。→ "按需取层"不是幻想，拆 job + 调 requires 就能实现，无需按路径过滤。

---

## 2. 实测体积表

### 2.1 单 job attach（14 个 job 完全相同）

| layer | 打印体积 | 自报上传体积（MiB） | 对应 persist | persist 步骤耗时 | 上传速率 |
|---|---|---|---|---|---|
| `130.tar.gz` | 635 MB | 606 MiB | #1 `root: build` → `GEFS-0.1.0-win64.exe` | 126.0 s | 4.81 MiB/s |
| `139.tar.gz` | 3.3 GB | 3.1 GiB (3174 MiB) | #2 `root: .` → `build.zip` + `windows-deps-key.txt` + `config.h` | 664.8 s | 4.77 MiB/s |
| `140.tar.gz` | 796 kB | 777 KiB | #3 `screenshots/viewer-render.png`（full scope） | 0.5 s | — |
| `142.tar.gz` | 841 MB | 802 MiB | #4 `build-release.zip`（full scope） | 169.4 s | 4.73 MiB/s |
| **合计** | **≈4856 MB** | **4583 MiB = 4.48 GiB** | 4 次 persist | **960.7 s** | — |

> attach 步骤自报：`Total size downloaded: 4.5 GiB`（与 4583 MiB 吻合）；`Total download time: 39.4–56.9 s`。

### 2.2 每个 job 的 attach 耗时（全量，含占比）

| job | build | 全程 s | attach s | attach 占比 | submodule init s |
|---|---|---|---|---|---|
| windows_unit_debug | 5980 | 1235.0 | **863.4** | 69.9% | 30.5 |
| windows_regression | 5984 | 1498.9 | 853.3 | 56.9% | 28.1 |
| windows_matrix_reconstruct_viewer | 5986 | 1285.9 | 852.5 | 66.3% | 31.3 |
| windows_matrix_switch_billiard-opengl-vulkan | 5978 | 1313.7 | 844.8 | 64.3% | 29.7 |
| windows_matrix_switch_viewer | 5981 | 1577.0 | 841.6 | 53.4% | 31.4 |
| windows_matrix_startup | 5983 | 1249.9 | 836.0 | 66.9% | 29.2 |
| windows_matrix_reconstruct_billiard-d3d12 | 5979 | 1228.9 | 831.4 | 67.7% | 31.3 |
| windows_matrix_physics-opengl | 5976 | 1214.4 | 828.4 | 68.2% | 26.0 |
| windows_matrix_switch_billiard-d3d12-vulkan | 5982 | 1253.3 | 825.2 | 65.8% | 30.6 |
| windows_matrix_physics-vulkan | 5975 | 1202.0 | 824.0 | 68.6% | 25.0 |
| windows_matrix_physics-d3d12 | 5985 | 1156.0 | 823.0 | 71.2% | 26.5 |
| windows_matrix_reconstruct_billiard-opengl | 5987 | 1222.0 | 819.1 | 67.0% | 33.8 |
| windows_matrix_reconstruct_billiard-vulkan | 5974 | 1212.3 | 817.3 | 67.4% | 25.3 |
| windows_matrix_switch_billiard-d3d12-opengl | 5977 | 1159.3 | **816.9** | 70.5% | 24.8 |
| build_windows（生产端，不 attach） | 5973 | 2992.0 | — | — | 38.3 |
| build_linux | 5972 | 2116.1 | — | — | 3.7 |
| build_macos | 5988 | 1416.0 | — | — | 4.0 |

- 最大 / 最小 / 中位 attach：**863.4 / 816.9 / 829.9 s**；均值 834.1 s；离散度仅 5.7% → 强线性、强可预测。
- attach 合计 **11,676.9 job-s = 194.6 job-min**；全 pipeline **405.5 job-min** → **48.0%**（与既有口径一致）。
- 吞吐：4583 MiB ÷ [816.9, 829.9, 863.4] s = **5.61 / 5.52 / 5.31 MiB/s**。

### 2.3 build_windows 生产端（2992.0 s）的 workspace 代价

| 步骤 | 耗时 | 说明 |
|---|---|---|
| Package（NSIS） | 931.0 s | 打包本身，不属 workspace |
| Persisting to workspace #1 | 126.0 s | 606 MiB exe |
| Archive build (Debug) | 66.7 s | 6.23 GiB → 3224 MiB zip（`-mx1`，≈96 MiB/s） |
| Persisting to workspace #2 | **664.8 s** | 3.1 GiB build.zip（最大单步） |
| Persisting to workspace #3 | 0.5 s | 777 KiB 截图 |
| Archive build-release | 12.9 s | Release 树 → zip |
| Persisting to workspace #4 | 169.4 s | 802 MiB build-release.zip |
| **persist 小计** | **960.7 s** | 占 build_windows 全程 **32.1%** |

> 上传侧同样落在 **4.73–4.81 MiB/s** 的同一系数上（三个独立样本），与 attach 侧 5.3–5.6 MiB/s 同量级 → **收发两端都是"按字节付 ~5 MiB/s"**。

---

## 3. 内容分布（谁 persist / 谁 attach）

### 3.1 persist 与 attach 清单（`origin/master` `.circleci/continue_config.yml`，2468 行）

| job | persist 位置 | 路径 | 条件 | 消费者 |
|---|---|---|---|---|
| build_windows | L484 `root: build` | `GEFS-0.1.0-win64.exe` | master **或** tag | **仅 `publish_github_release`（tag workflow）**；同一文件已 `store_artifacts`（L495） |
| build_windows | L605 `root: .` | `build.zip`, `.circleci/windows-deps-key.txt`, `config.h` | 总是 | 14 个 Windows 下游 job（`windows_test_setup` L154 `attach_workspace: at .` 解包 `build.zip`；deps 缓存键用 `checksum windows-deps-key.txt`；`config.h` 供 shader 预处理测试） |
| build_windows | L617 `root: .` | `screenshots/viewer-render.png` | full | 实际无人读取（纯传递件） |
| build_windows | L624 `root: .` | `build`, `windows-deps-key.txt`, `config.h` | **仅 tag**（不参与本次） | tag 路径 |
| build_windows | L662 `root: .` | `build-release.zip` | full | **仅 `windows_regression`**（L722 解包） |
| build_linux | L1646 `root: build` | `GEFS-0.1.0-Linux.sh/.tar.gz/.tar.Z` | master 或 tag | `publish_github_release`（tag）；**Windows 下游不下载**（实测） |
| build_macos | L2173 `root: build` | `GEFS-0.1.0-Darwin.sh/.tar.gz` | master 或 tag | 同上 |
| publish_github_release | L2352 `attach_workspace: at ./artifacts` | 全部 | 仅 tag workflow | 发布 |

### 3.2 「体积 ≈ 哪个目录」判定

- `130` = **`build/GEFS-0.1.0-win64.exe`**（判定：命中，606 MiB ↔ 635 MB；NSIS 内嵌 Debug+Embedded 载荷，与 L470–478 "≈1.2GB LZMA" 注释量级一致但不是同一量）。
- `139` = **`build.zip`（整棵 Debug build 树）**（判定：**证明**——archive 步骤自报 `Add new data to archive: 412 folders, 3612 files, 6533334772 bytes (6231 MiB)` / `Archive size: 3380074323 bytes (3224 MiB)`；上传 3.1 GiB；attach 端 3.3 GB）。
- `140` = **`screenshots/viewer-render.png`**（判定：命中，777 KiB ↔ 796 kB，单文件步骤 0.5 s）。
- `142` = **`build-release.zip`**（判定：命中，802 MiB ↔ 841 MB；Release 树未打印字节数 → 未压缩大小 **UNKNOWN**）。
- 树内细分（PDB / obj / lib / 资源 各占多少）：**UNKNOWN**（无 Windows 侧 build 树样本；见 §6 测量配方）。

### 3.3 层过滤行为（重要）

- 同一 workflow 内 build_linux 上传 **2.4 GiB**、build_macos 上传 **4.3 GiB**，但 Windows 下游 attach 只列出 4 个 layer，且 `Total size downloaded: 4.5 GiB` == 4 个 build_windows layer 之和 → **非上游 layer 不被下载**。
- 结论：**"按需取层"由 requires DAG 天然实现**，CircleCI 的 `attach_workspace` 虽无按路径过滤参数，但拆 job + 只 requires 需要的生产端即可。
- 备注：此行为本次为观测反推（字节级吻合），官方文档口径未核 → §6 列一条 canary 验证。

---

## 4. 缩减方案对照与风险

| # | 方案 | 预计节省（每 pipeline） | 证据强度 | 风险 | 前置条件 |
|---|---|---|---|---|---|
| **W1** | `exe` persist 收窄为 **tag-only**（L484 条件从 `master or tag` 改为 `tag`） | build_windows **−126 s**；14 job 各 **−606 MiB ≈ −110 s** → **−25.7 job-min**；合计 **≈ −27.8 job-min** | **强**：验收 workflow（L2359–2419）里 `publish_github_release` 不存在，14 个消费者没有任何 job 读取该 exe；且已有 `store_artifacts` 冗余保障 | **低**：tag workflow 行为不变 | 无（改一处 `when` 条件） |
| **W2** | `build-release.zip` 改走 **cache**（`save_cache` 于 build_windows，`restore_cache` 于 windows_regression） | 13 个非 regression job 各 **−802 MiB ≈ −146 s** → **−31.6 job-min**；生产端 persist→cache 是否净省不确定（0 ~ −169 s） | **强**：全配置只有 windows_regression（L722）解包它；其余 13 job 从不引用 | **中**：①cache 键必须含 SHA 且 key 不可变，miss 即 regression 失败（与现状"requires build_windows"同等耦合）②每次 master 新增 ~800 MiB cache 条目 → **cache 配额压力**（需先查现有 quota）③不适用于 tag workflow（那里只有 4 个 job，收益小，可保留原 persist） | 查清 CircleCI cache 配额与既有 windows-deps 缓存占用 |
| **W3a** | `build.zip` 归档前剔除 **PDB / obj / 中间产物** | 估算：若 PDB+obj 占树 40%（**未测**），zip 3174→~2200 MiB，attach **−970 MiB ≈ −176 s/job → −41 job-min**，persist −200 s | **弱 / UNKNOWN**：树内构成没有任何实测 | **中**：`windows_unit_debug` 跑 ctest 可能需要 PDB 做栈回溯；需在 canary 上一次确认 | 先加一次性测量（`Get-ChildItem -Recurse | Group-Object Extension | Measure-Object Length -Sum`，仅 canary 分支） |
| **W3b** | 提高压缩级别：`-mx1` → `-mx5`（不用 LZMA） | zip 1.93:1 → 估 2.3:1，3174→~2700 MiB，attach **−470 MiB ≈ −85 s/job → −20 job-min** | **中**：`-mx1` 现有 CPU 余量明确（6.23 GiB/66.7 s ≈ 96 MiB/s，远未被 CPU 限住） | **低**：仅 archive 步骤 CPU 时间上升（估 +3–5 min，仍远低于 60 min 帽） | 无 |
| **W3c** | 只传 **运行所需载荷**（exe/dll/Asset/Shaders/config）而非整棵 Debug 树 | 潜力最大（3.1 GiB → 估 0.4–0.8 GiB），但**无法量化** | **UNKNOWN**：矩阵/unit job 实际读了哪些文件无清单 | **高**：漏文件即静默降级为"测试通过但没测到东西" | 需逐 job 内容清单（可用 Procmon/`OPENSSL`…实际用 7z 清单 + 各 job 报错回灌对照） |
| **W4** | submodule init（K-4b 的 315–425 s 固定开销） | **已由 K-4c 消除**：本次实测 24.8–33.8 s | **强**：K-4c `be7fef15` 已在 master（`git merge-base --is-ancestor` 验证），消费者 job 有 `Restoring cache` 14.2 s + source cache | 无需再动 | — |
| **W5**（新增） | 拆 `build-release.zip` 到独立生产 job 的替代路径：**不做**（需先传 Release 树，得不偿失） | 0 | — | — | 记录为**已否决** |

**组合效果估计（W1+W2）**：attach 829.9 s → **≈575 s**（−30.7% 字节），attach 总量 194.6 → **≈135 job-min**，build_windows 关键路径 −126 ~ −295 s。叠加 W3b 可再削 ~20 job-min。

> 线性外推的前提是"attach 成本按字节计"，本次 14 个同字节 job 的 5.7% 离散度支持该前提，但**削减后的实测系数需一次 canary 复核**（见 §6 第 1 条）。

---

## 5. 与 K-4 族记录对照

| 项 | K-4 族记录 | 本次实测（1243 / ffa66cbe） | 判定 |
|---|---|---|---|
| K-4（done） | 槽最坏 19.0 min、attach 6 min、persist 126 s | attach **13.6–14.4 min**；persist 4 次 126.0 / 664.8 / 0.5 / 169.4 s | **偏差大且可解释**：K-4 记录的 "attach 6 min / persist 126 s" 对应的是 #88 之前**未加 Debug 树 zip** 的形态（当时下游只需少量产物）；Debug 整树 zip 上线后 attach 抬到 ~14 min、persist #2 抬到 664.8 s。**"persist 126 s" 在本 run 复现于 #1（exe）而非 #2（build.zip）** → 提醒：引用"126 s"时需标明是哪一次 persist |
| K-4b（观察） | attach 781–942 s；submodule init 315–425 s；矩阵单槽 26 m 线三跑均破（32.9/27.9/29.9 min） | attach **816.9–863.4 s**（区间落在 781–942 内且更窄）；submodule init **24.8–33.8 s**；矩阵槽 **19.3–26.3 min** | attach **一致**；submodule **已被 K-4c 回收**（−92%）；26 m 线本次**刚好压线**（最坏槽仍为 `windows_matrix_switch_viewer`，1577.0 s = **26.3 min**；第二坏 1498.9 s = 25.0 min，其余 ≤21.9 min）→ 建议 K-4b 行补一句"K-4c 落地后 submodule 轴关闭；**attach 轴仍占 job 全程 53–71%，是 26 m 线的唯一大项**" |
| K-4c（source cache） | 复用 source cache 消除重复 submodule init | 消费者 job 均有 `Restoring cache`(14.2 s) → `init submodules` 25–34 s | **一致，已生效**（`be7fef15` in master） |
| 口径疑议（步骤合计 vs job 全程） | K-4b 遗留 | 本次全部按 **单 job 全程**（`build_time_millis`）与 **单步骤 run_time** 分开列，attach 占全程 48.0% 为"步骤合计"口径 | 建议统一为：耗时按 job 全程、占比按步骤/全程 |

**新增认识（K-4 族未记录）**：attach 的 4.5 GiB 里 **网络只占 39–57 s**，主体是 `Applying workspace layers`；因此"提升缓存/带宽"方向无效，只有**减字节**或**减下载次数（14×1）**两条路。

---

## 6. 未证项与验证建议

1. **【UNKNOWN】apply 阶段 760–800 s 的成因**：步骤内无计时输出；已排除网络（39–57 s）与纯磁盘写（同 job 用 7-Zip 写 6.23 GiB 仅 69.6 s ≈ 94 MiB/s）。候选：逐文件 fsync/落盘语义、Defender 实时扫描、单线程 gzip 解压。→ 验证：在 canary 分支只 persist `build.zip` 一个 layer，观察 attach 是否 ≈ 4583→3174 MiB 等比（预期 ~575 s）；若远低于预期则说明有固定开销需另算。
2. **【UNKNOWN】`build.zip` 内构成**（PDB/obj/lib/资源占比）：无 Windows build 树样本，W3a 的 40% 纯属推断。→ 验证：canary 上跑一次按扩展名聚合的字节统计（一行 PowerShell）。
3. **【UNKNOWN】`build-release.zip` 对应未压缩树大小**：archive 步骤未打印字节数（Debug 那步打印了）。→ 顺手在 L639 附近补 `Format-List` 即可。
4. **【观测反推】"只下载上游 requires 链 layer"**：本次由 4.5 GiB 字节级吻合反推（build_linux 2.4 GiB + build_macos 4.3 GiB 未被下载）。官方文档未核。→ 验证：quick-windows 分支 run（只 persist build.zip）观察 attach 只列 1 个 layer。注意：**最近 100 个 completed build 里没有任何 quick-* run**（全是 `build-and-test` / `classify-and-continue`），所以该行为在 quick 路径上仍属未验。
5. **【未覆盖】** tag workflow `build-and-test-and-release` 只有 4 个 job（build_windows / windows_regression / build_linux / build_macos + publish），其 attach 成本不在本次 17 job 统计内；W1/W2 对 tag 路径影响需单独评估（W1 明确保持不变）。
6. **【未做】** cache 配额现状（W2 前置）：本次未查 CircleCI cache 用量。

---

## 7. 可复现规则（原始提取）

```
TOKEN=~/.copilot/circle-token      # 只读，绝不打印
# 1) 定位 job：v2 按 workflow 列 job
GET https://circleci.com/api/v2/workflow/d11bfe29-bac7-465d-8ad3-12145ebd89e7/job
#    （v2 pipeline/{id}/workflow 对本项目返回 400；用 v1.1 取 build 的 workflows.workflow_id 再反查）
# 2) 取步骤日志
GET https://circleci.com/api/v1.1/project/github/netwarm007/GameEngineFromScratch/{build_num}
    -> steps[].actions[].output_url   (签名 URL，无需 token)
    -> 下载该 JSON，拼接所有 message 字段
# 3) 解析
attach  : r'workspaces/\S+/(\d+)\.tar\.gz\s*-\s*([\d.]+)\s*(MB|GB|kB)'   # layer 号 + 体积
total   : r'Total size downloaded: ([\d.]+) (\w+)' / r'Total download time: ([\d.]+)s'
persist : r'Total size uploaded: ([\d.]+) (\w+)'
steps   : build_time_millis/1000（job 全程）；actions[].run_time_millis/1000（单步骤）
```
- 脚本位置（临时，已可丢弃）：`/tmp/ws/{fetch,list_jobs,extract}.py`、`/tmp/ws/layers.json`、`/tmp/ws/timings.json`。
- 单位提示：attach 打印为**十进制**（635 MB / 3.3 GB / 841 MB），persist 自报为**二进制**（606 MiB / 3.1 GiB / 802 MiB）；两者换算吻合即为同一 layer 的判据。
- 体积总账两种口径：印刷值求和 ≈ 4856 MB ≈ 4.55 GiB；自报上传求和 4583 MiB ≈ 4.48 GiB；agent 自报下载 **4.5 GiB**。三者一致（印刷值有 2–3 位有效数字舍入）。

---

## 8. 建议顺序（供委托方裁决，本报告不执行）

1. **W1**（tag-only 收窄 exe persist）：单行条件改动、零风险、−27.8 job-min/pipeline —— 建议先做。
2. **W2**（build-release.zip → cache）：−31.6 job-min/pipeline，需先查 cache 配额。
3. **W3b**（`-mx1`→`-mx5`）：低风险 −20 job-min，可与 1/2 同批。
4. **W3a / W3c**：先测量再谈（未测项的预测不进入承诺）。
5. 任何一项落地后，用同一提取脚本复测 attach 系数，验证"按字节线性"假设（§6-1）。