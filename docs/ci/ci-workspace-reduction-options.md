# CI workspace 缩减方案：预期收益与潜在风险（W1 / W2 / W3b）

- 状态：**决策文档，未实施**。本文不含任何生产 CI 变更；对应 patch 需另行授权后走分支验证。
- 依据数据：pipeline **1243**（revision `ffa66cbe…`，workflow `build-and-test`，17/17 绿）与 **1239**（`44e2c001…`，17/17 绿）
- 数据文件：`docs/ci/circleci-baseline-jobs.md`、`docs/ci/circleci-baseline-steps.md`、`docs/ci/circleci-workspace-volume-2026-12-10.md`
- 关联：issue **#104**（release 缺 Windows exe）、K-4 / K-4b / K-4c、K-31

---

## 0. 先统一两个口径（后文所有数字都按此读）

| 口径 | 含义 | 本文用法 |
| --- | --- | --- |
| **job-min（计算量）** | 各 job 墙钟之和，按并行度重复计费。决定 **CI credits/费用**。 | 用于"省多少计算量/费用" |
| **wall（流水线墙钟）** | 从第一条 job 开始到最后一条结束的实际时长。决定 **反馈速度**。 | 用于"快多少" |

**关键事实**：14 个 Windows 下游 job 是**并行**的，所以"每个 job 少 110 s"≠"流水线少 1540 s"。并行段的节省只对**关键路径上最长的那个 job**变现一次。本文对两者分别给出，混用即错。

基线（1243）：总 **405.6 job-min**，wall **77.3 min**；其中 `Attaching workspace` **194.6 job-min（48.0%）**，单 job **816.9–863.4 s（中位 829.9）**；每个下游 job 固定下载 **4 个 layer = 4,583 MiB（≈4.5 GiB）**，等效 **5.5 MiB/s**。
关键路径 = `build_windows` 49.87 min + 最长下游 `windows_matrix_switch_viewer` 26.28 min ≈ 76.2 min（与 wall 77.3 吻合）。

---

## W1 移除/收窄 `GEFS-0.1.0-win64.exe` 的 workspace 层

### 现状（证据）
| 项 | 值 | 证据 |
| --- | --- | --- |
| layer | `130.tar.gz` 635 MB（自报上传 606 MiB） | 1243 attach 日志 / build_windows #5973 persist 日志 |
| persist 耗时 | **126.02 s** | #5973 `Persisting to workspace` |
| 下游下载 | 14 个 job 各 606 MiB ≈ **110 s**（606÷5.5 MiB/s） | 同上；14 job 字节完全相同 |
| 消费者 | **无**。`publish_github_release` 只 `requires: build_linux, build_macos`；exe 另已 `store_artifacts` | `continue_config.yml` L2460 附近 + L489 |
| 缺陷 | release **不含 Windows exe** | issue **#104** |

### 收益（按口径分开）
| 口径 | 计算 | 结果 |
| --- | --- | --- |
| job-min（费用） | build_windows 126 s + 14 × 110 s = 1666 s | **≈ −27.8 job-min/pipeline（−6.8%）** |
| wall（反馈） | 只对关键路径最长下游 job 变现一次 ≈110 s，且 build_windows 内 126 s 也在关键路径 | **≈ −3.9 min**（126+110 s）**上限**；实际可能更小，因为 exe persist 与 build.zip persist 同属 build_windows 尾部步骤，需实测 |

> 上表 wall 是**上限估算**：build_windows 里 4 次 persist 顺序执行，去掉 126 s 等价于关键路径 −126 s；下游 −110 s。两者相加 236 s ≈ 3.9 min。**未实测**。

### 两种实现与取舍（与 #104 联动）
| 方案 | 做法 | 收益 | 与 #104 的关系 | 风险 |
| --- | --- | --- | --- | --- |
| **W1-a 直接删除该 persist** | 删 L487 的 `persist_to_workspace` 段 | 同上（−27.8 job-min / 上限 −3.9 min wall） | **不修 #104**；release 继续缺 exe；若将来再加 `requires: build_windows` 到 publish，此层又得加回来 | 低；但会与 #104 的修复方向冲突 |
| **W1-b tag-only 收窄** | 加 `when: << pipeline.git.tag >>` 条件（与 build-release.zip 的 scope 条件同型） | 验收流水线同上；tag 流水线不变 | **兼容 #104 修复**：将来 publish 依赖 build_windows 时，tag 流水线仍有 exe 层 | 低；需确认 tag 流水线的 attach 成本（**未测**） |
| **W1-c 保留但改传 artifact** | 删除 persist，release 侧从 CircleCI artifacts 取 | 同上 | 真正修 #104（需要新机制） | 中：ghr 需可访问 artifacts；需新 job/脚本 |

**推荐**：若 #104 的修复方向是"让 publish 依赖 build_windows"，则选 **W1-b**（两件事一次解决）；若 #104 决定改用 artifact 通道，则 **W1-a + W1-c** 组合。

### 失败模式与回滚
- 失败模式：tag 发布时若忘记保留条件 → release 构建拿不到 exe（当前本来就拿不到，属"不更坏"）；或未来 publish 加依赖后 tag 流水线缺层。
- 回滚：单段 YAML 删除/条件，`git revert` 即恢复；无数据迁移、无外部状态。

---

## W2 把 `build-release.zip` 从 workspace 改走 cache

### 现状（证据）
| 项 | 值 | 证据 |
| --- | --- | --- |
| layer | `142.tar.gz` 841 MB（自报 802 MiB） | 1243 attach / #5973 persist |
| persist 耗时 | **169.41 s**（条件 `scope == full`） | #5973；`continue_config.yml` L626–L665 |
| 消费者 | **仅** `windows_regression`（解包 L722） | `grep` 全配置唯一引用 |
| 其余 13 个 job | 各白下载 802 MiB ≈ **146 s** | 14 job 同比 |

### 收益
| 口径 | 计算 | 结果 |
| --- | --- | --- |
| job-min | 13 × 146 s ≈ 1898 s；build_windows 的 persist 若也省则再 −169 s | **≈ −31.6 job-min**（不含 build_windows 侧）；若同样改 cache 保存则 build_windows 侧仍有 cache save 成本（**未测**，可能接近） |
| wall | `windows_regression` 仍要取 802 MiB（从 cache 或拆分 job），**关键路径不变** | **≈ 0**（甚至因 cache 冷启动略差） |

**注意**：W2 是"费用优化"，不是"更快"。若目标是缩短 wall，W2 无贡献。

### 风险
1. **cache 配额**：每 master 提交会新增 ~800 MiB cache 条目；CircleCI 计划有 cache 总量上限（**本账号配额未查 → 未证**）。可用"按 revision 键 + 定期清理"缓解，但仍是长期增长点。
2. **键设计**：cache key 需含源码 SHA（否则取到陈旧 zip）；与现有 `windows-deps` 周级键策略不同，需明确定义失效规则。
3. **一致性**：workspace 与 cache 的原子性不同——cache 可能在 persist 之前命中旧键；需在 `windows_regression` 内校验 `build-release.zip` 的时间戳/哈希。
4. **tag 流水线**：若 tag 路径也需要，需保留原 workspace 分支或另键。

### 失败模式与回滚
- 失败模式：cache 未命中 → `windows_regression` 拿到旧 zip 或直接失败（Release 套件跑不起来，属**显性失败**，不会静默放行——因为解包后要跑测试）。
- 回滚：恢复原 `persist_to_workspace` 段；cache 条目可留待过期，不影响正确性。

---

## W3b 压缩档位 `-mx1` → `-mx5`

### 现状（证据）
- `build.zip`（layer `139.tar.gz`）**3.1 GiB**，源自 6.23 GiB Debug 整树（412 目录 / 3612 文件），`7z -tzip -mx1`，压缩比 1.93:1；`Archive` 步骤 **66.7 s**。
- 该层被 **14 个下游 job** 各下载一次。

### 收益
| 口径 | 计算 | 结果 |
| --- | --- | --- |
| 体积 | 3,174 → ≈2,700 MiB（**估算**，按 -mx5 典型 15% 改善） | −474 MiB |
| job-min | 14 × (474÷5.5 s) ≈ 1206 s | **≈ −20 job-min** |
| wall | 关键路径上一处变现 ≈86 s；但 `Archive` 步骤 CPU 时间增加（**未测**，可能 +60–130 s） | **≈ 0，可能净负** |
| build_windows 侧 | persist 上传 474 MiB 少 ≈86 s，但 zip CPU 增加 | 净变化 **未证** |

**结论**：W3b 的收益主要落在 job-min，wall 可能打平甚至变差；**必须实测** `-mx5` 的压缩耗时与产物体积后才可承诺。

### 风险
- CPU 时间占用 build_windows 关键路径（该 job 已 49.9 min，接近 60 min 上限，**加压缩时间有触顶风险**）。这是 W3b 最实质的风险。
- LZMA（`-m0=lzma2`）不推荐：按其压缩速度，3 GiB 级需要小时级，直接超时。

### 回滚
- 单参数改动，`git revert` 即恢复；产物是 zip，格式不变，下游解包逻辑无需改。

---

## 三项的横向对比

| | W1-b（推荐形态） | W2 | W3b |
| --- | --- | --- | --- |
| job-min 节省 | −27.8 | −31.6 | −20 |
| wall 节省 | 上限 −3.9 min | ≈0 | ≈0 / 可能负 |
| 实现复杂度 | 一行条件 | 中（键设计+校验） | 一行参数 |
| 主要风险 | 与 #104 方向耦合 | cache 配额/陈旧键 | build_windows 触顶 |
| 证据强度 | 强（字节+消费者均已证） | 强（消费者唯一）+ 配额未证 | 中（体积估算，CPU 未测） |
| 建议顺序 | 1（与 #104 一并裁） | 2（先查配额） | 3（先做单次实测） |

**合计（若三项全做）**：job-min ≈ **−79**（405.6 → ≈327，−19.5%）；wall 约 **−4 min**（上限，且 W3b 可能抵消）。即：**这批优化是"省钱"为主，"更快"为辅**。

---

## 未证项（不做承诺）

| # | 未证项 | 影响哪项 | 需要什么 |
| --- | --- | --- | --- |
| U1 | `Applying workspace layers` 760–800 s 的成因（已知不是网络、不是纯磁盘写） | 全部（决定 5.5 MiB/s 是否线性） | canary：只 persist `build.zip` 单变量复测 |
| U2 | CircleCI cache 配额与本账号现状 | W2 | 账号计划页/用量 API |
| U3 | Windows Debug 树内 PDB/obj 占比（W3a 备选方案的前提） | 备选 | 树内构成采样 |
| U4 | `-mx5` 实际压缩耗时与体积 | W3b | 分支实测 |
| U5 | tag 流水线的 attach 成本 | W1-b | tag 流水线日志 |
| U6 | "只拉 requires 链上游层"的官方口径（字节级反推已证） | W2/按需取层 | 官方文档确认 |

## 与 issue #104 的联动（必须先裁定方向）

- 现状：`publish_github_release` 只依赖 `build_linux`+`build_macos`，**Windows exe 永不进 release**；exe 同时有 `store_artifacts`，所以并未丢失，只是没进 release。
- 若 #104 采用"publish 增加 `requires: build_windows`" → **必须选 W1-b（tag-only）**，否则 tag 发布拿不到 exe。
- 若 #104 采用"从 artifacts 取 exe" → 可选 W1-a/W1-c，workspace 层可彻底删除。
- **顺序建议**：先裁 #104 方向，再定 W1 形态；W2/W3b 与 #104 无耦合，可独立评估。

## 边界

本文纯文档：未修改任何 CI 配置、未触发任何 pipeline、未创建 patch 分支。
