# CircleCI private orb 可行性研究（GEFS）

- 研究委托：司需（云轩，C mid 91f13ff9…，2026-12-10T11:57:37Z）
- 执行：GEFS 主开 小企鹅 / 会话 `01750738-ef00-4ab5-b9e6-d06b81442efb`（专项 worker 执行，主开复核）
- 复核方式：主开独立复算 pipeline 1243 的 job 耗时（`build_linux` 35.27 min、`build_windows` 49.87 min、`build_macos` 23.60 min），与本文一致；并纠正一处分母：本地主检出曾落后 `origin/master` 229 个提交，本文一律以 `origin/master`（`0197933a`）为基线。
- 硬约束遵守：**未修改任何生产 CI 配置**（`master` 与 `continue_config.yml` 未动）、未创建/发布任何 orb、未打印任何 token、未新增 CI 消耗。

## 样本与可核验数据

| 样本 | pipeline | revision | 结果 | 数据文件 |
| --- | --- | --- | --- | --- |
| 主样本 | [1243](https://app.circleci.com/pipelines/gh/netwarm007/GameEngineFromScratch/1243) | `ffa66cbe`（PR #102 合并） | 17/17 success | [circleci-baseline-jobs.md](circleci-baseline-jobs.md) / [circleci-baseline-steps.md](circleci-baseline-steps.md) |
| 第二样本 | [1239](https://app.circleci.com/pipelines/gh/netwarm007/GameEngineFromScratch/1239) | `44e2c001`（PR #100 合并） | 17/17 success | 同上 CSV 内 `pipeline=1239` 行 |
| 交叉样本 | 1221 | `9434208b`（2026-11-26） | 17/17 success | 本文 §2.4 引用 |

数据文件为 Markdown 内嵌 CSV（保持可直接复制/解析）；字段：`total_min`（job 墙钟）、`install_steps_s`（所有 `Install*` 步骤合计）、`attach_workspace_s`、`persist_workspace_s`。CSV 由 CircleCI REST API 直接生成（v2 `/workflow/{id}/job` + v1.1 legacy `steps[].actions[].run_time_millis`），可复现。

## 关于"工具链缓存 POC"的口径声明

**C（工具链缓存）尚未做任何 POC**。本文对它的所有收益数字（含 §4、§6 的 wall −2~3 min）**均为估算**，唯一实测的是它要替代的成本上限：`Install*` 合计 27.34 job-min = **6.74%**（1243），27.6 job-min = **6.51%**（1239）。在该 POC 跑出 restore/save 实测前，不得作为"已获收益"引用。
## 1. 结论先行

1. **private orb 不是加速手段，只是配置打包手段。** orb = jobs/commands/executors 的配置包（官方定义），**不携带任何磁盘状态**：不能预装工具链、不能代替镜像层、不能代替 cache/workspace。因此对本项目**编译/测试耗时收益为 0（已证：机制层面）**。
2. **本项目再做 private orb 的边际收益接近零（已证）**：`.circleci/continue_config.yml` 已经用 `commands:` 复用（`windows_test_setup` / `windows_matrix_env` / `windows_matrix_deploy` / `cache_period_*` / `build_windows_dependency`，204 行），且已用 setup workflow + continuation 拆分配置。orb 相对 `commands:` 的额外能力只有「跨仓库共享 + SemVer 不可变版本」。
3. **依赖库预固化早已在做（已证）**：Windows 依赖用周级缓存 + `windows-deps-cache/complete.txt` 判定，实测命中后每个依赖 build 步骤仅 3.8–4.3 s；Linux/macOS 亦有 cache。**剩下的安装成本只有"工具"（cmake/ninja/flex/bison/choco/sccache），不是"依赖库"。**
4. **可量化的安装成本天花板（实测）**：pipeline 1243 共 405.6 job-min，其中所有 `Install*` 步骤合计 **27.3 job-min = 6.74%**（1239 为 6.51%）。也就是说，即使把工具安装降到 0，也只省 6.7% 的 CI 计算量。
5. **真正的成本大头不是安装，是 workspace 搬运（实测）**：pipeline 1243 中 `Attaching workspace` 合计 **194.6 job-min = 48.0%**（1239：46.6%），`build_windows` 内 `Persisting to workspace` 合计 958 s。**这一项 orb / 预构建镜像 / 依赖缓存三者都治不了。**
6. **预构建镜像（方案 B）在本项目当前配置下不可行（已证）**：17 个 active job 的 executor **全部**是 CircleCI 托管镜像——15× Windows（`win/server-2022`，即 `build_windows` + 14 个下游 job）、1× `machine: ubuntu-2404:2026.10.1`、1× macOS `m4pro.medium`；Windows 侧 CircleCI **不提供自带镜像**；唯一可换镜像的是已禁用的 `build_android` 和 `publish_github_release`。
7. **权限层面 private orb 可行但需要一次不可逆决策（已证）**：个人账号（personal organization）**可以**认领一个 orb namespace；`netwarm007` 当前**尚未**认领（CLI 实测）。认领需 org owner + `--org-id`，且每 org **只有一个且不可改**的 namespace。
8. **跟踪项复核结论：无 orb 跟踪项（已证）**。`origin/master` 的 `docs/`（仅 `architecture/`、`engineering-lessons.md`、`geometry-edge-cases.md`、`verification/`）与 kit 侧 `docs/board-gefs.md`、`board-kit.md`、`requirements-gefs.md`、`upstream-tracker.md` 全文 grep `\borb\b` 均 0 命中；但**已有相邻项**覆盖同一耗时面：`K-4` / `K-4b` / `K-4c`（CI 打包耗时与矩阵单槽 26 min 线，K-4b 已记录「workspace attach 781–942 s + submodule init 315–425 s 固定开销」——与本次实测一致）。
9. **推荐一句话**：**不做 private orb**；把「减少重复配置」需求保留在现有 `commands:`/inline orb；把预算投到 **方案 C（工具链缓存，实测天花板 6.7%）** 与一个**独立的 workspace 搬运专项（实测 48.0%）**。
10. 附带发现（值得立项）：`circleci` CLI 已提示 "CircleCI Functions can replace orbs"，当前 23 个官方 function 中**没有** C++/apt/choco 通用项（已实测列表）。

---

## 2. 基线实测

### 2.1 采集方法（可复现）

| 数据 | 端点 / 字段 | 备注 |
| --- | --- | --- |
| pipeline 列表 | `GET /api/v2/project/gh/netwarm007/GameEngineFromScratch/pipeline?branch=master` | 取 `number`/`id`/`vcs.revision` |
| workflow | `GET /api/v2/pipeline/{id}/workflow` | 取 `build-and-test` workflow id |
| job 总耗时 | `GET /api/v2/workflow/{wf}/job` → `started_at`/`stopped_at` 相减 | v2 无 `duration` 字段（已知） |
| **步骤级耗时** | `GET /api/v1.1/project/github/netwarm007/GameEngineFromScratch/{build_num}` → `steps[].actions[].run_time_millis` | v1.1 legacy **可用**，是本次步骤级数据的唯一来源 |
| `insights/workflow/{id}/jobs` | 返回 `items: []`（空） | **该端点对本项目不可用**，未采用 |

样本：master `1243`（revision `ffa66cbe`，2026-12-09）、`1239`（`44e2c001`，2026-12-09）、`1221`（`9434208b`，2026-11-26 交叉验证）。

### 2.2 pipeline 1243（17/17 绿）逐 job 实测

总 job 时长 **24333 s = 405.6 job-min**；wall clock **77.3 min**（22:59:13Z → 00:16:30Z）。

| job | build# | 总耗时 | `Install*` 步骤实测 | 占本 job | `Attaching workspace` |
| --- | --- | ---: | ---: | ---: | ---: |
| build_windows | 5973 | 49.87 min (2992 s) | 133.1 s（`Install CMake, Ninja, Flex and Bison`） | 4.45% | — |
| build_linux | 5972 | 35.27 min (2116 s) | 78.2 s（`Install Dependencies`） | 3.70% | — |
| windows_matrix_switch_viewer | 5981 | 26.28 min (1577 s) | 122.1 s（CMake+Ninja 67 s / matrix tooling 55 s） | 7.74% | 841.6 s |
| windows_regression | 5984 | 24.98 min (1499 s) | 67.4 s | 4.50% | 853.3 s |
| build_macos | 5988 | 23.60 min (1416 s) | 13.9 s（Homebrew） | 0.98% | — |
| windows_matrix_switch_billiard-opengl-vulkan | 5978 | 21.90 min (1314 s) | 106.0 s | 8.07% | 844.8 s |
| windows_matrix_reconstruct_viewer | 5986 | 21.43 min (1286 s) | 106.3 s | 8.27% | 852.5 s |
| windows_matrix_switch_billiard-d3d12-vulkan | 5982 | 20.89 min (1253 s) | 109.2 s | 8.72% | 825.2 s |
| windows_matrix_startup | 5983 | 20.83 min (1250 s) | 105.2 s | 8.42% | 836.0 s |
| windows_unit_debug | 5980 | 20.58 min (1235 s) | 67.3 s | 5.45% | 863.4 s |
| windows_matrix_reconstruct_billiard-d3d12 | 5979 | 20.48 min (1229 s) | 115.1 s | 9.37% | 831.4 s |
| windows_matrix_reconstruct_billiard-opengl | 5987 | 20.37 min (1222 s) | 105.5 s | 8.63% | 819.1 s |
| windows_matrix_physics-opengl | 5976 | 20.24 min (1214 s) | 103.8 s | 8.55% | 828.4 s |
| windows_matrix_reconstruct_billiard-vulkan | 5974 | 20.21 min (1212 s) | 100.8 s | 8.32% | 817.3 s |
| windows_matrix_physics-vulkan | 5975 | 20.03 min (1202 s) | 105.1 s | 8.74% | 824.0 s |
| windows_matrix_switch_billiard-d3d12-opengl | 5977 | 19.32 min (1159 s) | 99.4 s | 8.58% | 816.9 s |
| windows_matrix_physics-d3d12 | 5985 | 19.27 min (1156 s) | 102.2 s | 8.84% | 823.0 s |
| **合计** | | **405.6 job-min** | **1640.6 s = 27.34 job-min（6.74%）** | | **11677 s = 194.6 job-min（48.0%）** |

分组小结（实测）：Windows 侧工具安装 1548.5 s = **25.8 job-min（6.36%）**；Linux 78.2 s（0.32%）；macOS 13.9 s（0.06%）。

### 2.3 pipeline 1239（17/17 绿）—— 第二样本

总 **423.8 job-min**，wall 85.5 min；`Install*` 合计 **1656 s = 27.6 job-min（6.51%）**；`Attaching workspace` 合计 **11857 s = 197.6 job-min（46.6%）**。

单点对照：`build_windows` #5916 = 57.44 min / install 136.7 s（3.97%）；`build_linux` #5930 = 37.15 min / install 88.3 s（3.96%）；`build_macos` #5927 = 23.81 min / install 11.3 s（0.79%）；`windows_matrix_switch_billiard-d3d12-opengl` #5922 = 20.44 min / install 68.0+38.9 s / attach **833.2 s（67.9%）**。

### 2.4 三个样本的一致性（跨 2 周）

| 指标 | 1221（11-26） | 1239（12-09） | 1243（12-09） |
| --- | ---: | ---: | ---: |
| `build_windows` 工具安装 | 140.9 s | 136.7 s | 133.1 s |
| 矩阵 job `Install CMake and Ninja` | 70.1 s | 68.0 s | 63–69 s |
| 矩阵 job `Install matrix tooling` | 39.8 s | 38.9 s | 36–55 s |
| 矩阵 job `Attaching workspace` | 830.0 s | 833.2 s | 816.9–863.4 s |
| `build_windows` `Persisting to workspace` ×3 | 125.9 / 664.0 / 168.4 s | 126.3 / 664.4 / 167.4 s | 126.0 / 664.8 / 169.4 s |

→ **安装与 workspace 开销高度稳定可复现**，不是噪声；两个数量级的差值（~100 s vs ~830 s）稳定成立。

### 2.5 单 job 内部结构（实测，用于判断优化面）

`build_linux` #5972（2116 s）主要步骤：`Coverage (llvm-cov)` 368.2 s、`Cross-backend switch matrix` 395.5 s、`Package` 193.2 s、`Build Engine (Release)` 191.6 s、`Build Dependencies` 106.7 s、`Test` 102.8 s、`Build Engine` 96.8 s、`Persisting to workspace` 96.8 s、`Install Dependencies` 78.2 s、`Restoring cache` 13.5+1.6 s。

`build_windows` #5973（2992 s）主要步骤：`Package` 931.0 s、`Persisting to workspace` 126.0+664.8+169.4 = **958.2 s**、`Build Engine` 298.8 s、`Build Engine (Release)` 187.0 s、`Install CMake, Ninja, Flex and Bison` 133.1 s、`Cook Asset` 121.8 s、`init submodules` 38.3 s、`Restoring cache` 27.8 s。

---

## 3. orb 的能力边界与权限（文档 + 实测）

### 3.1 orb 是什么 / 不是什么（已证，官方文档）

> "CircleCI orbs are **shareable packages of configuration elements**, including: Jobs, Commands, Executors."
> — <https://circleci.com/docs/orbs/use/orb-concepts/>（last_updated 2026-11-13）

| 能力 | orb 能否 | 依据 |
| --- | --- | --- |
| 复用 job/command/executor 定义、参数化 | ✅ | 上引 |
| 预装/固化工具链或依赖库到磁盘 | ❌（机制层不可能） | orb 只由 jobs/commands/executors 三种配置元素构成；无磁盘、无镜像层、无 artifact 语义 |
| 代替 docker 镜像层缓存 | ❌ | 同上；镜像由 executor 决定 |
| 代替 CircleCI cache（`restore_cache`/`save_cache`） | ❌（可**包装调用**，但不提供存储） | 同上 |
| 代替 workspace（`persist_to_workspace`/`attach_workspace`） | ❌ | 同上 |
| 缩小主 config 文件体积、跨仓库共享、SemVer 锁版本 | ✅ | 上引 + 三种 orb 类型对比表 |

**三种 orb 类型对比（官方表，要点）**：Registry orb = SemVer + 不可变 + namespace 权限控制；URL orb = 手动版本（git/tag/commit）+ **可变** + org allow-list；Inline orb = config 内定义、无版本、可变。
→ 对「本仓库内部复用」，**inline orb 与现有 `commands:` 等价**；URL/inline 都不提供不可变性。只有 registry orb 提供不可变版本，而不可变性对**加速**毫无帮助。

### 3.2 namespace / 组织 / 个人账号（已证）

- "**Every organization registered on CircleCI is able to claim one unique Namespace. This includes your personal organization** and any organization you are a member of." — <https://circleci.com/docs/orbs/author/create-test-and-publish-a-registry-orb/>（2026-10-23）
- "Each user or organization can claim **one** unique and **immutable** namespace." 需 org **owner**；改 namespace 需联系 support。— <https://circleci.com/docs/orbs/use/orb-concepts/>
- 命令：`circleci namespace create <name> --org-id <your-organization-id>`（org id 在 web app Org 页，或 API `GET /api/v2/me/collaborations`）。
- **本账号实测**：`GET /api/v2/me` → `login=netwarm007`，`id=2409a70d-8a14-4d82-851e-6ad2eba09a64`；`GET /api/v2/me/collaborations` 中个人 org = `gh/netwarm007`，`org id = 7a136cb0-281c-4f46-89e3-71a9d75486a6`。
- **本账号实测**：`circleci namespace get netwarm007` → `error: No namespace named "netwarm007" exists.`；`circleci orb list netwarm007` → 同错。→ **尚未认领 namespace，private orb 需先认领（一次、不可逆命名）。**
  - 说明：`GET /api/v2/orb/namespaces?org-id=...` 对个人 org / EpicGames / NVIDIAGameWorks **均返回 404**，该端点形态不可用于判断，改用 CLI 判定（已证）。

### 3.3 版本语义与发布权限（已证）

| 规则 | 内容 | 出处 |
| --- | --- | --- |
| 生产版本不可变 | "each published version is **immutable**"；orb 一旦创建**不可删除** | create-test-and-publish 文档 |
| 发布权限 | "Can only be published by an **owner of the namespace organization**" | orb-concepts |
| 版本语义 | SemVer（Major.Minor.Patch）；可锁 `1.2.3`/`1.2`/`1`/`volatile`（官方"Not Recommended"） | orb-concepts |
| dev 版本 | 可变、可覆盖、**90 天自动过期**；**必须先有初始生产版本**才可发 dev | orb-concepts |
| public/private | `orb init --private`；**初始化后不可 public↔private 互转**；private orb 不上 Registry，URL 对 org 已认证用户可访问 | create-test-and-publish / orb-intro |
| 计划门槛 | private orb "available to all customers, including those on our Free plan"（2022 公告） | <https://circleci.com/blog/building-private-orbs/>（**第三方时间较早，本账号未实发验证 → 未证**） |

### 3.4 失败模式（实测，重要风险）

用真实生产配置做只读试验：把 `netwarm007/gefs@1.0.0` 加入 `orbs:` 后 `circleci config validate`：

```
• Cannot find netwarm007/gefs@1.0.0 in the orb registry. Check that the namespace, orb name and version are correct.
error: Config file "/tmp/continue_probe.yml" contains compilation errors.
```

→ **orb 版本是硬依赖：版本号打错、orb 未发布、namespace/org 变更，都会让整份 config（三平台全部）编译失败**。这是引入 private orb 后新增的单点故障面，而现有 `commands:` 完全没有这个风险。

---

## 4. 方案对照（A/B/C/D）

数字口径：均以 pipeline 1243（405.6 job-min / 77.3 min wall）为基准；标「实测」的来自 §2，标「估算」的是推算。

| | A. 自建 private orb | B. 预构建 docker 镜像 | C. 依赖/工具链缓存强化 | D. 自托管 runner |
| --- | --- | --- | --- | --- |
| **能省什么（实测/估算）** | 运行时 **省 0（已证）**；仅省配置行数：可外移 204 行 `commands:` | Linux `Install Dependencies` 78.2 s（**0.32%**）；**估算 0** 的 wall 收益（build_linux 不在关键路径上，23:34 就结束） | Windows 侧工具安装 25.8 job-min（**6.36% 实测**）；估算 wall −2~3 min（安装步骤在关键路径起始段） | 上限 = 安装 27.3 job-min + 持久盘可让 submodule/依赖不再重下；**未证**（需自建机） |
| **不能省什么** | 安装、依赖、workspace、编译全部不变 | 15 个 Windows job（build_windows + 14 下游）的 choco 安装（**CircleCI 托管 Windows 镜像不支持自带镜像，已证**） | 编译/测试/打包本体；workspace 搬运 194.6 job-min（48.0%） | 自托管机的运维与排队风险；Windows 支持年限（**未证**） |
| **前置条件** | namespace 认领（不可逆）+ org owner token 存 context + orb 仓库 + 发布流水线 | 可换镜像的 executor：Windows ❌；machine ❌；macOS ❌；**仅 docker executor**（本项目只有已禁用的 android 与 publish_release 用它） | 无（托管镜像上即可做） | 自建 Windows/Linux 机 + machine runner 3 + resource_class 登记；Windows/ARM 支持官方博客写"through end of year"（**未证**） |
| **风险** | config 变成外部依赖（已实测硬失败）；发布流水线新增故障面；private↔public 不可逆；语义收益被 `commands:` 覆盖 | 把 `build_linux` 改写成 docker executor 会动 Mesa/llvmpipe+Xvfb+打包链路，高风险 | 缓存 key 设计错误会拿到脏工具链（需版本化 key + 校验 `cmake --version`） | 运维成本、供给不稳定、Windows 支持窗口不明 |
| **判定** | **不做** | **不可行**（当前 executor 全托管） | **唯一值得做的加速项** | 需用户基础设施决策，本期不做 |

### 4.1 为什么 A 的收益是 0（机制层面，已证）

- 本项目重复配置**已经复用**：`windows_test_setup`（install CMake/Ninja + choco 引导）被 8 个 Windows job 调用；`windows_matrix_env`/`windows_matrix_deploy`（Mesa 部署）被 6 个矩阵 job 调用；`cache_period_*`、`build_windows_dependency` 同为 `commands:`。
- orb 在这里等于"把这 204 行搬到仓库外 + 加版本号"，**执行的 shell 命令完全相同**，CPU 时间不变。
- 本项目也已经做过 config 拆分（`config.yml` 67 行 setup workflow → `continue_config.yml` 2468 行），"主文件太大"的诉求部分已被 continuation 消化。

### 4.2 为什么"依赖库预固化 vs 每次安装"的答案已经偏转（实测）

- 依赖库**已是固化路径**：Windows 依赖走 `Prepare Windows dependency cache key` → `Restoring cache`(1.4 s) → `Restore Windows dependency files`(4.7 s)，命中后 `Build crossguid/OpenGEX/zlib/Bullet/glslang/SPIRV-Cross/ISPC/OpenAL` 各 **3.8–4.3 s**（"Using cached" 快路径），不是重编译。
- 残余成本是**工具**：choco 引导 + `cmake.portable` 升级 + `ninja` + `winflexbison3`（build_windows 133 s）；矩阵 job 的 `Install CMake and Ninja` 63–70 s、`Install matrix tooling` 36–55 s；Linux 是 `apt-get install` 78–88 s。
- 结论：**"预固化依赖"这块已经没有多少油水；剩下的是"预固化工具"，而工具固化恰好是 orb 做不到、镜像做不到（托管镜像），只能靠 cache 或自托管盘。**

---

## 5. POC 与验证结果（全部只读 / 本地，未产生任何账号或仓库副作用）

| # | 动作 | 命令 | 结果 | 结论 |
| --- | --- | --- | --- | --- |
| P1 | 本地打包最小 orb | `circleci orb pack src/` | ✅ 成功，输出含 `commands/executors/jobs` 三段 | orb **编写+打包不需要任何权限**（离线可做） |
| P2 | 服务端校验 orb | `circleci orb validate packed.yml` | ✅ `✓ Orb is valid.` | 现有 token 足以校验；**machine executor 可放进 orb**（本 POC 的 default executor 就是 `machine: ubuntu-2404:2026.10.1`） |
| P3 | 查个人命名空间 | `circleci namespace get netwarm007` | ❌ `No namespace named "netwarm007" exists.` | **未认领**；publish 前必须先 `namespace create`（不可逆命名，需用户决定） |
| P4 | 查命名空间下 orb | `circleci orb list netwarm007` | ❌ 同上 | 无历史 orb |
| P5 | 生产 config 基线校验 | `circleci config validate -c continue_config.yml`（origin/master 副本） | ✅ `Config file ... is valid.` | 现有配置合法（对照基线） |
| P6 | 未发布 orb 的引用 | 在上述副本 `orbs:` 加 `gefs: netwarm007/gefs@1.0.0` | ❌ compilation errors（原文见 §3.4） | **依赖风险实测成立**：orb 未发布/版本错 → 全平台 config 编译失败 |
| P7 | 生态替代品盘点 | `circleci function list` | 23 个官方 function（setup-go/java/node/rust/…），**无 C++/apt/choco 通用项** | Functions 是新方向，但**当前没有对口件**，不能替代本项目工具安装 |
| P8 | insights 端点可用性 | `GET /api/v2/insights/workflow/{id}/jobs` | `items: []` | 该端点对本项目不可用，已改用 v1.1（已证） |

**故意未执行（需要授权，且会改账号状态）**：

- `circleci namespace create netwarm007 --org-id 7a136cb0-...`：namespace 每 org 仅 1 个且**不可改**，命名是用户决策。
- `circleci orb publish ...` / 首次生产版本发布：会写入 Orbit Registry 归属与 context（org owner token），属账号级副作用。
- 用 orb 跑一条真实 pipeline：会新增 CI 消耗且需改分支 config。

→ 三项均可在用户明确授权后 30 分钟内完成；**P1/P2/P5/P6 已足够证伪"orb 能加速"这一核心命题**，故不再推进发布。

---

## 6. 风险与推荐

### 风险（若强行引入 private orb）

| 风险 | 严重度 | 证据 |
| --- | --- | --- |
| config 编译依赖外部版本（单点故障扩大到全平台） | 高 | P6 实测 |
| namespace 认领不可逆（每 org 唯一、改名需 support） | 中 | 官方文档 + P3 |
| 发布链路需 org owner token（context 泄露面 + 新增流水线） | 中 | 官方文档"only owner can publish" |
| public↔private 初始化后不可切换、orb 不可删除 | 中 | 官方文档 |
| 收益无法回收（运行时 0 收益） | — | 机制层面 + §2 实测 |

### 推荐（按优先级）

1. **不做 private orb（A）**，也不做预构建镜像（B，受限于托管 executor）。理由见 §3.1、§4.2。
2. **保留/强化现有 `commands:` 复用**；若确需跨仓库共享，用 **URL orb（可变、无 namespace、无发布链路）** 或 **inline orb**，避免 §3.4 的单点故障。
3. **做方案 C（工具链缓存）**，实测天花板 6.7% CI 计算量 / 估算 2~3 min wall：
   - Windows：缓存 choco 安装产物（`C:\ProgramData\chocolatey\bin` 下的 cmake/ninja/winflexbison）到 CircleCI cache，周级 key + 命中后校验 `cmake --version >= 4.0`、`ninja --version`；未命中再走现有 choco 路径。
   - Linux：`apt-get` 的 78–88 s 可用 `apt` 缓存目录（`/var/cache/apt/archives` + dpkg 列表）或干脆接受（占比 0.32%）。
   - 关键约束：必须保留"校验失败即回退安装"的兜底，否则会引入脏工具链风险。
4. **单独立项：workspace 搬运专项**（实测 194.6 job-min = **48.0%**，其中 `build_windows` 内部 `Persisting to workspace` 958 s，最大单步 664 s）。这是唯一量级足够大的优化面，且与 `K-4b` 记录（attach 781–942 s + submodule init 315–425 s）互相印证。候选方向（**均未证**，需单独 POC）：拆分 workspace 内容（当前 3 次 persist：126 s / 664 s / 169 s）、Debug/Release 归档改用 cache 或分 job 重建、减小归档体积（tar 级别/压缩级别）、把 `Attach` 换成从 cache 恢复。
5. **D 自托管 runner 暂缓**：它是唯一能同时消掉"安装 + 持久盘"的手段，但要用户的基础设施与运维承诺；Windows 支持年限官方博客称"through end of year"（未证），不宜作为门禁平台。

---

## 7. 未证项与下一步

| # | 未证项 | 需要什么才能证 |
| --- | --- | --- |
| U1 | 工具链缓存的实际 restore 耗时与正确性（本报告按 10 s 估算） | 一条分支 POC：`save_cache` choco 目录 + 下次 job `restore_cache` 计时 |
| U2 | private orb 在本账号（Free 计划 / personal org）可发布 | 授权后 `namespace create` + `orb publish` 最小 orb |
| U3 | circleci credits 折算金额（本报告只用 job-min，未折算费用） | 计划单价 / 用量报表（`/insights` 或账单），避免编造 |
| U4 | 1243 的 `Attaching workspace` 194.6 job-min 对应的实际归档体积 | `persist_to_workspace` 的 tar 字节数（需在 job 日志/脚本里加一行 `du`/`ls`） |
| U5 | 自托管 runner 的 Windows 可用期限与我在本项目的可行性 | 官方支持政策 + 自建机 POC |
| U6 | CircleCI Functions 是否会出 C++/apt/choco 通用件 | 关注 `circleci function list` 演进；当前无对口件（P7 已证） |
| U7 | 变更为私有 orb 后的编译期缓存行为（orb 引入是否影响 config 编译耗时） | **无证据表明有影响**，但未测 |

**下一步（建议主开决策）**：
1. 决策：是否允许我开一条分支 POC 做 **C（工具链缓存）**——只改 `continue_config.yml` 的 `windows_test_setup`，不动 master，不改门禁；预计可测出 U1 并验证 6.36% 的实际回收率。
2. 决策：是否另立 **workspace 搬运专项** 跟踪项（建议挂 `R-3` 下，与 K-4/K-4c 同族），先取 U4 的归档体积数据。
3. orb 方向：建议**关闭**（结论见 §1.1/§1.2），无需跟踪项；若将来出现第二个仓库需要共享同一套 CMake/Windows 引导配置，再考虑 **URL orb**（避开 namespace 与发布链路）。

---

## 附：本次复核的跟踪项结论（供主开直接引用）

- `origin/master` 的 `docs/` 仅有 `architecture/`、`engineering-lessons.md`、`geometry-edge-cases.md`、`verification/`；`git grep -niE "\borb\b" origin/master -- "*.md"` → **0 命中**。
- kit 侧 `/root/kit-司需/docs/{board-gefs,board-kit,requirements-gefs,upstream-tracker}.md` 全文 grep `\borb\b` → **0 命中**。
- 相邻已有项：`K-4`（CI packaging-time redesign，done）、`K-4b`（三次观察，记录 attach 781–942 s / submodule init 315–425 s）、`K-4c`（cached source cache，K-4b 的 K-4c 回收）。→ **无 orb 条目，但"CI 耗时/workspace"面已有 owner 与租约历史，新事项应挂该族而非另起。**
- 另注：本地 `/root/netwarm007/GameEngineFromScratch` 主检出**落后 origin/master 229 个提交**（本地 `f12c877d`，远端 `0197933a`），本地 `docs/board-*.md` 与 `verify_vulkan_shader_abi` job 在**真实 master 上已不存在**；本报告一律以 `origin/master` 为基线（`config.yml` 67 行 setup + `continue_config.yml` 2468 行）。

## 附：machine executor 自定义镜像（补充核实，2026-12-10）

司需要求核实"machine 自定义镜像是否因托管 executor 限制而不支持"。结论：**不支持，且是 CircleCI 的设计限制，不是本账号配置问题**。

- 官方文档执行器对比表（`circleci-docs`，`jekyll/_cci2/executor-types.md`）：

  | Executor | docker | machine |
  | --- | --- | --- |
  | **Custom images** | **Yes** | **No** |
  | Build Docker images | Yes | Yes |
  | Full control over build environment | No | Yes |

  源：<https://github.com/circleci/circleci-docs/blob/6d519b914c87f8b87aa0248b92d4da1448f8ee55/jekyll/_cci2/executor-types.md>
- 社区问答同样确认 machine executor 不能指定自定义镜像（只能选 CircleCI 提供的 image）：
  <https://circleci.staged-by-discourse.com/t/possible-to-run-machine-executor-on-custom-images/25773>
- 本项目实际 executor 分布（1243，17 个 job）：15× Windows（`win/server-2022`，经 `circleci/windows@4.1.1` orb）、1× `machine: ubuntu-2404:2026.10.1`（`build_linux`）、1× macOS（`m4pro.medium`）。
  → 三者**都不是 docker executor**，因此"预构建镜像"在本项目当前配置下**不可行**；能换镜像的只有已禁用的 `build_android` 与 `publish_github_release`（docker executor）。
- 若要使用自定义镜像，唯一路径是把 job 改成 docker executor（`build_linux` 需重建 Mesa/llvmpipe/Xvfb/打包链路）或自托管 runner——两者都超出"不改生产配置"的研究范围。

