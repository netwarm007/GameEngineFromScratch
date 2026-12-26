# K-47 p01 概念方向与 S1 试点验证记录（草稿）

- 分支：`agents/k47-ai-character-s1`（基线 master@20fb24d5，方案 PR#135 已合入）
- 状态：S1 段完成；**`k47:concept-approve` 人审已放行（圈定 A，见 §4bis）**，现执行 S2
  （A 定稿→原画集/风格卡→建模实作线）。
- 日期：2026-12-26（核验日期见各节）。执行机：窗机（小窗，AMD 核显 3GB，无 CUDA；见 §6 环境注记）。

## 1. NPR shader 立项（S1 范围③，纯代码）

新增单源 `Asset/Shaders/HLSL/npr.vert.hlsl` / `npr.frag.hlsl`（入口
`npr_vert_main` / `npr_frag_main`），输出结构 `npr_vert_output` 入
`Asset/Shaders/HLSL/vsoutput.h.hlsl`（复用已证明的
`SV_Position/NORMAL0/NORMAL1/POSITION1/POSITION2/TEXCOORD0` 语义块，不含
`MATRIX0`，方案 §3.2 条 2）。单点登记
`cmake/VulkanShaders.cmake` 的 `MYGE_SHARED_SHADER_SOURCES`；
`Test/RHI/Vulkan/ShaderAbi.cmake` 增配 `npr.vert|npr.frag` 阶段接口配对校验。

本地编译证据（2026-12-26，窗机）：

| 路径 | 命令要点 | 结果 |
| --- | --- | --- |
| HLSL → SPIR-V（Vulkan 目标） | glslang `-V --target-env vulkan1.1` + 全套 MYGE 宏/binding 位移 | 两阶段 OK；spirv-val(vulkan1.1) OK |
| HLSL → SPIR-V（GL 路径） | glslang `-V --uniform-base 1` → SPIRV-Cross `--version 420` | GLSL 420 生成 OK（vert 3483B / frag 7291B） |
| HLSL → D3D | dxc `-T vs_6_1/-ps_6_1 -Fo *.cso` | cso OK（8264B / 7888B） |
| SPIR-V → MSL（Metal 干跑） | SPIRV-Cross `--msl --msl-version 020101 --msl-decoration-binding --flip-vert-y` | 发射 OK；Y-flip 行存在；无矩阵插值（§7.4 条 3 的降级前提由 MATRIX0 移除满足） |
| 描述符反射 | spirv-cross `--reflect`（spirv-opt 活跃化后） | npr.vert: b10/b11；npr.frag: b10/b12 + diffuseMap=32 + samp0=64；与 ShaderAbi 期望一致 |

修正记录：DXC 拒绝 `float3(1.0f)` 单量构造（“too few elements”），已改为三量构造；
其余一次通过。三平台 CircleCI 对 revision 的最终判定见本记录 §5。

`Framework/` 零改动：“NPR” pipeline state 名注册与 `NPRConstants(b14)` 属 S6
（`k47:implementation-approval` 之后），本段刻意不做。

## 2. Blender 网格/骨架/蒙皮开工准备（S1 范围②）

工具链证明（方案 §5 S1 锚点，throwaway 目标）：Blender 4.5.10 LTS
（`D:\BlenderStudio\tools\blender-4.5.10-windows-x64\`）以
`--background --python` 无头执行“立方体 + Hips/Spine 双骨骼 + 自动权重 + glTF
GLB 导出”，产物 `smoke.glb`（2916 B，会话工作区外临时目录，不入库）实测：

- `magic=glTF`，1 mesh / 4 nodes / 1 skin；
- 属性集 = `POSITION, NORMAL, TEXCOORD_0, JOINTS_0, WEIGHTS_0`（§1.6 必需六项中除 TANGENT 外齐备，TANGENT 由导出器在有切线流网格上补充，留 S3 实测）；
- skin joints = `Hips,Spine`（VRM 风格命名），`inverseBindMatrices` 存在。

结论：零现金的 Blender 无头建模→GLB→结构校验链路在窗机可用。S3 开工时补
`Asset/Characters/_template/humanoid-rig.blend` 与 ≤4 influences / Σw=1
校验（`SceneSkinning.cpp` 的 1e-4 容差口径）。

## 3. 概念图生成与 3 选 1 人审 gate（S1 范围①）

生图通道：百炼标准 PAYG API（`.env` 的 `DASHSCOPE_PAYG_API_KEY`，键值未入库），
模型 `wan2.2-t2i-flash`，`size=1024*1024`，n=1，`prompt_extend=false`；
每条任务记录 `task_id`/`request_id` 于
`out/char/p01/concept-candidates/p01-concept-<X>-record.json`。
免费额度余量：百炼无公开额度查询 API，采用先 1 张 throwaway 调用探路
（S1 锚点要求，通道同上）后 3 张正式生成的方式确认额度可用；未出现
额度类错误。体验入口（网页版/体验中心）全程未用——条款依据见 §4.2。

候选（均 1024×1024 PNG，窗机 `D:\GameEngineFromScratch.worktrees\k47-ai-character\out\char\p01\concept-candidates\`）：

| 方向 | 文件 | SHA-256 | 一句话 |
| --- | --- | --- | --- |
| A | `p01-concept-A.png` | `2c5b1cc9de67b610fb7f9a8b3c0e4333c51c4638cb626a7a2f436f7b6eea4b52` | 银白短发 + 藏青学院金饰边（冷对比） |
| B | `p01-concept-B.png` | `678ec0e2ef6ecd85adcd975f7961146834585854ebcce058238bd3f62e0fa102` | 栗棕麻花辫 + 米棕针织暖调 |
| C | `p01-concept-C.png` | `f8fbfb5c40d3597b69dca61b75e708265d29587856cf847fcc530777b0a2cf8c` | 黑发红挑染 + 中式改良（机能点缀） |

视觉自查（qianwen-vision，Token Plan 键，`qwen4-max`，多图对比模式，全文存
`out/char/p01/concept-candidates/vision-triage.json`）：A/C 结构干净、色块分层
利 NPR 三阶色带；B 手部交叠遮挡、麻花辫+针织细节对无头建模与色带分层成本偏高。
AI 排序建议 **A > C > B**。

**⛔ 闸口停点**：按方案 §2 闸口 1 与派工硬约束，3 选 1 属人工裁决，本段到此为止。
执行侧推荐 **A**（理由：NPR 三阶色带适配最好——深色外套/浅色内搭/金饰边天然形成
shadow/base/highlight 分层；短发+规律百褶裙对 Blender 落地友好；构图边缘最干净，
利于 S2 转三视图原画）。备选：若希望压建模工期选 **C**；B 不建议首选。

## 4. §7.4 首段两项书面结论

### 4.1 二次元微调权重逐卡许可核验（§7.4 条 1 / 行 6）

核验日期 2026-12-26，主源 = HuggingFace 官方模型卡 + 链接许可原文：

| 权重 | 许可（卡片标注+链接核实） | 输出商用 | 输出再分发 | 裁决 |
| --- | --- | --- | --- | --- |
| `cagliostrolab/animagine-xl-4.0` | CreativeML Open RAIL++-M（=SDXL 原许可无改动） | 有条件允许 | 有条件允许 | **CONDITIONAL** |
| `cagliostrolab/animagine-xl-3.1` | 现行卡片 Open RAIL++-M（早期曾标 FAIPL-1.0-SD，以现行卡为准） | 有条件允许 | 有条件允许 | **CONDITIONAL（须钉住卡片版本）** |
| Pony Diffusion V6 XL | 模型页 FAIPL-1.0-SD（魔改：禁收费推理服务），HF 镜像 tag `creativeml-openrail-m` 与正文不符 | 静态图输出不受模型许可限制（FAIPL：“output 不在本许可范围内”） | 同左 | **CONDITIONAL（tag 不可信，须以作者页条款+确切版本为准）** |
| Pony 各镜像/衍生（AstrionPhoenix17、Aipoon 等） | 无独立已核验卡片 | — | — | **BLOCKED** |
| `black-forest-labs/FLUX.1-schnell` | Apache-2.0（卡片明示商用允许） | 允许 | 允许（就权重许可而言） | **CONDITIONAL\*** |
| `stabilityai/stable-diffusion-2-1` | CreativeML Open RAIL++-M（非 NC 类） | 有条件允许 | 有条件允许 | **CONDITIONAL** |

\* OpenRAIL++-M §III 仅声明“licensor 对输出不主张权利”，**并未向用户授予输出
版权**；故任何 AI 图入 `Asset/Characters/` 走 MIT 式再分发前，仍需逐图做权利
自查（不含他人角色/商标/可辨认艺人特征）。结论：**行 6 的“逐卡核验”成立且已完成
——S1 概念图不受这些权重影响（走百炼 API 生成），但本地化路线（§1.2 备择）今后
仅可用上表 CONDITIONAL 行，且禁止用 Pony 未核验镜像**。

### 4.2 百炼条款官方原文复核（§7.4 条 2 / 行 16，记条款号）

依据（官方原文，非第三方摘要）：《阿里云百炼服务协议》（生效 2026-09-02，
terms.alicdn.com）；《阿里云百炼体验功能特别说明》（生效 2026-07-23）；
《新人免费额度》帮助页（更新 2026-12-21）；《人工智能生成合成内容标识办法》
（2025-09-01 施行，中国政府网）。要点：

1. **输出 IP**：§7.5——用户对上传内容具合法知识产权时，合成内容知识产权归用户；
   是否构成知识产权及归属由用户自行判断。§7.6——对外商业化使用前须自行评估。
   → **有条件商用/再分发成立**，非无条件保证。
2. **禁转售与禁训练竞争模型**：§4.6——不得转售服务及平台内模型、不得利用服务/
   模型（**含输出内容**）训练开竞争产品。**不禁止把图像放入游戏/仓库**。
3. **体验 vs API 免费额度（行 16 关键修正）**：明确“仅可用于体验目的、不得商用、
   不得向第三方传播分发”的是《体验功能特别说明》**§5**（模型体验入口）。标准
   API 的新人免费额度（帮助页）只是费用抵扣，服务协议 §3.2.3/§4.7 对免费额度
   输出**无商用禁令**。→ 行 16 中“trial/体验 quota 禁商用”应限定为**体验入口**，
   “API 免费额度=体验额度”的第三方说法不成立。
4. **标识义务**：协议 §4.3.1(3)+《标识办法》§4/§5/§10——发布传播依法需标识的
   AI 内容须显著标识、不得删除篡改已有标识。API 输出文件是否自带标识未验证，
   **入库/发布前检查实际元数据并保留标识**。
5. **数据条款**：标准服务 §6.2.1/§6.2.5（客户业务数据控制权、未授权不训练）；
   但 Token Plan 个人版/Coding Plan 另受 §5.2.2（输入输出可用于服务改进，停止
   使用仅止未来）。**资产生图走 PAYG 标准 API，不走 Token Plan 键**（本记录
   即此口径的执行证据；Token Plan 键仅用于交互视觉核验，非资产生产线）。
6. Wan/Qwen-Image 无独立商用授权页；不得援引“付费 API=自动商用许可”表述。

**书面结论**：MYGE 用百炼标准 API（含新人免费额度抵扣）生成 p01 概念图并开源
再分发，**有条件可行**：输入权利自查 + 不用输出训练竞争模型 + 不转售服务 +
标识合规 + 逐图权利评估；体验入口内容一律不得入库。§6.2 行 16 的裁决文字建议
按本节修订（提交 S1 PR 时不直接改方案文档，留待评审）。

## 4bis. 人审 gate 裁决（2026-12-26 20:0x +08:00，经窗执政转达）

**放行：用户圈定 A（学院风），无附加修改。** 裁决要点与后续衔接：

- `k47:concept-approve` 通过对象 = `Asset/Characters/p01/concept/p01-concept-A.png`
  （自 `out/…/concept-candidates/` 冻结入树，SHA-256 同 §3，API 出处记录
  `p01-concept-A-record.json` 随件归档；通道=百炼 PAYG 标准 API，非体验入口）。
- 被选方向的落地注记（人审附带观察，转 S3 建模检查项）：**袖口白色内衬与黑色
  外套交接处略显生硬**——建模时以内衬独立部件（独立 UV 区/明确拓扑边界）表达，
  纹理接缝置于袖口暗面；不得用贴图糊边掩盖结构。
- 未选 B/C 移入 `out/char/p01/rejected/`（§2.1 规则 4：拒绝产物隔离、不覆盖批准
  目录），保留原始 SHA-256 备查：
  B `678ec0e2…a102`；C `f8fbfb5c…2cf8c`。
- S2 范围（人审放行后的续段）：A 定稿 → 原画集（turnaround 三视图+face sheet+
  colour key，方案 §1.2）→ 风格卡 `_style/anime-default/style-card.md` 结构锁
  （silhouette/proportion/costume topology 锁定，palette 可调）→ Blender
  网格/骨架/蒙皮实作线开工 → NPR 迭代（outline ramp 细化，效果段后续）。

## 5. 验证与 CI 状态（已回填 2026-12-26 21:2x）

- 分支启用了 auto-cancel-pending：`526df6d3/3fdaae33/d27e70de/61f8d1fb` 四条
  pipeline 被后续 push 自动取消（superseded），验证门按 tip revision 判定。
- **tip `f92b4562`（含本记录全部代码改动）三平台全绿**：pipeline
  `fc33eec1-5f8f-4bb7-b57e-bfa12e21c5ac`，workflow `build-and-test`
  `f9d2085a-e006-4ec8-ae87-685eb12055a2`，17/17 jobs succeeded
  （build_windows / build_linux / build_macos、windows_matrix_* 全矩阵、
  windows_regression、windows_unit_debug），2026-12-26 21:18 +08:00 结束。
  链接：https://app.circleci.com/pipelines/github/netwarm007/GameEngineFromScratch
- 由此 §7.4 条 3 的跨编译器判定落地：npr 两阶段在 macOS Metal 转换链
  （SPIRV-Cross MSL）编译通过，且 `TEST_VulkanShaderAbi`（含新增
  `npr.vert|npr.frag` 配对与描述符校验）在 CI 通过。
- 本机 Vulkan 运行时仍如实记未验（驱动缺 surface，§6）；GL/D3D12 编译链
  本机已绿。

## 6. 环境诚实注记（窗机）

AMD Radeon 核显 3GB / 无 CUDA / Vulkan 驱动缺 surface（本机运行时回退，GL 与
D3D12 路径正常）；生图与视觉核验全部走云端额度（瀑布见 §3）；零新增现金。
本段未使用任何本地扩散模型（GPU 不可行，方案 Machine capability 表一致）。
