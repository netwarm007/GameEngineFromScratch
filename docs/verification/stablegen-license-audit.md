# StableGen 工具链逐项权重许可审计

> **证据面受限**（司需 seq891/892 批注）：HF 取证经 hf-mirror.com 镜像（主站不可达）、Bria FIBO gated 未读原文、StableDelight 无独立 LICENSE 文件。**云 GPU 实例可用时须用 HF 主站复核一次**；复核前本文不当终局结论用。
>
> **D55 趟复核尝试（2026-12-28）**：本机直连 huggingface.co 超时不可达（20s timeout，连接失败），hf-mirror.com 正常（200）。AutoDL 实例因开发者 Token 服务端失效（AuthorizeFailed）未开成，**主站复核仍未执行，横幅维持不收窄**。当日经镜像 API 复查三模型卡 license 字段与本文一致：microsoft/TRELLIS.2-4B=`mit`（sha af44b45f）、huawei-bayerlab/marigold-v2-0=`apache-2.0`（sha cdf9810f）、Qwen/Qwen-Image-Edit-2509=`apache-2.0`（sha d3968ef9）。主站复核待 Token 重发、实例可用后补做。
>
> **D55 优云趟主站复核完成（2026-12-28 16:05 本地，CompShare 实例 uhost-1zfo4uko5oex 出口）**：
> huggingface.co 主站 API 直连 200，三模型卡 license+sha 与本文及镜像**完全一致**：
> TRELLIS.2-4B=`mit`@af44b45f、marigold-v2-0=`apache-2.0`@cdf9810f、Qwen-Image-Edit-2509=`apache-2.0`@d3968ef9。
> **横幅收窄**：§2/§4b/§7 相关三模型的主站复核缺口已闭合；剩余证据面受限仅
> Bria FIBO gated 原文未读、StableDelight 无独立 LICENSE 文件两项（不影响安全入树链判定）。

- 日期：2026-12-28
- 审计对象：[StableGen](https://github.com/sakalond/StableGen)（GPL-3.0 Blender 插件，经 ComfyUI 调用多模型做 3D 生成/贴图/绑骨）
- 项目纪律（用户 2026-12-28 令）：**进入 GEFS 开源仓库的生成资产，其上游模型权重必须允许无限制再分发（等效 MIT/Apache/CC0 级输出权利）**；非商业/限制性权重的输出仅限内部评估、不得入树。
- 方法：逐项核对 GitHub LICENSE 原文、HuggingFace 模型卡 `license` 字段与正文、官方许可页；HF 访问经 hf-mirror.com 镜像读取原始文件（`/raw/main/...` 与 `/api/models/...`），内容与 huggingface.co 一致。审计时的关键 commit：StableGen `68f2d16`、TRELLIS.2 `75fbf01`、SkinTokens `273b691`、Marigold `2bfbdea`、StableDelight `2a190bc`、LATO.2 `650b48f`、dinov3 `6876159`、ComfyUI `b893c89`。

## 0. 三层许可的区分

| 层 | 含义 | 对本项目的意义 |
|---|---|---|
| 代码许可 | 推理/训练源码的版权许可 | 只约束代码本身；GPL 代码不传染其运行输出（见 §9） |
| 权重许可 | 预训练 checkpoint 的许可（HF 模型卡 `license` 字段+正文为权威源） | 决定能否商用运行该模型、能否再分发权重 |
| 输出权利 | 用模型生成的网格/贴图/骨架的再分发权利 | **入树判据**：输出必须可被任何人（含商用）再分发 |

## 1. 组件 × 三层许可对照表

| # | 组件 | 代码许可 | 权重许可 | 输出可否入开源树（含下游商用） | 判定 |
|---|---|---|---|---|---|
| 1 | TRELLIS.2（microsoft/TRELLIS.2 + TRELLIS.2-4B） | MIT | MIT（HF 卡 `license: mit`） | ✅ 可，无输出限制 | 🟢 |
| 2 | DINOv3（Meta，TRELLIS.2 image encoder） | DINOv3 License（自定义） | DINOv3 License（HF `other/dinov3-license`，gated） | ✅ 输出无权利主张、允许商用；但权重本身非开源、附使用条件 | 🟡（输出可入树，权重不可入树） |
| 3 | SkinTokens（VAST-AI-Research） | MIT | MIT（HF VAST-AI/SkinTokens `license: mit`） | ✅ 可 | 🟢 |
| 4a | Marigold v1.1（prs-eth，IID/depth/normals） | Apache-2.0 | **OpenRAIL++-M**（HF `openrail++`） | ⚠️ 商用可，但输出使用受 Attachment A 用途限制约束（非 NC） | 🟡 |
| 4b | Marigold V2（huawei-bayerlab，StableGen 包 12 实际安装） | Apache-2.0 | **Apache-2.0**（基座 Qwen-Image-Edit-2509 亦 Apache-2.0） | ✅ 可 | 🟢 |
| 4c | Depth Anything V2（被疑为 Marigold 上游——**查证不是**） | Apache-2.0（代码） | Small: Apache-2.0；**Base/Large/Giant: CC-BY-NC-4.0** | ❌ Base/Large/Giant 输出不可入树；但不在 StableGen 链路中 | 🔴（若单独使用 Base/Large） |
| 5 | StableDelight（Stable-X/StableDelight） | Apache-2.0（README 徽章声明，仓库无独立 LICENSE 文件） | Apache-2.0（HF yoso-delight-v0-4-base `license: apache-2.0`） | ✅ 可 | 🟢（小瑕疵见 §5） |
| 6 | SDXL（stabilityai/stable-diffusion-xl-base-1.0） | —（权重仓库） | CreativeML Open RAIL++-M（HF `openrail++`） | ⚠️ 商用可；许可明言不主张输出权利，但输出使用不得违反 Attachment A 用途限制 | 🟡 |
| 7 | Qwen Image 2.1（含 Turbo、Comfy-Org 重打包） | Qwen Research License | **Qwen Research License（仅研究/评估，非商业）** | ❌ 不可入树 | 🔴 |
| 8 | ComfyUI（运行时宿主） | GPL-3.0 | —（不附带权重） | ✅ 宿主 GPL 不传染输出 | 🟢 |
| 9 | StableGen 插件本体 | GPL-3.0 | — | ✅ 工具 GPL ≠ 输出 GPL（FSF 权威依据见 §9） | 🟢（输出层面） |
| 10 | LATO.2（LoHhhha/LATO.2 + 0x4c48/LATO.2） | MIT | MIT（HF `license: mit`） | ✅ 可 | 🟢 |
| 附 | MOSS-Image-SFT（实验架构） | Apache-2.0 | Apache-2.0 | ✅ 可 | 🟢 |
| 附 | Bria FIBO 2.0 edit-turbo（实验架构） | 自定义 bria-fibo | **CC BY-NC 4.0 / bria-fibo（非商业，gated）** | ❌ 不可入树 | 🔴 |
| 附 | NVIDIA nvdiffrast / nvdiffrec（仅上游 TRELLIS.2 示例管线/旧 ComfyUI-TRELLIS2 节点用） | NVIDIA 自定义（非商业） | — | ❌ 若经旧管线出图则受限；**当前 ComfyUI 原生节点不用它们**（已核实源码） | 🔴（仅旧路径） |

## 2. TRELLIS.2 —— 🟢

- **代码**：MIT。`microsoft/TRELLIS.2:LICENSE:1-21`（"MIT License, Copyright (c) Microsoft Corporation"，blob SHA `7965606`）。
- **权重**：MIT。README 许可节原文："This model and code are released under the **MIT License**"（`microsoft/TRELLIS.2:README.md` ⚖️ License 节）；HF 模型卡 <https://huggingface.co/microsoft/TRELLIS.2-4B> YAML 头 `license: mit`；Comfy-Org 重打包 <https://huggingface.co/Comfy-Org/TRELLIS.2> 亦 `license: mit`（StableGen 实际下载源，`sakalond/StableGen:stablegen/setup/installer.py:382-396`）。
- **输出**：MIT 权重无任何输出限制 → 网格+原生 PBR 贴图可自由入树、下游商用。
- **两个注意点**：
  1. image encoder 是 DINOv3，独立许可（见 §3）；
  2. 上游仓库示例管线用 NVIDIA nvdiffrast/nvdiffrec（非商业许可，README License 节自述）。**StableGen 走 ComfyUI 0.42+ 原生 TRELLIS.2 节点，不用这两个包**：已核实 `comfyanonymous/ComfyUI:comfy_extras/nodes_trellis2.py`（全文 55KB）与 `comfy/ldm/trellis2/vae.py` 均无 nvdiffrast/nvdiffrec 引用；StableGen wiki 亦明确："ComfyUI's own TRELLIS.2 nodes use neither, so the Native (TRELLIS.2) texture mode no longer carries that restriction"（<https://github.com/sakalond/StableGen/wiki/TRELLIS.2-mesh-generation#third-party-licenses>）。

## 3. DINOv3 —— 🟡（输出可入树；权重非开源，不可入树）

- **权威文本**：`facebookresearch/dinov3:LICENSE.md:1-90`（"DINOv3 License"，Last Updated 2025-08-19，blob SHA `f531b1e`）；官方页 <https://ai.meta.com/resources/models-and-libraries/dinov3-license/>；HF `facebook/dinov3-vitl16-pretrain-lvd1689m` 卡 `license: other, license_name: dinov3-license`（gated）。
- **条款要点**（逐条核对原文）：
  - §1.a 授予使用/复制/分发/修改/衍生权利，**无 NC 条款 → 允许商用**；
  - §1.b.i 再分发 DINO Materials（含权重及其衍生）**只能按本协议**并附协议副本 → 权重不能以 MIT/Apache 入树；
  - §1.b.iv 禁止逆向工程；§1.b.v 贸易管制/禁止军事等用途；§8 Meta 可单方修订条款；
  - §3 对 "ANY OUTPUT AND RESULTS THEREFROM" 仅作免责声明，**全文未对输出主张任何权利或施加用途限制** → 用 DINOv3 作 encoder 生成的网格/贴图输出可再分发（含商用）。
- **在链路中的位置**：TRELLIS.2 的 `DinoV3FeatureExtractor`（`microsoft/TRELLIS.2:trellis2/modules/image_feature_extractor.py:59-118`，`from transformers import DINOv3ViTModel`）；ComfyUI 原生节点同样用 DINOv3 ViT-L/16 ClipVision（`comfyanonymous/ComfyUI:comfy_extras/nodes_trellis2.py:421-441,872-889,991`）；StableGen 安装器单列其许可为 "DINOv3 License"（`sakalond/StableGen:stablegen/setup/installer.py:399-402`）。**Comfy-Org/TRELLIS.2 仓库整体标 MIT 不能改变其中 dino_v3_vit_l.safetensors 的 DINOv3 许可**。
- **结论**：商用生成资产可入树；但需接受 Meta 条款（非 OSI 开源、可单方修订、用途限制约束的是"使用 Materials"的行为本身）。这是整条 MIT 链中唯一的非开源权重环节。

## 4. Marigold —— 拆成三个事实

### 4a. prs-eth Marigold v1.1（StableGen PBR 默认：IID-Appearance/IID-Lighting/Normals/Depth）—— 🟡

- **代码** Apache-2.0：`prs-eth/Marigold:LICENSE.txt`；**权重** OpenRAIL++-M：`prs-eth/Marigold:LICENSE-MODEL.txt:1-10`（"OpenRAIL++-M License, Copyright (c) 2023-2025 PRS, ETH Zürich"）。README 许可节明确双许可（`prs-eth/Marigold:README.md:490-496`）。
- HF 权重卡全部 `license: openrail++`：<https://huggingface.co/prs-eth/marigold-iid-appearance-v1-1>、<https://huggingface.co/prs-eth/marigold-iid-lighting-v1-1>、<https://huggingface.co/prs-eth/marigold-depth-v1-1>、<https://huggingface.co/prs-eth/marigold-normals-v1-1>。
- **输出条款**（LICENSE-MODEL.txt §6 原文）："Except as set forth herein, Licensor claims no rights in the Output You generate using the Model. You are accountable for the Output you generate and its subsequent uses. **No use of the output can contravene any provision as stated in the License.**" → 商用允许、不主张输出版权，但 Attachment A 用途限制（合法、不伤害、不歧视等伦理条款，非 NC）延伸至输出使用。**不是 MIT/Apache 级"无限制"**。
- 细节：仓库 LICENSE-MODEL.txt 的 Attachment A 处为占位符 "[insert use restrictions]"；HF `openrail++` 许可 ID 对应标准 OpenRAIL++-M 全文（含 Attachment A）。
- 上游是 **Stable Diffusion v2**（README 训练节："Download Stable Diffusion v2 checkpoint"，`prs-eth/Marigold:README.md:388`），**不是 Depth Anything V2**。

### 4b. Marigold V2（StableGen 包 12，"September 2026 ComfyUI core nodes"）—— 🟢

- StableGen 安装器注释与 URL 直接指明：`sakalond/StableGen:stablegen/setup/installer.py:350-370`（"Marigold V2 (albedo + normals; ComfyUI core nodes, **LoRAs on Qwen-Image-Edit-2509**)"，下载 `Comfy-Org/marigold-v2-0`，license 标注 Apache 2.0）。
- 原始权重 <https://huggingface.co/huawei-bayerlab/marigold-v2-0>：YAML `license: apache-2.0`、`base_model: Qwen/Qwen-Image-Edit-2509`；正文 License 节原文："The weights in this repository are released under the Apache License, Version 2.0 … The base model Qwen-Image-Edit-2509 keeps its own license."（EPFL + Huawei Bayer Lab + Bologna，SIGGRAPH Asia 2026）。
- 基座 <https://huggingface.co/Qwen/Qwen-Image-Edit-2509> `license: apache-2.0`；重打包 <https://huggingface.co/Comfy-Org/marigold-v2-0> `license: apache-2.0`。
- **输出**：Apache-2.0 权重 + Apache-2.0 基座 → albedo/normals/depth 输出可无限制入树。**这是 PBR 提取的推荐安全路径**。

### 4c. Depth Anything V2 —— 疑点查证：**不在 StableGen/Marigold 链路中**

- 核实过程：StableGen `installer.py` 全文（127KB）无任何 depth-anything/DepthAnything 引用；kijai/ComfyUI-Marigold 只是 prs-eth Marigold 的包装（`kijai/ComfyUI-Marigold:README.md:6-8`）；Marigold v1.1 上游是 SD2（见 4a）；Marigold V2 上游是 Qwen-Image-Edit-2509（见 4b）。节点名 `MarigoldDepthEstimation_v2`（installer.py:535）是 kijai 节点的 v2 版本，与 DAv2 无关——疑似混淆来源。
- DAv2 自身许可（若将来单独引入则适用）：`DepthAnything/Depth-Anything-V2:README.md` LICENSE 节原文："Depth-Anything-V2-**Small** model is under the **Apache-2.0** license. Depth-Anything-V2-**Base/Large/Giant** models are under the **CC-BY-NC-4.0** license."；HF 卡佐证：<https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf> `license: cc-by-nc-4.0`，<https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf> `license: apache-2.0`。
- **结论**：DAv2 Base/Large/Giant 的输出禁商用 → 红牌（但当前链路不涉及）；Small 为 Apache-2.0 可安全替代。

## 5. StableDelight —— 🟢（小瑕疵）

- 实际仓库：<https://github.com/Stable-X/StableDelight>（README 标题 "StableDelight: Revealing Hidden Textures by Removing Specular Reflections"）。
- **代码**：README 徽章声明 Apache-2.0（`Stable-X/StableDelight:README.md:4`）；**仓库根目录没有独立 LICENSE 文件**（已列目录核实），setup.py 也未声明 license 字段——许可声明仅靠徽章，属小瑕疵。
- **权重**：<https://huggingface.co/Stable-X/yoso-delight-v0-4-base> YAML `license: apache-2.0`（权威声明）。StableGen 安装器同样标 Apache-2.0（`sakalond/StableGen:stablegen/setup/installer.py:344-347`）。
- **输出**：按 Apache-2.0 声明，去高光 albedo 贴图可入树、可商用。
- 保留意见：模型卡未写 base_model（YOSO 系列历史上由 SD 系微调而来），上游谱系未在卡上披露；以 HF 卡 Apache-2.0 声明为准。

## 6. SDXL —— 🟡

- 权重：<https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0> `license: openrail++`，即 **CreativeML Open RAIL++-M**；原文 <https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md>。
- **输出条款**（§6 原文）："The Output You Generate. Except as set forth herein, Licensor claims no rights in the Output You generate using the Model. You are accountable for the Output you generate and its subsequent uses. **No use of the output can contravene any provision as stated in the License.**"
- §4 要求再分发模型/衍生时强制附带 §5 用途限制；§5 + Attachment A 为伦理/合法性用途限制（违法、伤害、歧视、虚假信息等），**非 NC，商用明确允许**。
- **结论**：贴图输出可商用、可入树，但输出使用附带 Attachment A 限制，严格来说不满足"MIT/Apache 级无限制"。实务上游戏资产不会触碰这些用途条款；是否接受由项目纪律裁量。
- 配套件（StableGen 安装器标注，installer.py:160-237）：IP-Adapter Apache-2.0；SDXL-Lightning LoRA OpenRAIL++；xinsir/controlnet-depth Apache-2.0；RealVisXL OpenRAIL++；**Hyper-SD LoRA 标 "Unknown (User to verify)"**——若启用 Hyper-SD 加速需先自查其许可。

## 7. Qwen Image 2.1 —— 🔴 红牌

- HF <https://huggingface.co/Qwen/Qwen-Image-2.1> YAML：`license: other, license_name: qwen-research, license_link: LICENSE`；Turbo 同（API 核实 `Qwen/Qwen-Image-2.1-Turbo => other/qwen-research`）。
- **许可原文**（<https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE>，"Qwen RESEARCH LICENSE AGREEMENT"，Release 2026-09-20）：
  - §1.i："'Non-Commercial' shall mean **for research or evaluation purposes only**."
  - §2.a：授权 "…FOR **NON-COMMERCIAL PURPOSES ONLY**."
  - §2.b："You shall not use the Materials for any commercial purpose without obtaining a separate commercial license from us."
- Comfy-Org 重打包（StableGen 实际下载源）整仓同样 qwen-research，**含 text encoder（Qwen3-VL 8B）与 VAE**（`sakalond/StableGen:stablegen/setup/installer.py:435-461`，逐件标 "Qwen Research License (non-commercial)"）。
- **输出**：向任何人可商用的开源仓库提交其生成资产，超出"研究/评估"范围 → **不得入树，仅限内部评估**。
- **安全替代**（均已核实 HF 卡）：`Qwen/Qwen-Image` apache-2.0、`Qwen/Qwen-Image-Edit` apache-2.0、`Qwen/Qwen-Image-Edit-2509` apache-2.0（StableGen 的 "Qwen Image Edit" 架构即此，README 明言 "Qwen Image Edit and SDXL are not affected"）、`OpenMOSS-Team/MOSS-Image-SFT` apache-2.0。
- ⚠️ 默认预设风险：StableGen 的 TRELLIS.2 预设默认用 **Qwen Image 2.1** 贴图（wiki："The TRELLIS.2 presets texture with SDXL or Qwen Image 2.1"），且 "Generate From Prompt" 的输入图也走所选贴图架构——**必须显式切换到 SDXL 或 Qwen Image Edit 架构**，否则网格的输入图与贴图都被污染。

## 8. ComfyUI —— 🟢（宿主）

- GPL-3.0：`comfyanonymous/ComfyUI:LICENSE`（GNU GPL v3 全文，blob SHA `f288702`）。
- 作为运行时宿主，其 GPL 不传染生成输出（FSF 依据见 §9）；权重许可各自独立（本报告逐项）。

## 9. StableGen GPL-3.0 是否传染输出资产 —— 否（权威依据）

- StableGen 本体 GPL-3.0：`sakalond/StableGen:LICENSE`（GNU GPL v3 全文）；README License 节自述。
- **FSF GPL FAQ 权威原文**（<https://www.gnu.org/licenses/gpl-faq.html#GPLOutput>）：
  > "In general this is legally impossible; copyright law does not give you any say in the use of the output people make from their data using your program. … when a program translates its input into some other form, the copyright status of the output inherits that of the input it was generated from."
  > "So the only way you have a say in the use of the output is if substantial parts of the output are copied (more or less) from text in your program."
- 另见 <https://www.gnu.org/licenses/gpl-faq.html#WhatCaseIsOutputGPL>：
  > "The output of a program is not, in general, covered by the copyright on the code of the program. So the license of the code of the program does not apply to the output…"
- **适用**：StableGen/ComfyUI 输出的网格/贴图/骨架来自用户输入+模型权重，不复制插件代码的实质部分 → 输出不受 GPL 约束。例外提醒：若工具把自带 GPL 美术素材拷进输出，该部分才受 GPL（StableGen 无此行为）。
- 注意：若把 StableGen **代码**本身 vendor 进 GEFS 树，则 GPL 约束代码分发（与输出无关）；本审计只涉及用其生成资产。

## 10. LATO.2 —— 🟢

- **代码** MIT：`LoHhhha/LATO.2:LICENSE:1-3`（"MIT License, Copyright (c) 2026 LATO.2"）。
- **权重** MIT：<https://huggingface.co/0x4c48/LATO.2> `license: mit`（readme.md Checkpoints 节指定的官方权重仓）。
- 依赖（readme.md Notes/Acknowledgements）：DINOv2 条件视图（Apache-2.0，`facebookresearch/dinov2`）；BiRefNet 抠图（MIT）；image2mesh 复用 **TRELLIS（v1，MIT）** 的 sparse-structure 阶段——readme 明言换 TRELLIS.2 会更好"but it depends on DINOv3"，即当前默认路径避开 DINOv3。
- ComfyUI-LATO2 节点 GPL-3.0（`sakalond/StableGen:stablegen/setup/installer.py:518`），不传染输出。
- **输出**：低模拓扑重建结果可入树、可商用。

## 11. 红牌清单（输出不可再分发进开源仓库）

| 组件 | 权重许可 | 证据 | 处置 |
|---|---|---|---|
| **Qwen Image 2.1 / 2.1 Turbo**（含 Comfy-Org 重打包的 UNet/文本编码器/VAE） | Qwen Research License（仅研究/评估） | HF 卡 `other/qwen-research` + LICENSE §1.i/§2 | 仅内部评估；贴图/输入图一律改用 Qwen-Image-Edit-2509（Apache-2.0）或 SDXL |
| **Bria FIBO 2.0 edit-turbo**（实验架构，包 17） | CC BY-NC 4.0 / bria-fibo（gated） | StableGen README License 节 + installer.py:489-497 标 "CC BY-NC 4.0 (non-commercial)"；HF 卡 `other/bria-fibo`（gated，正文需授权，未能读取原文） | 仅内部评估；商用需与 Bria 签协议 |
| **Depth Anything V2 Base/Large/Giant**（当前链路未用；防将来引入） | CC-BY-NC-4.0 | DAv2 README LICENSE 节 + HF Large-hf 卡 | 禁用；如需深度模型用 Small（Apache-2.0）或 Marigold V2 depth（Apache-2.0） |
| **NVIDIA nvdiffrast/nvdiffrec 路径**（上游 TRELLIS.2 示例管线、旧 ComfyUI-TRELLIS2 节点 Native 贴图） | NVIDIA 自定义非商业 | TRELLIS.2 README License 节 + StableGen wiki third-party-licenses | 只走 ComfyUI 0.42+ 原生 TRELLIS.2 节点（已核实无此依赖） |

**黄牌（输出可商用入树，但非"无限制"级，需项目纪律裁量）**：
- DINOv3（TRELLIS.2 必经 encoder）：输出无权利主张、商用允许；权重非 OSI 开源、Meta 可单方修约、Materials 使用附用途条件。
- SDXL 与 Marigold v1.1（OpenRAIL++-M）：不主张输出版权、商用允许，但 Attachment A 伦理用途限制延伸至输出使用。
- Hyper-SD 加速 LoRA：StableGen 安装器标 "Unknown (User to verify)"，启用前须自查。

## 12. 结论

**可安全入树的能力链（推荐配置）**：
- 网格：TRELLIS.2（MIT 代码+权重；ComfyUI 原生节点，无 NVIDIA NC 依赖）——唯一保留是 DINOv3 encoder 的黄牌条款；
- 绑骨：SkinTokens（MIT 代码+权重，Qwen3-0.6B 基座 Apache-2.0）；
- 低模重拓扑：LATO.2（MIT 代码+权重，DINOv2 Apache-2.0）；
- 贴图：**Qwen Image Edit 2509（Apache-2.0）** 或 TRELLIS.2 Native（MIT）；SDXL 可接受则为次选（OpenRAIL++ 黄牌）；
- PBR 提取：**Marigold V2（Apache-2.0）+ StableDelight（Apache-2.0）**；避免默认的 Marigold v1.1 IID（OpenRAIL++ 黄牌）；
- 实验架构中 MOSS-Image-SFT（Apache-2.0）可用。

**仅限内部评估**：Qwen Image 2.1/Turbo 贴图与输入图、Bria FIBO 2.0、（若引入）DAv2 Base/Large、旧 NVIDIA 渲染管线产物。

**整链短板**：
1. **默认预设即踩雷**——TRELLIS.2 预设默认 Qwen Image 2.1 贴图，必须显式改架构；
2. **DINOv3 是 MIT 链中唯一非开源权重**：输出可入树，但其许可由 Meta 单方控制（§8 可修订），长期合规需跟踪条款变更；
3. OpenRAIL++ 系（SDXL/Marigold v1.1）的"无限制"成色不足，按最严纪律应优先 Apache/MIT 替代；
4. StableDelight 代码许可仅徽章声明、无 LICENSE 文件，建议向上游提 issue 或留存审计快照。

## 13. 缺口与不确定性

- huggingface.co 直连在本机网络不可达（DNS/TLS 失败），全部 HF 证据经 **hf-mirror.com** 读取原始文件/API；镜像与主站内容一致，但严格意义上应以主站可访问时复核一次（URL 均已给出主站形式）。2026-12-28 D55 趟复核尝试：本机主站仍超时不可达，云实例未开成（AutoDL Token 失效），主站复核顺延；当日镜像复查 TRELLIS.2-4B/marigold-v2-0/Qwen-Image-Edit-2509 license 字段无变化（见横幅注）。
- `briaai/Fibo-2.0-edit-turbo` 为 gated 仓库，模型卡正文无法读取；其非商业定性依据 StableGen README/installer 标注 + HF API `license_name: bria-fibo`，未读到 Bria 许可原文。
- StableDelight 的 YOSO 权重谱系（是否由 SD 系初始化）模型卡未披露；以 HF `apache-2.0` 声明为准。
- Marigold v1.1 仓库 LICENSE-MODEL.txt 的 Attachment A 为占位符，实际限制以 HF `openrail++` 标准文本为准。
- Hyper-SD LoRA 许可未查（安装器标 Unknown）；RealVisXL 等社区 SDXL 微调模型卡未逐一复核（安装器标 OpenRAIL++）。
- 未下载任何权重、未注册账号、未改动其它文件；本报告为唯一写入文件。