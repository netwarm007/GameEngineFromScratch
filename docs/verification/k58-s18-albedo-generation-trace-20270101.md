# K-58 后续：s18-p01r2 basecolor 生成链追溯，并与 s20-p01r3 / s14 对比（2027-01-01）

> 卡片：K-58 后续（全程只读追溯）。任务源 = 用户 12-01 19:49 原话（经父席 3662dbb2 转达）：
> "s18-p01r2\p01.blend 当中的贴图 basecolor 是没有将 PBR 光照烘焙进去的，是最接近平涂的版本；
> 请追溯 s18-p01r2 的 p01 生成方法，并和 s20-p01r3、s14 比较（后面两个光照均进入 basecolor）。"
>
> 纪律：三个源目录（`s18-p01r2/`、`s20-p01r3/`、`s14/`）零改/零移/零删（Blender headless 只读打开、不保存）；
> 产物全部落 `build-nprcheck/s18-trace/`（`build*/` 被 `.gitignore:34` 忽略 → 留盘不入树，K-60 同例）；
> 零 API、零现金、未 push、未碰 flatpipe/bake 产线、未碰 k47-scorer worktree。

## 0. 结论速览

1. **s18 的"无光照 basecolor"不是去光照步骤的功劳，而是"平输入"的免费结果**：全链无 delight、无色板归一；
   贴图 = Tripo H3.1 原厂 PBR baseColor（`Color.jpg` 2048²）原样交付，而输入是手绘平涂三视图——没有光照可供继承。
2. **s20 与 s18 管线逐步同构（同端点、同参数、同 skin_fix、同导出），唯一实质差异 = 输入视图**：
   s20 输入是 Tripo `image-to-multiview` 从强光照渲染图 R2frontT2 合成的四视图；光照先在 multiview 段被烤一次、
   再被 H3.1 纹理段照单继承。
3. **s14 的交付 basecolor 是手工平涂色板重建，三者中最平**。用户前提"s14 光照进入 basecolor"
   **未在 `s14/` 目录任何产物上复现**（穷尽核查见 §5 缺口 1）；最可能的观察对象是 s14 谱系
   **重建前的原厂 basecolor 一代**（`s13/parts/v46_basecolor.png`，目检带明显明暗；`s14_tex_pre_weightfix.blend`
   中同名数据块 `s14_basecolor` 现已数据丢失）——请用户指认具体文件后可同口径复测。
4. 无灯（emission）渲染同口径定量：**光照残留 s14 < s18 < s20**
   （四视均值 soft_grad 0.074 / 0.396 / 0.556；navy 区亮度 std 0.032 / 0.064 / 0.100）。
   即：用户对 s18 vs s20 的判定成立；对 s14 的判定与产物相反（s14 比 s18 更平）。
5. 机制权威证据沿用同日 K-60 受控实验（`docs/verification/k60-flatfront-tripo-flatness-20270101.md`）：
   Tripo 纹理段**只继承不放大**（multiview-front std 7.76 → albedo-front 7.47），而 **image-to-multiview 段自身 +1.96**。

---

## 1. s18-p01r2 p01 生成链逐步还原（全部带出处）

| # | 步骤 | 出处（文件 : 行） |
|---|---|---|
| 1 | **输入图**：用户过审件 `out/char/p01/refs/R2v3-wide-20261228-2224-d-1.png`（12-28 22:5x 过审，单件单系契约）→ 三视裁切 `refs/r2v3d1_{front,side,back}.png`（全图连通域最大分量裁切、水印独立组件排除、边距 5%） | `s18-p01r2/manifest.json : input` |
| 2 | **3D 生成**：百炼网关 `POST /api/v1/services/aigc/video-generation/3d-generation`（`s18_gen.py:13`），参数 `texture=true, pbr=true, texture_quality=standard, quad=true, smart_low_poly=true, face_limit=8000`（`:20-21`），payload = 3 视 file_token + 1 空槽 `{}`（`:22-25`），model=`Tripo/Tripo-H3.1` | `s18_gen.py:13,20-25` |
| 3 | 生成任务：task `70cbb25f-135d-4185-be26-0845e04330de`，SUCCEEDED，`usage.3d_task_type=multi-image-to-3d`，45 credits（百炼 PAYG 现金通道）；下载 `pbr_model_url.fbx` / `rendered_image_url.webp` / `model_url` | `s18_gen_task.json`；下载循环 `s18_gen.py:50-66` |
| 4 | **端点性质**：这是百炼网关的 `multi-image-to-3d`（K-60 §0 已核：Tripo 原生端点列表无此端点，原生 image-to-model 只收单图） | `k60-flatfront-tripo-flatness-20270101.md` §0 |
| 5 | **albedo 来源**：Tripo 原厂 PBR baseColor，2048² JPEG `Color.jpg`，内嵌于 FBX；绑骨回传的 FBX 又重新内嵌同一张（Blender 实读 filepath `//tripo_rigging_ec0c24ee-8631-4c09-b71d-2e7bc9a8f3f3.fbm\Color.jpg`，packed、sRGB、2048²） | `s18-trace/material_dump.json`；`manifest.json : textures.source="Tripo factory PBR 2048"`、`textures.redline="贴图只走 H3.1 原厂 PBR"` |
| 6 | **唯一贴图调整 = 皮肤 metallic 修**：import 原厂 FBX（`s18_skin_fix.py:11`）→ 取 sRGB 图即 albedo（`:15`）→ 只改皮肤区 metallic→0、roughness≥0.85（`:31-32`）→ **`:43` albedo 零修改原样另存 `s18_albedo.png`** | `s18_skin_fix.py:11,15,31-32,43`；`s18_skin_fix.json : note="factory geometry/UV/albedo/normal untouched"` |
| 7 | **绑骨**：Tripo native `/animations/rig` v3.0-20260909 `spec=vrm`，task `ec0c24ee-8631-4c09-b71d-2e7bc9a8f3f3`，25 cr（tripo-pool），VRM-1.0-55 骨 | `s18_rig.py:1-3`；`s18_calls.jsonl` |
| 8 | **准备**：只把材质里的 metallic/roughness 节点换成 skin_fix 版，**原厂 albedo/normal 不动**；归一 1.65 m；建 COLOR_1 LineControl | `s18_prepare.py:3-4,37-46,99` |
| 9 | **动画**：idle 72f / walk 24f 程序化，NLA 双轨 | `s18_anim.py:1-3` |
| 10 | **导出**：打包贴图（原厂 albedo/normal + skin-fixed m/r）（`s18_export.py:34-42`）→ 两跑 `p01.glb`/`p01_run2.glb` 字节一致（`:67-68`）→ 存 `p01.blend`（`:69`） | `s18_export.py:34-42,67-69` |
| 11 | **交付件材质实读**（Blender 4.5 headless）：`tripo_mat_4bf55b5a` 的 `Image Texture:Color → Principled BSDF:Base Color` **直连**，无 delight / 无混合 / 无乘法节点；图像清单 = `Color.jpg`(baseColor) + `Normal.png` + `s18_metallic.png` + `s18_roughness.png` | `s18-trace/material_dump.json` |
| 12 | **delight / 去光照：无**（目录内无任何 delight 脚本）；**色板归一：无**；`s18_albedo.png` 与 glb 内嵌 `Color` 图探针逐项一致（同内容） | `s18-trace/metrics.json`、`metrics_glb.json` |

**一句话**：s18 的 basecolor = Tripo H3.1 从"平涂三视图"直接生成的原厂贴图，中间只有皮肤 metallic/roughness 修改，
贴图像素零处理、零去光照、零归一。

## 2. s20 / s14 同格式简表

### 2.1 s20-p01r3

| 项 | 内容 | 出处 |
|---|---|---|
| 输入视图 | `refs/{front,left,back,right}.png` ← Tripo `POST /v3/generation/image-to-multiview`（task `201a908b-73d7-454d-8313-a97fa51b3daf`，10 cr，纯视图合成、无 prompt，`identity_ref=Asset/Characters/p01/concept/p01-concept-A.png`）；视图命名 `R2tripo-20261229-1121-frontT2-*` → 源图 = **R2frontT2**（K-60 记录其亮带 std 16.02，强光照渲染图）；四视直接喂入，无裁切步骤 | `s20-p01r3/refs/run3-record.json`；`s20_gen.py:1-6`（"fed directly per-file (no connected-component crop needed)"） |
| 3D 生成 | 与 s18 **同端点、同参数**：`s20_gen.py:20-21`（PARAMS 逐字相同）、`:26-27`（4 视 payload）；task `bfda6ffc-1dce-483b-b5e0-d52490f45236`，`3d_task_type=multi-image-to-3d`，45 cr | `s20_gen_task.json` |
| albedo 来源 | 原厂 `Color.jpg` 2048²（Blender 实读 `//tripo_rigging_5293e7e9-948c-4b01-9004-5cab60b0d799.fbm\Color.jpg`，packed sRGB） | `s18-trace/material_dump.json` |
| 贴图调整 | 同款皮肤 metallic/roughness 修，albedo 原样（`s20_skin_fix.py:43`） | `s20_skin_fix.py` |
| delight / 色板归一 | **均无** | 同 s18 |
| 与 s18 的差异 | **只有输入视图**（+ 是否裁切）；端点、参数、后处理、材质图、导出全同 | `s18_gen.py` vs `s20_gen.py` 对读 |
| 记录缺口 | `s20_manifest.py:113` 会写 `manifest.json`，但目录内**不存在**（未执行或未留档）；本节据 gen_task / skin_fix / calls / 脚本重建 | 目录清点 |

### 2.2 s14

| 项 | 内容 | 出处 |
|---|---|---|
| 路线定性 | 部件平涂路线，2026-12-27 21:29 用户终裁**整体废弃**（"部件平涂管线（v41–v46…）用户目视'越改越糟糕'，质量远逊原厂 PBR 贴图"） | `s14/SUPERSEDED.md` |
| albedo 来源 | **手工重建**：每个独立几何部件直接在自己 UV 上平涂（只有无几何的表面纹样才用投影）；十色板 `PAL`（hair E3E4EA / skin FEF6ED / coat 1F2331 …）；三角形光栅化填平色 → 存 `s14_albedo.png` → 挂到材质（metallic 0 / roughness 0.85） | `s14_albedo_rebuild.py:1-7,13-14,166-167,171-176` |
| 后处理 | 背景 EDT 最近岛色填充（`s14_albedo_fix.py:1-6`）+ <400 texel 暗簇 inpaint（`s14_albedo_fix2.py:1-4`）——都是**填洞**，不是去光照 | 同左 |
| 内容底稿 | "p10v5 PBR atlas 金绲/徽章/纽扣/眼位置**投影采样取位置形状**，**palette 平色化去烘焙光影**"——底稿带烘焙光影，交付前被色板归一**显式去掉** | `s14_gate4_report.md:114` |
| 交付件实读 | `p01.blend` / `p01.glb` 内嵌 baseColor = 图像 `s14_albedo` 2048²，sha256 `fb1eaf6740bc7919…` = 磁盘 `s14_albedo_prefix.png`（**修复前黑底版**）；材质 `p01_albedo`：`Image Texture → Base Color` **直连**，无任何着色节点 | `s18-trace/material_dump.json`、`metrics_glb.json`、`blend_albedo_scan.json` |
| delight / 色板归一 | delight **不需要也没有**（平涂是画出来的）；色板归一 **有，且是核心步骤** | 见上 |
| 记录缺口 | ① 磁盘 final `s14_albedo.png`（195,098 B，已填背景）与交付件内嵌（黑底 prefix）**不一致**——fix 脚本只改 PNG、未回写 blend/glb；② `manifest.json` 记 `base_color_texture "s14_albedo.png (1024x1024)"`，实际磁盘与内嵌均 2048² | `s14_albedo_fix.py`（全文无 save blend）；`s14/manifest.json : material` |

## 3. 三方对比表（核心交付）

| 环节 | s18-p01r2 | s20-p01r3 | s14 |
|---|---|---|---|
| 贴图来源 | Tripo H3.1 **原厂生成**（`Color.jpg` 2048²） | 同左 | **手工平涂色板重建**（`s14_albedo_rebuild.py`） |
| 生成端点 | 百炼 `3d-generation` multi-image-to-3d（45 cr） | 同左（45 cr） | 无（本地 Blender 脚本，零 API） |
| 输入视图 | 手绘**平涂**三视图裁切（R2v3-wide 过审件） | `image-to-multiview` 合成四视，源 = **强光照**渲染图 R2frontT2 | 几何部件 UV + 十色板（底稿取自带光 PBR atlas 的**位置形状**） |
| 视图合成中间步 | **无** | **有**（image-to-multiview，K-60 实测该段自身 +1.96 std） | 无 |
| delight / 去光照 | **无** | **无** | 不需要（用平色化替代） |
| 色板归一 | 无 | 无 | **有（palette 平色化去烘焙光影）** |
| 分辨率 | 2048²（albedo/normal/m/r 全套） | 2048² | 2048²（manifest 记 1024² 系笔误/过期） |
| 后处理 | 仅皮肤 metallic/roughness 修 | 同左 | 背景 EDT 填充 + 暗簇 inpaint |
| 光照入 basecolor 的机制 | 输入平 → **无光可继承**（纹理段只继承不放大） | 输入带强光 → multiview 烤一次 + 纹理段再继承 | **无**（重建即平涂；底稿光影被显式去除） |
| 交付 basecolor 实测（无灯渲染 soft_grad 四视均值） | 0.396 | **0.556（最重）** | **0.074（最平）** |

### 根因结论：为什么 s18 没进光照、s20 进了、s14 是平的

1. **Tripo H3.1 的纹理生成不做逆渲染去照**——K-60 同日受控实验（同参数、写死口径）证明：
   纹理段**只继承不放大**（`S2 multiview-front std 7.76 → S3 albedo-front 7.47`，−0.29），
   且"emission 无灯渲染仍看起来有打光 = 贴图本身含光"（k60 文档 §2 机制证据 1）。
2. **s18 的输入本来是平的**：手绘平涂三视图里没有光照信息，纹理生成"无光可抄"→ 近平涂。
   s18 全链没有任何 delight / 色板步骤（§1 第 12 行），**平是输入给的，不是流程做的**。
3. **s20 的输入链带两道光照**：R2frontT2 是强光照渲染（K-60 实测输入亮带 std 16.02）
   → `image-to-multiview` 合成四视时把明暗重新引入（K-60 实测该段 +1.96；即使先把输入压平到 5.80 也会被抬回 7.76）
   → H3.1 纹理段照单全收（−0.29 ≈ 维持）。**差异点被定位在"输入链是否带光"，而非纹理模型或参数。**
4. **s14 根本不在同一条技术路线上**：basecolor 是画出来的平色，光照在重建时被显式去除，
   因而反而最平——这与用户前提相反（见 §5 缺口 1）。

## 4. 量化旁证（只读计算；产物在 `build-nprcheck/s18-trace/`）

### 4.1 主口径：无灯（emission）渲染 + 材质区探针

方法（抄 K-60 §1 写死口径）：`render_albedo_views.py` → Blender 4.5 headless、EEVEE、
emission 材质接各模型自身 baseColor、正交四向、1024²、Standard 视图变换、白底 →
`render/s{14,18,20}_{xp,xn,yp,yn}.png`；再用 `trace_regions.py` 同款区域探针
（`soft_grad` = 梯度落在 0.005–0.10 的像素占比，即"柔和明暗渐变"；`navy 区 / skin 区亮度 std` = 材料内部明暗起伏）。
**渲染器零光照：画面里任何明暗只能来自贴图本身。**

| 指标 | s14 | s18 | s20 |
|---|---|---|---|
| soft_grad（正面 xp） | 0.099 | 0.407 | 0.515 |
| **soft_grad（四视均值）** | **0.074** | 0.396 | **0.556** |
| **navy 区亮度 std（四视均值）** | **0.032** | 0.064 | **0.100** |
| skin 区亮度 std（有值视图均值） | **0.083** | 0.112 | 0.123 |

目检（`render/*_xp.png`）：**s14 = 纯色块零明暗；s18 = 近平涂、仅轻微笔触级深浅；s20 = 外套/裙摆明显高光带 + 阴影渐变、靴面高光**。
→ 与用户"s18 最接近平涂、s20 光照进 basecolor"的判定一致；s14 比 s18 更平。

### 4.2 输入视图同探针（证明"光是输入带进来的"）

| 指标（前景 mask 内） | s18 三视均值 | s20 四视均值 | 差 |
|---|---|---|---|
| navy 区亮度 std | 0.066 | 0.101 | **+53%** |
| soft_grad 占比 | 0.445 | 0.528 | +19% |
| skin 区亮度 std | 0.124 | 0.135 | +9% |

目检佐证：`s18-p01r2/refs/r2v3d1_front.png`（赛璐璐平涂，外套纯色无高光）
vs `s20-p01r3/refs/front.png`（外套强高光、皮肤阴影、头发光泽）。

### 4.3 贴图图集同探针（1024² 全图；**次要证据，口径有混淆，仅看排序**）

| 指标 | s18 `Color.jpg` | s20 `Color.jpg` | s14 final | s14 prefix（交付件内嵌） |
|---|---|---|---|---|
| soft_grad | 0.475 | **0.566** | 0.231 | 0.259 |
| navy 区亮度 std | 0.092 | **0.122** | 0.056 | 0.054 |
| skin 区亮度 std | 0.126 | **0.152** | **0.036** | 0.078 |
| flat_frac（5×5 std<0.008） | 0.481 | 0.413 | **0.539** | 0.479 |

排序稳定 **s14（最平）< s18 < s20（光照最重）**。
口径注意（诚实披露）：图集空间指标受 UV 布局/岛边密度与"混料"混淆（已实测：平色马赛克因岛边密集，
soft_grad 可被抬高，例如 `s13/parts/v46_basecolor.png` 目检带明暗却 soft_grad 仅 0.19、
而平色马赛克 `s13/p01_s4_v1_basecolor.png` 反而 0.36），**故定序以 §4.1 无灯渲染为准**。

另：K-60 写死的 shirt-std 口径也交叉跑了一遍（`shirt_std.json`：s18 ref front 10.67 / s20 ref front 10.01），
出现反向读数——原因是该口径 `min>200` 阈值会把被光照压暗的像素剔出样本（K-60 §4.3 自己披露过"亮带下移"漂移），
跨画风样本上偏置方向反转，**不用于本报告定序**，数据留档备查。

### 4.4 交付件与磁盘不一致（s14 专项）

- 交付件内嵌 `s14_albedo` = sha `fb1eaf6740bc7919…` = `s14_albedo_prefix.png`（2048²，**黑底未填**）
- 磁盘 final `s14_albedo.png`（195,098 B，已填背景）= sha `3e8ac2fe2066fb64…`
- 原因：`s14_albedo_fix.py` 只写 PNG、未回写 blend；glb 导出沿用旧内嵌
- 后果：交付件在 UV 岛边缘采到黑底 → 模型上呈黑缝/脏边（`render/s14_xp.png` 颈部、发缘可见黑点）

## 5. 缺口与矛盾（总原则 9：照实报，不猜）

1. **用户前提"s14 光照进入 basecolor"未在 `s14/` 复现（最大缺口）**。已穷尽核查：
   - 磁盘全部 albedo 类产物（`s14_albedo.png` / `_prefix` / `_pre_eye` / `v46_albedo` / `s14_facedecal`）
     soft_grad 0.035–0.26、skin 亮度 std 0.036–0.084，均平色；
   - `s14/` 内 **14 个 .blend 的全部内嵌图像逐一解码探针**（`blend_albedo_scan.json` + `s14_all_blend_images.json`）：
     baseColor 类只有平色版 `s14_albedo`（`fb1eaf…`）与 `v46_albedo`（`f2663a…`），无一为带光照的原厂图集；
   - `p01.blend` / `p01.glb` 材质实读：baseColor 直连平色图，无着色节点。
   **可能的观察来源（请用户指认具体文件，本席可同口径复测）：**
   - **(a) s14 谱系"重建前的原厂 basecolor 一代"**：`build-nprcheck/s13/parts/v46_basecolor.png`
     （2048²，目检：裙摆/皮肤/外套均有明显明暗渐变——带光照的原厂贴图），以及
     `s14_tex_pre_weightfix.blend` 中同名数据块 `s14_basecolor`（`packed=False`、filepath 空、**数据已丢失**）。
     用户原话用词是"basecolor"，若看的是这一代（平色重建之前），观察成立；
   - **(b) 交付件黑底 prefix 的黑缝**被读作阴影（§4.4）；
   - **(c) s14 的 NPR/光照渲染图**（`s14_npr_*`、`s14_w*` 系列）——光照来自渲染器而非贴图。
2. `s20-p01r3/manifest.json` 缺失（`s20_manifest.py:113` 未产出）→ s20 章节据其余证据重建。
3. `s14/manifest.json` 记 `base_color_texture "s14_albedo.png (1024x1024)"`，实际磁盘与内嵌均 2048²。
4. 未做跨代像素级配准（三代 UV 布局与几何均不同），定量以"无灯渲染 + 材区域统计"为准，
   **不宣称同部件逐像素对比**。

## 6. 对现流程（flatpipe 平涂链）的启示——仅供用户裁，本席不实施

1. **平输入 > 去光照**：s18 的近平贴图是"输入平涂三视图"的免费结果，不是 delight 的功劳。
   若将来任何环节再用 Tripo/3D 生成贴图：喂平涂三视图即可近似免光照；
   **不要把 3D 渲染图直接喂 image-to-multiview**（K-60 实测该段自身 +1.96 std，是链上最脏的一段）。
2. **AI delight 已两试两败，别再当默认项**：K-60 S1 三试 std 7.06 / 8.39 / 7.98 均败绝对门（≤6）；
   `docs/architecture/ai-character-workflow-plan.md:711-757` 记 v35.2/v37 delight 洗掉眼睛与蝴蝶结、
   S-v1.0-delight 洗花五官。真要"零光照贴图"，唯一实证有效的是 s14 式**色板平色化重建**
   （按部件把带光贴图重画成平色），但该路线整体已被用户否掉（SUPERSEDED），只作方法储备。
3. **本报告的"无灯渲染 + soft_grad/navy_std 探针"可直接当贴图平坦性验收检查器**（纯只读、零成本）：
   将来若产线引入任何外部位图（含手绘/生成贴图），跑一遍 `render_albedo_views.py` + `trace_regions.py`
   即得与本表同口径的平坦性读数，替代"目视觉得有光"的主观判断。

## 7. 产物与 MANIFEST

- 目录：`build-nprcheck/s18-trace/`，**45 文件 / 24,871,818 B**（`build*/` 被 `.gitignore:34` 忽略 → 留盘不入树，K-60 同例）
- **`MANIFEST.json` sha256 = `b280ce983160f41d7f29bd0b33b8db8c9814421cf7cc0da78cc642b600e398b5`**
  （逐文件 sha256 在内；MANIFEST 自身哈希以回报消息为准）
- 脚本：`trace_albedo.py`（图集/输入全局探针）、`trace_regions.py`（材质区探针）、`trace_glb.py`（glb 内嵌图提取与指标）、
  `scan_blends.py`（全部 .blend 内嵌贴图扫描）、`dump_materials.py` / `dump_all_images_s14.py`（Blender headless 只读实读）、
  `render_albedo_views.py`（无灯渲染）
- 数据：`metrics.json`、`metrics_glb.json`、`metrics_regions.json`、`render_region_metrics.json`、
  `blend_albedo_scan.json`、`material_dump.json`、`s14_all_blend_images.json`、`shirt_std.json`
- 图：`render/s{14,18,20}_{xp,xn,yp,yn}.png`（无灯渲染，目检用）；`extracted/s18_blob00.jpg`、`extracted/s20_blob00.jpg`（原厂 `Color.jpg` 实体）
- 源目录零改动：三个源目录未写入任何文件；Blender headless 未保存任何源 .blend

—— K-58 后续只读追溯，回报父席 3662dbb2（kind=report）。
