# K-47 S6 准备评估 — 引擎内三渲二对版（2026-12-27 22:4x）

**状态**：准备评估（S6 正式实施候司需另立卡派工，seq856）。本文档摸清引擎侧现状、缺口、依赖与实施计划，供派工与用户预审。

## 1. 交付件接口（s15/p01.glb，已入仓 commit 6b64582e / tag k47-p01-s15）

- 七属性：POSITION/NORMAL/TANGENT/TEXCOORD_0/JOINTS_0/WEIGHTS_0/**COLOR_1**（线控顶点色，脸 1430 顶点 100% R=0）；
- **55 joints（VRM-1.0-55bones）** + inverseBindMatrices×55；
- idle 3s / walk 1s 两 animation；
- 三嵌 PBR：baseColor / normal / metallicRoughness；
- **Y-up**（glTF 标准，身高 Y/左右 X/前后 Z）；两跑严格字节 identical（SHA 0822e2a5）。

## 2. 引擎侧现状

| 组件 | 现状 | 缺口 |
|---|---|---|
| **NPR shader** `Asset/Shaders/HLSL/npr.vert.hlsl`/`npr.frag.hlsl` | S1 脚手架：cel 三 band（shadow/base/highlight，placeholder 常量 0.35/0.85）+ shadowTint + alpha cutout 0.5 + 无 tone map | **无 inverted-hull 描边**、**无 COLOR_1 消费**、**无 normal map 消费**、**无 NPRConstants buffer**（b14，需 MyRS1 root-signature + Vulkan descriptor-shift 跨后端扩展，§7.4 item4） |
| **NPR pipeline 注册** | D3d12RHI.cpp / OpenGLGraphicsManager.cpp / VulkanLoader.cpp 有 npr 引用 | 需确认 "NPR" pipeline state 完整注册 + 三后端编译（§7.4 item3 SPIRV-Cross Metal 插值语义未验） |
| **场景导入** `SceneManager::LoadScene` | **OGEX 文本格式**（m_Parser.Parse），Viewer CLI = 位置场景文件 + `-screenshot` | **无 GLB 直载**（K-38 design-only）→ p01.glb 需转 OGEX |
| **OGEX 导出** `scripts/OpenGex-Blender.py` | ExportSkin 存在（21 骨 skin 路径已验） | **55 骨 VRM + COLOR_1 + 三嵌 PBR + 动画**导出支持待验/扩展 |
| **GPU skinning** | **不存在**（§7.4 item6），CPU skinning（SceneSkinning.cpp，引擎在 vertex stage 前混合 bone palette） | 55 骨 CPU skinning 性能/正确性待验；blendshapes 不存在 |
| **构建环境** | worktree **子模块全未初始化**（git submodule status 全 `-` 前缀）；External/Windows/lib 仅 libpng+libcef.lib（缺依赖） | 需要完整构建环境（子模块 init + 依赖补齐）才能编译 Viewer |
| **截图验收** | `-screenshot` CLI（ViewerLogic.cpp:66）+ VulkanFrameLoopTest.cpp:331-355 PPM 校验 + ViewerLogicTest.cpp:202-214 | NPR smoke：capture 非空/正确尺寸/确定性 |

## 3. S6 验收基线（司需 seq856 入册）

- **COLOR_1 线控保留**（脸 R=0 干净）+ **inverted-hull 描边**；
- **原厂 PBR 作 baseColor 源，NPR shader 消费出赛璐璐**；
- 靴部伪影 defer-S6 引擎实测（Blender Freestyle 独有，**不在引擎复现即视为非缺陷**）；
- 引擎截图 vs Blender 预览 = linemap chamfer 同源验收（playbook §6）。

## 4. S6 实施任务分解（候派工）

### 4.1 资产转换（p01.glb → 引擎可载）
- [ ] OGEX 导出脚本扩展：55 骨 VRM skin + COLOR_1 顶点色 + 三嵌 PBR 贴图引用 + idle/walk 动画 → `.ogex`；
- [ ] 或评估 K-38 GLB 直载落地（若已实现则免转换）；
- [ ] Y-up→引擎坐标标定（§1.6，引擎 OGEX 坐标约定核对）；
- [ ] 贴图路径：baseColor/normal/metallicRoughness 落 Asset/Textures，OGEX 引用。

### 4.2 NPR shader 补全（核心源码工作）
- [ ] **inverted-hull 描边 pass**：法线外扩壳 + 背面剔除画轮廓，线宽由 COLOR_1.R 调制（脸 R=0 无线）；
- [ ] **COLOR_1 消费**：a2v 布局加 COLOR_1 属性（或复用现有顶点色槽），vert 传递 → frag/outline 消费；
- [ ] **normal map 消费**：frag 采样 normalMap + TANGENT 切线空间矩阵（注意 §7.4 item3 Metal 插值风险，fallback 复用 pbr_vert_output）；
- [ ] **NPRConstants buffer**（b14）：shadowTint/band 权重/rim 线宽/ramp 数，MyRS1 root-signature + Vulkan descriptor-shift（跨后端）；
- [ ] cel band 参数从 placeholder 改批准色键（palette.json）；
- [ ] 三后端编译（D3D12/OpenGL/Metal）+ SPIRV-Cross 验证。

### 4.3 构建与导入标定
- [ ] 子模块 init + External/Windows 依赖补齐（VS18+CMake+Ninja）；
- [ ] Viewer 构建（D3D12/OpenGL 本机可跑；Vulkan 本机 AMD 核显缺 surface/swapchain_maintenance1 必回退，见 washout 证据；Metal 无本机环境报 unknown）；
- [ ] p01.ogex 导入 + 55 骨 CPU skinning 验证 + idle/walk 播放；
- [ ] 相机标定（同机位同曝光对版 Blender s15_cameras.json）。

### 4.4 截图对版验收
- [ ] NPR 引擎截图三视+头特写（D3D12/OpenGL，Vulkan/Metal 按可跑性报 unknown）；
- [ ] vs Blender NPR 预览 linemap chamfer 同源验收；
- [ ] 靴伪影引擎实测（inverted-hull 是否复现 Freestyle 黑碎片，不复现=非缺陷）；
- [ ] 脸干净度（COLOR_1 R=0 引擎内是否真无线）；
- [ ] 确定性截图（非空/尺寸/像素）。

## 5. 风险与依赖

- **跨后端 shader 扩展**（NPRConstants b14 + MyRS1 + descriptor-shift）是 S6 最大技术风险，三后端未验；
- **55 骨 CPU skinning** 引擎无 GPU skinning，性能/正确性待验（VRM 手指骨多）；
- **OGEX 导出 55 骨+COLOR_1+动画**脚本需扩展（旧 21 骨路径已验）；
- **构建环境**子模块+依赖缺失，需先补齐；
- **Vulkan 本机回退**（AMD 核显），Metal 无环境——三平台验收需 CI（CircleCI）补全；
- **K-38 GLB 直载** design-only，若未落地则 OGEX 转换是必经路。

## 6. 派工建议

S6 是**源码工作**（Framework/RHI/shader），需 implementation-approval（§6 表）。建议司需另立卡，分两阶段：
- **S6a 资产转换+构建环境**（OGEX 导出扩展+子模块/依赖+Viewer 构建+导入标定）——风险较低，先行；
- **S6b NPR shader 补全+截图对版**（inverted-hull/COLOR_1/normal/NPRConstants+三后端+chamfer 验收）——核心技术风险，需跨后端验证。

视觉验收（引擎截图）先呈用户审再报司需核（用户 22:15 纪律）；非视觉账面/构建直接做。
