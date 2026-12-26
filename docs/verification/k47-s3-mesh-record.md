# K-47 S3 段记录：p01 网格建模（等待 `k47:mesh-approve`）

- 分支 `agents/k47-ai-character-s1`；执行机：窗机（Blender 4.5.10 无头）。
- 状态：p01 网格 v6 候选，数值门全绿 + 视觉终判 `approve_with_notes`；
  **停在 `k47:mesh-approve`（方案 §2 闸口 3）**。产物暂存 `build-nprcheck/s3/`
  （gitignore），批准后才冻结入 `Asset/Characters/p01/`。
- 日期：2026-12-26。

## 1. 产物与哈希（SHA-256）

| 文件 | SHA-256 |
| --- | --- |
| `p01.blend` | `9b756edfd5319a964b40899ff1ceeaf5af6837a0bf04aeacd585801631608a89` |
| `p01.glb` | `7fb3be4723a9debf06c06aa7fc90eb45a069ed9b50d588b97356e05c79327ef5` |
| `p01_mesh.py` | `6df9bee4d12e8b5eb80e2e2de2a3cc20a77b3a5bbc2cbd5b46697ab76eb22c47` |
| `p01_preview_front.png` | `b77d15050097b422246b29bedf591ec56f364ada0203e653f167785df65eddcf` |
| `p01_preview_side.png` | `82ab89fb576ab4935aca7ff645ee52f733a4cef26763e431944ecb2d7c1a25bb` |
| `p01_preview_back.png` | `c167423d1351c2c64ddceabaf7b2aa74920ba5e9a7b0db09ab5371b82b30c8c3` |

## 2. 数值硬门（§2.2 stage 4 + §1.6 导出契约）

| 项 | 值 | 门 | 结果 |
| --- | --- | --- | --- |
| 三角面 | 24816 | ≤25000 | ✅ |
| 非流形边 | 0（逐对象全 0） | =0 | ✅ |
| 零权重顶点 | 0 | =0 | ✅ |
| 每顶点最大影响 | 4 | ≤4 | ✅ |
| 权重归一误差 | 4.47e-8 | ≤1e-4 | ✅ |
| 对称误差 | 1.19e-7 m | ≤1e-3 | ✅ |
| UV 重叠 | 0 对 / 面积 0 | 报告 | ✅ |
| GLB 属性 | POSITION/NORMAL/TANGENT/TEXCOORD_0/JOINTS_0/WEIGHTS_0 | 六件套 | ✅ |
| skin | 21 joints + inverseBindMatrices(float MAT4) | 契约 | ✅ |
| 权重格式 | VEC4 float | §1.6 | ✅ |
| blend/GLB 一致 | 15 网格 / 24816 面 | 一致 | ✅ |
| 自动权重补点 | 146 顶点（最近骨骼） | 待动作验收 | ⚠ 记 §4 |

## 3. 建模迭代与视觉闭环（闸口 3 前置自查）

worker 通用模型走「程序化 loft + 数值自查」陷入打地鼠（v1–v4 自报完成但视觉
反复不符）。**本席接手 v5–v6 定向修**，改分工：worker 改几何、本席跑 qianwen-vision
判词。关键根因与本席修复：

- **裙侧后扁平尖片**：v4 的 `add_loft_xy` 只展开 rx（0.378）而 ry 卡在 0.105 →
  侧背视成薄板。v5 令 ry 跟随 rx（圆形 A 字展开）。
- **靴底分离圆盘**：v4 sole 椭球 (0.061,0.127,0.020)@z=0.038 过扁过宽。v5 收为
  (0.056,0.112,0.030)@z=0.048 并入鞋筒。
- **靴筒悬空 gap**：v4 筒顶 z=0.308 低于腿 loft 起点 0.31。v5 `BOOT_TOP_RAISE_M`
  0.045→0.100（筒顶 z=0.363），包住腿。
- **刀褶真实感**：v5 用余弦波+平滑着色 → 判为波浪扇贝边。v6 改**三角波剖面**
  （`triangle_wave=asin(cos)` 偶对称形式，保证 X 镜像自洽）+ 末环交错裙摆落
  `pleat_hem_drop=0.030` + 硬边着色。径向幅 18.88mm、10 褶、A 字 60°。
  修 v6 首版三角波破坏对称（0.084m）→ 换偶对称式恢复 1.19e-7。

视觉终判（qianwen-vision `qwen4-max`，`build-nprcheck/s3/mesh-final-review.json`）：
`final_verdict=approve_with_notes`，`npr_three_band_fit=true`、
`parts_separation_ok=true`、silhouette 与三视一致（侧视下摆轻微前短后长 ~2–3%）。

## 4. 生产级 vs 块面近似（供人审按闸口 3 口径裁决）

**已达生产级**：T-pose 比例与三视一致性；外套/内衬/裙/靴四部件分件与层级；
NPR 三阶明暗基调；袖口白翻边与外套材质分离（本段硬约束达标）。

**仍属块面近似**（本席判定：pilot 低模 NPR 可接受，但如实标注，非自证通过）：
- 手部：连指块面，五指未分件；
- 头发：整体壳状，刘海分束靠色块，无发丝层；
- 面部：眼为外凸球体，眉弓/鼻梁无体积暗示；
- 裙褶：程序化均匀折纸，缺垂坠随机；
- 靴底：平面截断，无鞋底厚度/跟；
- 领结：扁平贴片，非立体绳结。

**建议人审关注**：①袖口金线背视是否全周覆盖；②靴底接地结构（影响 S5 碰撞/阴影）；
③146 补权重点的动作变形（留闸口 5 skin-approve 验）。

## 5. 决策与合规

- 用户 21:26 授权本席对「拆解粒度/局部参考」全权判断：**不做生产级全量拆解**
  （试点定位=单人端到端可复现，NPR 吃剪影与色块分层而非细节密度；部件级拆解已在
  风格卡结构锁完成）。你贴的第三方 Dragalia 参考档案仅作格式参考，**禁入生成/建模
  输入链**（第三方 IP + 水印，§6.3 K-46 红线）。
- 网格全程程序化 Python 生成（零外部资产、零新增现金、无第三方模型），符合 §6.4
  再分发口径；Y-up 转换刻意不加（留 S5 引擎侧标定，方案 §1.6 pending D3）。

## 6. CI 衔接

- 本 commit 为 S3 记录（docs-only，`[ci skip]`）；网格产物未入树，不触发编译类 CI。
- 批准入树后随下一源码 commit 走三平台 CI。
