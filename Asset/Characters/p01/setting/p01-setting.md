# p01 设定元数据（追溯补录，SDF 输入契约首个载体）

> **追溯补录：识图 AI（qwen3.8-flash, token-plan, 1 次调用 7036 tokens）从既有产物反推，
> 风格卡为对照权威**（用户 2027-01-01 19:36 令；workflow-plan §1.1「先落仓设定→再出
> concept 图」的回溯补齐）。机器可读版：[`p01-setting.json`](p01-setting.json)。
> 冲突处置遵循总原则 9：识图 ≠ 权威时**报裁不采信**，CF-01..CF-06 全部 pending。

## 0. 权威与输入（sha 钉死）

| 角色 | 路径 | sha256(前16) |
| --- | --- | --- |
| 散文权威（结构锁） | `Asset/Characters/_style/anime-default/p01-style-card.md` | `ca4a33802da8d92f`（2027-01-01 CF-01 同步 + CF-05/06 追加后；含 12-30 skirt 裁） |
| 色板权威 | `Asset/Characters/p01/concept/p01-palette.json` | `d0055c0533ea2662` |
| 识图主参考 | `concept/p01-concept-A.png` | `2c5b1cc9de67b610` |
| 识图色卡 | `concept/p01-colorkey-swatches.png` | `fb5be9f324f2a4de` |
| 识图三视 | `turnaround/p01-turnaround.png` | `f2b0eaf14ab90276` |
| 识图脸部 | `turnaround/p01-face-34.png` | `bccd7768a29ea98c` |

风格卡工作树版=权威（2026-12-30 用户裁 skirt `#D2BAB7→#BAB7B7` 为合法改动）。

## 1. 结构锁条款 → 识图核对（逐条）

| # | 条款（风格卡 §1） | 识图核对 |
| --- | --- | --- |
| CL-01 | 日系二次元少女；单套学院外套 | ✓ 一致 |
| CL-02 | 6.2–6.6 头身（锁定 [6.0,6.8]） | 未量化 |
| CL-03 | 齐颈银白波波头+**齐刘海**；**发尾在肩线以上** | ⚠ 识图=ends at neck **touches** shoulder line；bangs=**center-parted wispy** → CF-02/CF-03 |
| CL-04 | 深藏青**及膝**长外套；金饰边沿领口/前襟/袖口/下摆 | ⚠ 识图=mid-thigh→just-above-knee；另见胸章/袖章金徽 → CF-04/CF-06 |
| CL-05 | 白衬衫+深色领结（领口 V 区） | ✓ 一致 |
| CL-06 | 浅灰百褶裙（膝上），A 字 | ✓ 一致（外套-裙相对长度识图自报不确定） |
| CL-07 | 深色短靴（踝上） | ✓ 一致（+折叠深色袜口） |
| CL-08 | 部件拓扑：外套/裙/靴独立，衬衫/领结内层 | ✓ 一致；识图另列 **sock 独立件** → CF-05 |
| CL-09 | 袖口白内衬独立部件、禁贴图糊边 | 识图未观察到（概念图袖口为金边） |
| CL-10 | face 走贴图表情，无 blendshape | ✓（face_3/4+四表情组图） |
| CL-11 | 躯干/外套/裙 X=0 镜像对称 | ⚠ 徽章左右观感略不对称（或透视），关联 CF-06 |

## 2. 色板识图交叉核对

9 族中 **8 族识图值与 `p01-palette.json` 逐字一致**（hair/eye/coat/gold_trim/shirt/ribbon/skirt/boot）；
**skin 不一致**：色卡图程序化采样（确定性）与识图均为 `#F2E3D4`，json 为 `#FEF6ED` → **CF-01（已解决：
2027-01-01 用户批，卡 §2.1 已同步 `#F2E3D4`；palette json 不动，sha 钉死采样件）**。

## 3. 冲突与缺口清单（2027-01-01 用户裁后状态）

| ID | 主题 | 权威说 | 识图/实测说 | 状态（2027-01-01 用户裁） |
| --- | --- | --- | --- | --- |
| CF-01 | skin 色值 | `#FEF6ED`（卡旧值 + 三份 palette.json） | `#F2E3D4`（色卡采样+识图） | **resolved**：卡 §2.1 已同步 `#F2E3D4`（12-29 产线裁废注记），json 不动 |
| CF-02 | 刘海 | 齐刘海 | center-parted wispy | **deferred-observation**：卡为准，识图读数仅观察记录（structure_rule 待用户下轮明确） |
| CF-03 | 发尾 | 肩线以上 | touches shoulder line | **deferred-observation**：卡为准，**T4 A1 锚照卡条款执行**；识图读数作对照 |
| CF-04 | 外套长 | 及膝 | mid-thigh→just-above-knee | **deferred-observation**：卡为准，识图读数仅观察记录 |
| CF-05 | sock 缺条目 | 卡部件表/色板均无 sock | 识图+mask 产线均有独立袜带 | **resolved**：卡 §1 部件拓扑追加 sock（12-29 产线已裁、01-01 用户批补录，既有文字零改动）；palette 仍无独立族 |
| CF-06 | 金徽章 | 金饰清单无徽章 | 胸章/袖章金徽+下摆纹样 | **resolved**：卡 §1 剪影2 金饰清单追加胸章/袖章金徽（01-01 用户批补录，识图可见）；色=gold `#C4AB82` 同族 |

非冲突记录：姿态差（立绘 vs T-pose 基准，用途不同）；外套开合 front 敞/back 似闭（待目视）；
coat `#1F2331` 与 boot `#101216` 邻近暗色分界靠明度（QC 颜色门参考）。

## 4. 位置先验（T4 引用源，语义描述）

| 类 | 纵向位置语义 | 条款 |
| --- | --- | --- |
| hair | 发顶在头顶部，发尾不越过肩线（锚 hy1 0.24HH） | CL-03 |
| face | 头颈带内（hy1 以上） | CL-02/CL-10 |
| ribbon | 领口 V 区，颏下至上胸 | CL-05 |
| coat | 肩线至膝（及膝），前襟开合 | CL-04 |
| skirt | 腰至膝上（waist 0.40 起、hem 0.62 带） | CL-06 |
| boots | 踝至小腿下段（ankle 0.85 实测锚） | CL-07 |
| legs(skin) | 裙摆以下、靴口以上裸腿（合法 skin 区） | CL-06+CL-07 |
| gold_trim | 沿领口/前襟/袖口/下摆线状分布，须 coat 邻接 | CL-04 |

## 5. 用量

qianwen-vision skill · `qwen3.8-flash` · token-plan（零现金）· 1 次调用 ·
prompt 4283 / completion 2753 / total 7036 tokens（image 3314）。
