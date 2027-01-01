# K-47 anime-default · p01 style card（结构锁 + 外观可调）

- 卡片版本：r1；日期 2026-12-26；执行机：窗机（小窗）。
- 依据：`ai-character-workflow-plan.md` §1.1（style card 契约）、§1.2（原画集 +
  人工校正）、§3.3（NPR ramp 带色来自批准的 colour key），并复用 K-41
  `k41-appearance-brief.md` 的“结构锁 / 外观可调”切分与
  `city-building-exterior/style-card.md` 的卡片形态。
- 概念批准：`k47:concept-approve` 已通过（用户圈定 A，无修改；见
  `docs/verification/k47-s1-p01-concept-record.md` §4bis）。
- **本卡随 S2 原画集提交 `k47:art-approve` 人审；批准前结构块冻结、外观块可评审微调。**

## 0. 单一事实来源 / 哈希

| 工件 | 路径 | SHA-256 | 通道 |
| --- | --- | --- | --- |
| 概念定稿 A | `Asset/Characters/p01/concept/p01-concept-A.png` | `2c5b1cc9de67b610fb7f9a8b3c0e4333c51c4638cb626a7a2f436f7b6eea4b52` | 百炼 PAYG API / wan2.2-t2i-flash（见 record json） |
| 确定性色板表 | `Asset/Characters/p01/concept/p01-colorkey-swatches.png` | 本 commit 内 | 代码从 A 采样生成（`build-nprcheck/palette_np.py`），非 AI 生成 |

原画集候选在 `out/char/p01/artworks/`（`k47:art-approve` 通过后再冻结入
`Asset/Characters/p01/turnaround/`）；AI 生成的 character color key 面板因手部
畸变退回（见 §5），改由确定性色板表承担 colour-key 角色。

## 1. 结构锁（LOCKED — 不得因外观改动漂移）

- **物种 / 体型**：日系二次元 humanoid 少女；单套服装（学院外套）。
- **头身比**：约 6.2–6.6 头身（概念 A 实测站立全身约 6.4 头身）；眼位约在头高
  下 1/3，符合方案 §1.1 anime 比例。锁定区间 [6.0, 6.8]。
- **剪影层级（silhouette beats，S3 建模硬约束）**：
  1. 齐颈银白波波头（bob）+ 齐刘海，发顶高光块；发尾在肩线以上——**无长发、
     无麻花辫**（B 方向已否决，降低拓扑成本）。
  2. 深藏青长外套（及膝），立领 + 前襟开合；金饰边沿领口/前襟/袖口/下摆、胸章/袖章金徽（2027-01-01 用户批补录，识图可见）。
  3. 内搭白衬衫 + 深色领结（领口 V 区）。
  4. 浅灰百褶裙（膝上），A 字展开。
  5. 深色短靴（踝上）。
- **服装部件拓扑（决定 mesh 分件与 UV）**：外套为独立部件（含袖）；衬衫/领结
  为内层部件；裙为独立部件；靴为独立部件；深色短袜 sock（独立部件，12-29 产线已裁，2027-01-01 用户批补录）。
  - **袖口白内衬与黑外套交接**（人审 A 方向附带项）：内衬须建为独立部件、
    有明确拓扑边界与独立 UV 岛，接缝布置在袖口暗面；**禁止用贴图糊边掩盖
    结构**（见 S1 记录 §4bis）。
- **face 部件**：pilot 期表情走贴图（eye/brow set），无 blendshape（K-38 morph
  延后，方案 §1.5）。
- **对称面**：躯干、外套、裙以 X=0 镜像对称；发刘海/领结可含小幅非对称细节。

## 2. 外观可调（TUNABLE — 外观段可评审改，不得动 §1）

### 2.1 调色板（sRGB，代码从概念 A 逐部件采样，非肉眼估值）

| 角色 | 基准色 | 表面 |
| --- | --- | --- |
| 头发 hair | `#E3E4EA` | 银白，微量冷偏移 |
| 瞳 eye | `#6582A4` | 冰蓝 |
| 外套 coat | `#1F2331` | 深藏青 |
| 金饰边 gold_trim | `#C4AB82` | 哑金 |
| 衬衫 shirt | `#FCFDFC` | 白 |
| 领结 ribbon | `#40506C` | 蓝 |
| 裙 skirt | `#BAB7B7` | 中性灰（2026-12-30 用户裁：concept A 权威，原 `#D2BAB7` 偏粉废） |
| 靴 boot | `#101216` | 近黑 |
| 肤 skin | `#F2E3D4` | 浅暖（原 `#FEF6ED` 2026-12-29 产线裁废，与脸亮部 dE≈88；2027-01-01 用户批同步本卡） |
| 背景 background | `#B5B2B3` | 中灰 |

原始 json：`out/char/p01/palette.json`；批准版本随原画集入
`Asset/Characters/p01/turnaround/palette.json`。

### 2.2 NPR 三阶色带映射（方案 §3.3：shadow/base/highlight）

band 色由 base + 固定 shadowTint 派生（`npr.frag.hlsl` 现用占位
`shadowTint=(0.70,0.74,0.88)`、base→×1、highlight→×1.12）：

| 部件 | base | shadow（派生） | highlight（派生） |
| --- | --- | --- | --- |
| coat | `#1F2331` | ×tint ≈ `#16171F` | ×1.12 ≈ `#232838` |
| hair | `#E3E4EA` | ×tint ≈ `#9E9FAD` | ×1.12 ≈ `#F5F6F5`（clamp） |
| skirt | `#BAB7B7` | ×tint ≈ `#8287A1` | ×1.12 ≈ `#D1CDCD` |
| shirt | `#FCFDFC` | ×tint ≈ `#BCC2DE` | ×1.12（clamp 白） |
| boot | `#101216` | ×tint ≈ `#0B0D13` | ×1.12 ≈ `#121419` |
| gold | `#C4AB82` | ×tint ≈ `#887F93` | ×1.12 ≈ `#D9BC92` |

S6 落地：把上表写入 `NPRConstants(b14)`（band 权重、shadowTint、ramp count），
当前 shader 用常量占位；带边界的 `softEdge=0.05` 保留可调。band 具体乘数在 S6
按批准原画回归调，不改本卡基准色值。

## 3. 与原画集的一致性验收项（供 `k47:art-approve`）

- 三视（正/侧/背）发型分块、外套长度、金饰边位置、裙摆层数与 A 一致；
- 面部四表情与 3/4 立绘瞳色 = `#6582A4`（AI 面板瞳色略漂移，以 §2.1 基准为准）；
- 色板对应：以 §2.1 表为准（代码采样，无 AI color-key 面板的手部/文字乱码缺陷）。

## 4. 与原画集的接口

- `Asset/Characters/p01/turnaround/` 待批准成员：
  `p01-turnaround-0.png`、`p01-face-34-0.png`、`palette.json`
  （AI `p01-colorkey-*.png` 不入树，见 §5）。
- 转三视图原画可用度：A 边缘干净（S1 视觉自查），三视面板背景为中性浅灰，可抠。

## 5. 已知不足（诚实记录，转 roadmap follow-up）

- AI 角色 color key 面板三次尝试（r1/r2/r3）均手部/标签缺陷（qwen-image-2.0-pro
  对手部平涂剪影不稳）→ pilot 期 colour key 由确定性色板表承担，AI 面板仅存档
  于 `out/char/p01/rejected/`。若后续要 AI 绘制的平涂全身色块图，需人工绘制或
  待更强的图生图权重（§6.2 行 16 通道不变）。
- 本卡 band 乘数为 S1 占位常量口径，S6 编译回归前不视为最终值。
