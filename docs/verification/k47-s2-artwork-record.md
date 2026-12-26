# K-47 S2 段记录：p01 原画集 + 风格卡 + 模板骨架（等待 `k47:art-approve`）

- 分支：`agents/k47-ai-character-s1`（概念闸口 A 已由人审放行，见 S1 记录 §4bis）。
- 状态：S2 工件齐备，**停在 `k47:art-approve` 人审闸口（方案 §2 闸口 2）**；
  p01 网格建模不先于原画批准开工。
- 日期：2026-12-26。执行机：窗机。通道/模型/参数全登记于各 record json。

## 1. 原画集（turnaround 面板，百炼 PAYG 同步 API `qwen-image-2.0-pro`，参考图=概念 A）

| 面板 | 文件（out/char/p01/artworks/） | SHA-256 | request_id |
| --- | --- | --- | --- |
| 三视图（正/侧/背） | `p01-turnaround-0.png` | `fe8304f6…c360` | `d64a29ab…d225` |
| 3/4 + 四表情 | `p01-face-34-0.png` | `bccd7768…d079` | `90688ffe…6cf5` |
| AI color key r1/r2/r3 | `p01-colorkey*.png` | `c9bda148…7782` / `539edd32…26ae` / `08d06aa4…cad1` | （记录 json 内） |

视觉预检（qianwen-vision `qwen4-max`，全文 `out/char/p01/artworks/art-triage.json`、
`colorkey-r2/r3-triage.json`）：三视齐全、身高对齐、镜像逻辑自洽（面板徽章方位
一致）；表情板达标；**AI color key 三版均手部畸变/标签乱码 → 退回**，colour-key
交付改由确定性色板表承担（§2）。水印按合规要求保留未去除（标识义务注记见 S1 记录
§4.2-4）。

## 2. 确定性色板（入树，批准前为草案）

- `Asset/Characters/p01/concept/p01-colorkey-swatches.png`
  （sha `976fc779…cbf2`）：GDI+/numpy 从概念 A 逐部件采样生成
  （脚本 `build-nprcheck/palette_np.py`，取样框来自 vision 定位）；
  数值：hair `#E3E4EA` / eye `#6582A4` / coat `#1F2331` / gold `#C4AB82` /
  shirt `#FCFDFC` / ribbon `#40506C` / skirt `#D2BAB7` / boot `#101216` /
  skin `#FEF6ED` / bg `#B5B2B3`；同值入 `p01-palette.json`。
- 风格卡：`Asset/Characters/_style/anime-default/p01-style-card.md`
  （结构锁：6.2–6.6 头身、bob 无长发、外套/内衬/裙/靴分件、**袖口内衬独立部件**
  人审附带项；外观可调：色板 + NPR 三阶色带映射表）。

## 3. 模板骨架（Blender 实作线起步件，不依赖原画批准）

- `Asset/Characters/_template/humanoid-rig.blend`
  （sha `ff1bdc82…82a4`）：Blender 4.5.10 无头脚本生成，21 骨 VRM 命名核心集
  （Hips…ToeBase，T-pose，~1.65m），预算 ≤60 骨。
- `Asset/Characters/_template/rig-map.json`：VRM 1.0 humanBone 名映射 + 蒙皮预算
  （≤4 influences、Σw=1@1e-4、对称 1e-3）；运行时载体=GLB 节点名（方案 §1.4）。
- p01 实例 rig/mesh/skin（S3）在 `k47:art-approve` 之后开工，闸口 3/4/5 不变。

## 4. CI 与闸口状态

- S1 记录（含本段引用）所在 revision 链：526df6d3 → 3fdaae33 → d27e70de → 本 commit。
  pipeline `bf2eed2e…`（3fdaae33）状态以回填为准；本 commit 推送另触发新 pipeline。
- 待办衔接：`k47:art-approve` 人审通过 → 冻结三面板入 `Asset/Characters/p01/turnaround/`
  → S3 建模（mesh-approve）→ rig/skin 实例（gate 4/5）。

## 5. 人审材料（gate 2）

窗机路径：`D:\GameEngineFromScratch.worktrees\k47-ai-character\out\char\p01\artworks\`。
建议：接受三视+表情板（预检达标）、colour-key 以 §2 确定性色板为准（AI 版退档），
注意三点：①三视手指略僵（建模期以拓扑重铸消解）②表情板瞳色与基准 `#6582A4` 的
轻微漂移③色板表若批准，后续 NPR band 乘数在 S6 回归时不再改基准色值。
