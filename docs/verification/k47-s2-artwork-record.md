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

### 1bis. 闸口 2 裁决与 T-pose 返工（司需 seq815，用户 2026-12-26 20:24）

`k47:art-approve` = **接受 + 条件项：三视必须严格 T-pose**。执行结果：

- 原三视（自然站姿，`fe8304f6…c360`）与首版“T-pose 尝试”（视觉复核=实为 A-pose，
  request_id `d181a7d7…4fadf`）均按裁决移入 `out/char/p01/rejected/` 存档。
- **T-pose 终版**：`p01-turnaround-tpose2-0.png`
  （SHA-256 `f2b0eaf14ab90276f27b6a8ed259b76b026f31183a41bc4ecf26f172e2403ca6`；
  通道=百炼 PAYG 同步 `qwen-image-2.0-pro`，request_id `03683532-34e0-9b9e-be54-21ca370b892c`，
  record json 同名）。视觉复核：双臂水平 90°、三视齐全、身高对齐、背景干净；
  手部为简化尖状无指详但无畸形（与已备案的“手指僵→S3 拓扑重铸消解”同一处置）。
- 其余全项接受：四表情板+3/4 通过；`p01-palette.json` 批准为准；风格卡结构锁+
  模板骨架通过；袖口交接按执行方案入 S3 检查项。瞳色轻漂移→S6 回归校色；
  band 乘数 S6 定值后不改基准。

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

## 4. CI 与闸口状态（已回填 2026-12-26 21:2x）

- 分支 auto-cancel-pending 生效：旧 4 条 pipeline 被 push 取代；验证门=tip
  **`f92b4562`**：pipeline `fc33eec1-5f8f-4bb7-b57e-bfa12e21c5ac`，
  workflow `build-and-test` 17/17 succeeded（Windows/Linux/macOS 全绿，
  21:18 +08 结束）。
- 闸口 2 已闭环（§1bis）；S3 建模进行中（worker 迭代 v3，产物暂存
  build-nprcheck/s3/，批准后才入树）。

## 5. 人审材料（gate 2）

窗机路径：批准集已冻结入树 `Asset/Characters/p01/turnaround/`（T-pose 三视、
3/4+表情板、palette.json）；退档件（AI color key r1/r2/r3、非 T-pose 两版、
未选概念 B/C）统一在 `out/char/p01/rejected/`。
建议：接受三视+表情板（预检达标）、colour-key 以 §2 确定性色板为准（AI 版退档），
注意三点：①三视手指略僵（建模期以拓扑重铸消解）②表情板瞳色与基准 `#6582A4` 的
轻微漂移③色板表若批准，后续 NPR band 乘数在 S6 回归时不再改基准色值。
