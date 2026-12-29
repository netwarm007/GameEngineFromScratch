# K-47 平涂转换配方与色准 root-cause 实验记录（2026-12-29）

- 触发：段2 输入（Tripo run3 四视）带高光非平涂（lum 方差 37-48%），用户令试验"生图 AI 把涂色改为平涂，以原画色指定为标准"。
- **终态：四视全部用户目视过审**（front/back/left/right），配方定型入 playbook §0bis。
- 产物与 record：`out/char/p01/refs/`（内部件不入库），各带 `-record-*.json`（request_id/prompt/size/usage 全）。
- 花费：r2flat ¥3.00（6张）+ r2flatconvert ¥2.50（5张）+ r2flatconvert2 ¥2.50（5张）+ r2frontstab ¥0.50（1张）+ r2backstab/r2sides ≤¥3（余量内），均 batch 台账在 `ledger/usage-3662dbb2.jsonl`。
- actual_models 逐批入台账：qwen-image-2.0-pro / pool=bailian-payg-script 或 bailian-mcp，drift=无。

## 1. 配方（定型，四视验证通过）

- **双参考 i2i**：图1=人物视图（run3 对应视图），图2=官方色指定色卡 `Asset/Characters/p01/concept/p01-colorkey-swatches.png`（纯色块+hex 标签，无人物——已验）。
- **prompt v1 风格**：十件 hex 色表（hair #E3E4EA / eye #6582A4 / coat #1F2331 / gold #C4AB82 / shirt #FCFDFC / ribbon #40506C / skirt #D2BAB7 / boots #101216 / skin #FEF6ED / bg #B5B2B3）+「改色不改形」逐像素同构图硬约束（位移 0-2px）+ 背景纯色 + 中性 negative（**不含**反泄漏词——见 §3）。
- **色卡位置固定句（尾部一字不差）**：「把第二张色卡原样放置在画面左下角或右下角的空白背景区域内，完整显示，绝不遮挡人物的任何部分。」
- 通道：百炼同步 PAYG `qwen-image-2.0-pro`，size=1024*1024，每视一张。
- 预检五项：①色准=袖管区主色桶+lum ②色卡零遮挡（与人物掩影交叠=0）③平涂 lum_std ④构图位移 vs 源件 ⑤背景互一致。

## 2. 实验链与关键数值

| 轮次 | 变量 | 色卡泄漏 | 外套色准 | 结论 |
|---|---|---|---|---|
| v1（front, 1153） | 基线 | ✗ 色条横贯底带、靴踩色条 | ✓ 主桶 #202020/lum≈36-50 贴目标 | 色准好但泄漏压人 |
| v2（四视, 1154-1156） | +8 反泄漏负向词 | ✓ 无 | ✗ 灰/金边丢/裙白 | 负向词伤色准（跷跷板） |
| v1ab（四视, 1244-1246） | +1 正向反泄漏句、neg=v1 | ✓ 无（leak=0px） | left/right navy 但偏、front 灰（连衣裙效应）、back #204040 偏浅 | 正向句除泄漏但 front 构图重排（IoU 0.383） |
| r2frontstab（1325） | v1+色卡放角句 | ✓ 左下角零遮挡 | 主桶 #204040/lum54.3（族内一档漂移）平涂 std1.8% | **角落放置=最优单变量**；色漂移带实测 |
| r2backstab / r2sides | 同配方四视 | ✓（left 色卡画坏=非关心项） | 用户目视：**四视全过** | **配方定型** |

- 色卡参考本体：`p01-colorkey-swatches.png` 十色块+hex，**无人物**（排除"色卡含正面人物→front 好"假设；front-v1ab 同参考失败亦证无决定性影响）。
- 色准可复现带：主桶 #202020↔#204040，lum 36-54（目标 #1F2331/lum35）；同 prompt 族两发差一档=**假设②"着色色漂移"证实**（幅度小、族内）。
- 假设①"AI 无法识别衣物边界"未直接探针测（front-v1ab 构图重排+整体变灰是其疑似表现：重画而非重上色）。

## 3. 量法教训（本线三次错误的修正）

1. **禁最近簇法**：先找最接近目标色的簇再算差=假绿（曾报 left=2.0 实则48%灰青）。正确=**袖管区主色桶占比+lum**（袖管=水平臂中段实心布料，不沾背景）。
2. **取样区必须锚定躯干/袖管**：按臂展 bbox 切条带会落进臂下背景（曾把好件 back 算成 99% 灰）。
3. **转述"可用"前必须自己看图**：本线曾因只转 worker 数字未目视，误报 left/right 可用，被用户逐张推翻。验收动作在人。

## 4. 关联

- 输入件产线：Tripo image-to-multiview（run3 四视，站姿对照实验见 p01r3 报告与台账 batch r2tripo）。
- 下游：本配方四视过审件待用户指令接产线（段2 上游）；`docs/architecture/k47-character-modeling-playbook.md` §0bis「平涂转换配方」条为流程入口。

——窗机执行席 3662dbb2，2026-12-29
