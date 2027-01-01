# K-60 flatfront：平输入→Tripo 三段平坦性链路实验（2027-01-01）

> 卡 K-60，期限 D71。契约=司需批文 seq1291（经父席传达）：差分主判据 + 绝对辅助门；
> 口径写死 `fg=|px-bg|>12 → dist(fg)>10 → min>200 → 亮度std`（脚本 `build-nprcheck/flatfront-probe/measure.py`，
> 已三数复现父席口径：输入 16.02≈16、comp 5.66≈5.7、multiview 10.01≈10）。
> 大文件留在 `build-nprcheck/flatfront-probe/`，此处仅相对路径 + sha256。

## 0. 执行、预算与用量

| 项 | 读数 |
|---|---|
| 起跑前余额（09:29:22 +08:00） | 3000 积分 / ¥210.00 / frozen=0 |
| S2 完成后（09:31:07） | 2990 积分（−10，task credits_consumed=10） |
| S3 完成后（09:36:41 起账，终态回读） | **2945 积分**（−45，task credits_consumed=45） |
| 实耗合计 | **55 / 65 积分上限**，池积分、零现金 |
| 互借检查 | 未触 K-47 现金门、未触 K-58（¥40 帽）、未触 K-59（splat 卡），三线无互借 |
| 生成次数 | S2 一次成功、S3 一次成功，无重试 |

- S2 端点：`POST /v3/generation/image-to-multiview`（10 积分固定价；先例 R2tripo record 同端点）。
- S3 端点：`POST /v3/generation/multiview-to-model`，model=`v3.1-20260211`（H3.1）。
  **端点核对（零成本，扣费前）**：s20 记录里的 `multi-image-to-3d` 是 dashscope 网关的 3d_task_type
  字段名（PAYG 现金通道，与本卡零现金冲突），Tripo 原生端点列表无此端点（原生 image-to-model
  仅收单图 string 输入，文档已核）；原生 multiview-to-model 实存、view-key 收四视 file_token、
  v3.1 支持 s20 全参数（texture/pbr/texture_quality=standard/quad/smart_low_poly/face_limit=8000，
  smart_low_poly quad 面数域 500–10000 含 8000），计价 45 与 s20 实测吻合 → 同参数替代成立。
- S3 参数逐字照抄 `build-nprcheck/s20-p01r3/s20_gen_task.json`。

### 用量上报（actual_models）

```
actual_models = [
  { "model": "tripo-image-to-multiview", "pool": "tripo-native",
    "payment_mode": "pool积分", "endpoint": "POST /v3/generation/image-to-multiview",
    "task_id": "cbf946ab-2d5c-4124-a043-2dfe255eb01f", "credits": 10,
    "t_start": "2027-01-01T09:30:40+0800", "t_end": "2027-01-01T09:31:07+0800",
    "artifact": "build-nprcheck/flatfront-probe/mv-{front,left,back,right}.png" },
  { "model": "tripo-multiview-to-model-H3.1", "pool": "tripo-native",
    "payment_mode": "pool积分", "endpoint": "POST /v3/generation/multiview-to-model",
    "task_id": "897d5a02-9b3f-42e7-9335-a2241eb04ea8", "credits": 45,
    "t_start": "2027-01-01T09:35:24+0800", "t_end": "2027-01-01T09:36:41+0800",
    "artifact": "build-nprcheck/flatfront-probe/s3_model_url.fbx" }
]
```

ledger：会话中心台账（seat ledger，文件名含席位ID故不列）追加 2 行（card=K-60，
batch_id=flatfront，basis=actual，tripo_pool_before/after 字段齐全）；S1 段 AI 免费额度
3 行在前（card=K-47，¥0）。

---

## 1. 三段 std 表（写死口径，逐段）

| 段 | 图 | std | n_shirt | range | 亮带 mean |
|---|---|---|---|---|---|
| 输入（S1 链起点） | R2frontT2（2048²） | 16.02 | 114479 | 45.9 | 226.6 |
| S1 AI 去光照三试 | flat-frontT{,-a2,-a3} | 7.06 / 8.39 / 7.98 | — | — | 门败（≤6） |
| **S1-final（差分 S1 端）** | flat-frontT-s1final.png（1024²） | **5.80** | 12071 | 18.14 | 230.6 |
| S2 multiview | mv-front | 7.76 | 7497 | 23.3 | 213.5 |
| S2 multiview | mv-left | 6.90 | 1472 | 14.2 | 205.6 |
| S2 multiview | mv-back | 4.85 | 1187 | 14.8 | 207.2 |
| S2 multiview | mv-right | 8.01 | 240 | 25.6 | 212.0 |
| **S3 albedo（差分 S3 端）** | s3_albedo front（1024²） | **7.47** | 4751 | 22.0 | 210.5 |
| S3 albedo | s3_albedo back | 2.73 | 650 | 8.0 | 205.2 |
| S3 albedo | s3_albedo left | 4.76 | 970 | 18.1 | 205.8 |
| S3 albedo | s3_albedo right | 7.50 | 202 | 19.9 | 211.2 |

- S3 视图语义：**xp=front**（蓝眼像素 110 vs 他视 ≤29 + 目检五官）、xn=back（目检背面）、
  yp=left、yn=right（相机数学：模型面朝 +X，+Y=角色左）。
  初始按轮廓 IoU 自动配对被 T-pose 对称性误导（xp↔xn 反标），已用眼睛/目检纠正——
  轮廓 IoU 对正/背、左/右近镜像对不可作语义判据（记档为方法教训）。
- S3 渲染口径：Blender 4.5 headless、EEVEE、emission 材质接 FBX 内嵌 baseColor（2048²）、
  正交四向、1024²、Standard 视图变换（OETF 已用已知值测试：linear 0.667 → PNG 213 ✓）、
  透明膜 → 合成白底 254（与 mv 视同底色）。

## 2. 差分结论（主判据一行）

**S1 5.80 → S2 multiview-front 7.76 → S3 albedo-front 7.47：Tripo 环节重新引入明暗
（S3 比 S1 高 +1.67 / +29%，且 7.47 跨过绝对门 6）；引入点=image-to-multiview 段
（+1.96），3D 纹理段维持该水平（S3 比 S2 −0.29），非再次放大。**

辅助门（绝对 std ≤6 + 内部线保留 ≥95%）：**S3 双不过**——
- std：S3 front 7.47 > 6 ✗（S2 亦 3/4 视 >6）；
- 线保留：S1 线足迹投到 mv-front = **78.9%** < 95% ✗（S1 与 mv 构图 IoU=0.793，
  错位混淆使此值为**下界**，真实值 ≥78.9% 但无法在错位下精确测量）；
  自足迹 continuity 三段递降 0.753 → 0.598 → 0.314（S1 → mv-front → s3-front），
  线段碎片化持续加剧。
- 按批文硬提醒：辅助门不过 = 本卡问题已部分有答，**取结论，不再试**（本实验 S2/S3 为
  一次性测量，无迭代）。

机制证据（为什么会引入）：
1. Tripo 的纹理生成把明暗**烤死进 albedo**——内嵌 2048² 贴图目检可见外套高光、
   袖部/裙部阴影渐变（emission 无灯渲染仍"看起来有打光"即贴图本身含光）；
   贴图白区 texel 统计：mean=213.9、std=8.01（UV 空间，仅作机制佐证，不与视图空间互比）。
2. 输入链亮度被整体压暗：亮带 mean 231（S1）→ 210（S2）→ 205（S3），Tripo 环节
   约 −26 lum；min>200 口径下各段仍采到亮带主体（mean−threshold≥5），但组成有漂移（见 §4）。

## 3. 固定取样位（批文要求）执行结果

- 绝对固定坐标（S1 衬衫 mask 内 3×16×16、边距≥4px）：**跨段覆盖=0**——S1 与 mv/s3
  构图错位（figure IoU 0.793 / 0.468），S1 的取样坐标在后两段落不到白区。
- 图内归一化坐标（figure bbox 相对躯干 3 点）：三点中仅单点命中白区且命中点不一致；
  可用的同位两点对（rel 0.50,0.31）：mv-front mean 209.7/std 3.09（n=170）vs
  s3-front mean 205.4/std 2.16（n=121）——S2→S3 同位局部方差未增。
- 结论：跨段"固定取样位"在构图不保持的链路上不可行；主数以**全 mask 写死口径**为准
  （每段 4 视，n≥3 满足）；取样尝试数据全部存档于 s3_analysis.json。

## 4. 测量坑与修正（记档）

1. **合成底色撞色**：S3 初版合成灰底 #B5B2B3(181)，与被 Tripo 压暗的裙色(183)、
   衬衫阴影(180±) 撞色 → fg 出洞 → dist(fg)>10 内区崩塌（front n 仅 293）。
   改白底 254（与 mv 视一致）后 front n=4751。灰底读数全部作废，本表为白底终值。
2. **OETF 排查**：曾疑渲染漏 sRGB 编码（贴图白 213 vs 渲染 p95 173），已知值测试证明
   渲染管线正确（linear 0.667 → 213）；173 系背面视图无衬衫所致，非编码问题。
3. **亮带下移**：各段 mean 231→210→205，min>200 阈值相对亮带的位置漂移，
   std 跨段对比含轻微组成漂移（不改变 +29% 的方向与量级）。

## 5. 产物清单（相对路径 + 字节 + sha256）

| 路径 | 字节 | sha256 |
|---|---|---|
| build-nprcheck/flatfront-probe/flat-frontT-s1final.png | 478245 | `6e91d3be7517da7fd960cb07febd4d1beabae4511a7095a5962edf7ab2c77f6b` |
| build-nprcheck/flatfront-probe/mv-front.png | 121418 | `701ca6b1a82936e4fa065c4a72be18066674761ebb4e6775cb73d4dfd71c61f4` |
| build-nprcheck/flatfront-probe/mv-left.png | 89569 | `a9216aee7afdd7baa97e4ff87fa702deef88df75a1d4f7baf063b0bbc41ba0c7` |
| build-nprcheck/flatfront-probe/mv-back.png | 100610 | `b09c0436db13a2bd0102256dadabbb181390e8e96f42fe0433d4341416e731eb` |
| build-nprcheck/flatfront-probe/mv-right.png | 87965 | `3fd7b011483fdd4f3a100351c2dc4dbd151e66c8b8c0a3d3ec0a55ec32256a99` |
| build-nprcheck/flatfront-probe/s3_model_url.fbx | 2987372 | `7f72a79420df46a575304b1c6118c3d48e39e807126ab9ef2248a887fac292dc` |
| build-nprcheck/flatfront-probe/s3_albedo_xp.png（front） | 177427 | `ef81805ded2e2b5992268bb5861edda80540aa8a91011ba342ad095afd36cd6d` |
| build-nprcheck/flatfront-probe/s3_albedo_xn.png（back） | 132293 | `e57325ddcdf86d6eb8c7575edbbf8c33275e2ec07387ba26161016fc52baebcb` |
| build-nprcheck/flatfront-probe/s3_albedo_yp.png（left） | 99426 | `1a3887cfdc1904d356acd9eb4a4f11e5ae2525bed290e7f8bf83efc7d76c0c3e` |
| build-nprcheck/flatfront-probe/s3_albedo_yn.png（right） | 97073 | `31e15052d3bfb8fd0fb97520542fd065c0b8fdc7c580c044fd7d884d61ebd3f3` |
| build-nprcheck/flatfront-probe/s3_texture_albedo.png | 2949968 | `9b260d701dacfc13c8637ff9a929294485d13b58f02c399fd49f15f78697a558` |
| build-nprcheck/flatfront-probe/s2_record.json | 4867 | `58391b485bc98bf7053a7f65db53607360289b9e7895d26392ae3989b033b076` |
| build-nprcheck/flatfront-probe/s3_record.json | 3724 | `bb02182cb970bba9f16250de3ee206a2eb186f201a9b6c261ce0aecc2fb01d54` |
| build-nprcheck/flatfront-probe/s3_analysis.json | 6279 | `e152abbae733b31ba77e1761983cd7d6b3aa493e02310d1b6567923e45d9d21a` |

报告自身 hash 见回报消息（file-ready → hash-confirmed 两步）。

## 6. 局限与未测项

- S1 与 mv/s3 构图不完全对齐（IoU 0.793/0.468）→ 跨段线保留只能给下界、固定取样位不可行。
- 亮带 mean 跨段下移 26 lum → min>200 口径的样本组成有漂移；std 对比方向不受影响，
  绝对差值含小成分的组成效应。
- 每段单次生成（S2/S3 各 1 次），无重复样本；右视 n=202/240 样本小，仅作参考。
- 贴图空间（UV）统计与视图空间 std 不互比；未测连续自由视角、未做双模型目视交叉。
- 未做 S1→S3 的像素级配准（配准后线保留可精确测——留作后续方法改进）。
