# 产物版本账（VERSIONS.md）

> 更新 2026-12-30 23:4x：**三工（返工11/色差/断言闸）已合并主分支**（99b275f3/a0e34a53/测试适配），四视以合并后代码重跑（23:34），验收套件 23:35 重出并通过三重核验（mtime 序/像素 maxdiff=0/qianwen-vision 目视六项 PASS，证据=build-nprcheck/flatpipe/ACCEPTANCE-VISUAL-CHECK.json）。验收图生成器已持久化：`build-nprcheck/flatpipe/make_acceptance_set.py`（几何从 mask/QC 锚定，写前归档）。edgeclose×4（16:25 v4.1 期）已归档 `_archive/versions/20261230T1550Z-edgeclose-v41/`，按需重出。旧 compare/hairclose/shadowclose 的作废件随生成器写前归档入 `_archive/versions/*-pre-accset/`。

> 规则（22:15 用户裁定"搞不清第几版"后立）：
> 1. **禁原地覆盖**：每次流水线重跑，旧产物先移 `_archive/versions/<runid>/` 再写新件（过渡期由父会话执行；脚本级自动版本化=任务A 返工11 范围，review N7"qc 覆盖写无 run 标识"同案）。
> 2. **每个现行件必须能回答**：哪个 run、何时、输入是什么（sha）、过没过闸。
> 3. 交付三重核验（checkpoint rev212）依赖本账：mtime 时效必须对照 run 记录。

## 现行件清单（root，最后更新 2026-12-30 22:16）

| 件 | 最后写入 | run/状态 |
|---|---|---|
| orthof-{v}-comp.png + meta | 11:24 / sidecar 19:39 | 正交合成，sidecar backfill 版 |
| orthof-{v}-flat-n1-*.png + record + meta | 13:29-13:30 | **n1 平涂现行输入**（⚠️ 全带 Qwen 水印，上游项在案） |
| flatpipe-front/left/right-orthof.png | 20:35-20:37 | 返工10 期重跑（含 skirt sanity 闸后） |
| flatpipe-back-orthof.png | 21:03 | 返工12 后（canonical=16:13 恢复件） |
| flatpipe-{v}-gate2a-compare.png | 18:46 / back 19:27 | ⚠️ **STALE（与现行输出不配对，作废待重出）** |
| hairclose-{v}-gate2a.png | 18:27 / back 19:27 | ⚠️ STALE 同上 |
| shadowclose-left-gate2a.png | 20:41 | 色差修复前（任务B 落地后重出） |
| orthof-maskverify-{v}-compare.png | 20:35-21:03 | 与 mask 各代对应，重出时同步 |
| edgeclose-*.png | 16:25 | 边缘特写，v4.1 期，重出时同步 |

## 已归档（不删）
- `_archive/retired-enhancement/`：flatdetail-\* ×4（15:48，**增强层已退役**，非现行流水线）
- `_archive/legacy-chain/`：12-29 前旧主流程（R2/q3/ortho2 系 233 件）
- `_archive/superseded-inputs/`：被替代平涂版（p3/pro/n3/旧 n1）
- `_archive/old-outputs|old-compares|experiments|misc/`
- `_scratch/`：临时件（_verify 等 17 件）

## 历史覆盖损失（如实记）
- `flatpipe-front-orthof.png` 当日至少 6 次原地覆盖（13:28→15:4x→17:10→18:43→20:35→…），中间版**全部蒸发无档**——本账即为杜绝此类而立。
- QC json（qc-\*-orthof.json）同为覆盖写，历史同样丢失。
