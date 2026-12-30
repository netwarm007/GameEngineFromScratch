# K-47 产物版本化设计（返工11 追加项，2026-12-30）

- 裁定：用户 22:15 ——"今天多次 gate 不通过，多次都是直接改同一个文件，根本搞不清到底是第几版的。"
- 同案：独立 review `build-nprcheck/flatpipe/REVIEW-independence-20261230.md` **N7**（`qc-*.json` / `report.json` 覆盖式写入，无 run 标识，上一轮结果被覆盖后无法对账）。
- 实现：`build-nprcheck/flatpipe/runversion.py`；调用点见 §3。

## 1. 方案选择：写前归档（archive-before-overwrite）

用户给了两个候选，本席选 **候选一：写前把旧件归档到 `_archive/versions/<runid>/`**，理由：

| | 候选一：写前归档 | 候选二：runid 后缀文件名 + current 指针 |
|---|---|---|
| 下游影响 | **零**：消费者仍读规范名（`flatpipe_<view>-orthof.png`、`qc-<view>.json`、`orthof-maskverify-*.png`…），本次改动只在写点前加一行 `stage()` | 每个消费者都要改成先解析指针；改动面从 4 个写点扩到 10+ 个读点 |
| Windows | 无特殊要求 | 符号链接需开发者模式/提权；清单指针等价于改名，成本相同 |
| 与既有惯例 | `refs/_archive/` 已有 `superseded-inputs/`、`legacy-chain/`、`old-outputs/`——同一约定延伸 | 引入第二套命名体系 |
| 可追溯性 | 旧件按 runid 成组归档，配 sidecar 即可完整回答"第几版" | 同样可达，但规范名变成指针，肉眼/脚本都要多一步 |

即：候选一在"可回答同一个问题"的前提下改动面最小、且与仓库既有归档约定一致。

## 2. runid 与 sidecar

```
runid = <UTC 时间戳> + "-" + sha256(thresholds.yaml) 前 6 位
例：20261230T145144Z-b2b137
```

时间戳回答"什么时候"，配置指纹回答"哪一版契约"——契约文件一改，runid 必变，两次运行不可能同名混淆。同一秒内的重复写入自动加序号，不会互相覆盖归档。

每个产物在**同一写帧**生成 `<产物>.run.json`：

```json
{
  "runid": "20261230T145144Z-b2b137",
  "ts_utc": "2026-12-30T14:51:44Z",
  "artifact": "qc-front-r11-after-d.json",
  "thresholds_sha256": "b2b137b859854e2...",
  "input":  {"path": "orthof-front-flat-n1-20261230-132944.png",
             "content_sha256": "4784a6aed33a824..."},
  "gate":   {"orientation_ok": true, "coverage_pct": 100.0,
             "region_mode": "mask", "params_export": {...}},
  "archived_previous": {"qc-front-r11-after-d.json":
             "_archive/versions/20261230T145144Z-b2b137/qc-front-r11-after-d.json"}
}
```

三个问题一次回答完：**这版是第几版**（runid + thresholds_sha256）、**输入是什么**（文件名 + content_sha256）、**过没过**（gate）。

## 3. 覆盖范围（写点全部接入）

| 脚本 | 产物 | 归档位置 |
|---|---|---|
| `flatpipe.py run_view` | `flatpipe-<view><sfx>.png`、`qc-<view><sfx>.json`、`crop-<view>-torso<sfx>.png` | 各自目录下 `_archive/versions/<runid>/` |
| `flatpipe.py __main__` | `report.json` | `flatpipe/_archive/versions/<runid>/` |
| `maskgate_formal.py run` | `masks/gates/maskgate-formal.json`（含 `_all` 与各视 PASS） | `masks/gates/_archive/versions/<runid>/` |
| `regress4.py run` | `regress/<tag>.json` 清单 | `regress/_archive/versions/<runid>/` |
| `flatpipe_orthof.py` | `orthomask-verify-<view>.json`、`orthof-maskverify-<view>-compare.png` | 各自目录下 |

**QC/report 的"累积或归档"（N7 原案）取归档方案**：覆盖前旧件先落 `_archive/versions/<runid>/`，等价于按 run 累积、且不改变读取方；需要"最新值"时读规范名，需要"历史对账"时查归档目录 + sidecar。

## 4. 与人工账 `out/char/p01/refs/VERSIONS.md` 的关系

人工账保留为**抽查账**（谁在什么时候手工改了什么），脚本级自动版本负责机器可查的三问（版本/输入/过闸）。自动版本落地后，人工账不再承担逐次记录，只在"非脚本产物"（手工修图、人工裁定件）出现时补记。

## 5. 一次重跑的归档演示（本 worktree 实测）

同一命令 `python build-nprcheck\flatpipe\regress4.py run --tag after-d` 连跑两次：

```
第一次（首建）：写 flatpipe-{front,back,left,right}-r11-after-d.png 等
第二次（重跑）：写前先归档，得到
  out/char/p01/refs/_archive/versions/20261230T145144Z-b2b137/
      flatpipe-{front,back,left,right}-r11-after-d.png
  build-nprcheck/flatpipe/_archive/versions/20261230T145144Z-b2b137/
      qc-{front,back,left,right}-r11-after-d.json
      crop-{front,back,left,right}-torso-r11-after-d.png
  build-nprcheck/flatpipe/regress/_archive/versions/20261230T145144Z-b2b137/
      after-d.json
  build-nprcheck/flatpipe/masks/gates/_archive/versions/20261230T145222Z-b2b137/
      maskgate-formal.json
  同帧 sidecar：qc-front-r11-after-d.json.run.json（内容见 §2）
两次运行输出 sha256 相同（58b385fb9955c4ed / d15fba673aec116f /
5cb3cdde0bdf2cdd / 912aba85583b0f0f），归档件与新件一致——版本化本身
不引入任何行为差异。
```

## 6. 已知边界（挂账，不蒸发）

- 未接入的写点：`detail_orthof_enhance2.py`、`detail_composite*.py`、`reroll_back_mask*.py`、`maskread` 旁路脚本的输出（同族问题，随 review #4/#Top5 后续批处理）。
- `FP_SFX`/`FP_REGIONS` 环境变量切换输入（review N5）仍可让同一命令产出不同结果：sidecar 的 `input.path` + `content_sha256` 已能事后判定"这版到底吃的是哪个输入"，但**输入选择本身仍应改为显式清单**（review Top5 #1，另案）。
- 归档只增不删：`_archive/versions/` 需要定期清理策略（建议随 refs 归档节奏，由人工账一并裁定）。
