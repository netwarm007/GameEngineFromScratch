# D65 身份泄漏整改总账（公开仓身份指纹治理）

> 维护席＝GEFS-主开（sess8 `d10b8175`）；规则来源＝用户 2026-12-30 08:5x 令（经司需 seq 转达）。
> 本文件按 D65 判据维护：**账号级且无读回价值的标识符一律剥除；工件级证据锚（CI workflow/run/job id、commit sha）保留**。

## 规则（操作面）

1. 公开仓允许：席位名、session 前 8 位（sess8）。
2. 公开仓禁止：会话完整 UUID、机器 IP、本机绝对路径、账号级内部 id（含云凭证如 `OSSAccessKeyId`／预签名 URL）。
3. 遮／留拿不准时按判据一句裁：「账号级＋无读回价值＝剥；工件级＋证据锚＝留」。
4. 历史不改写（用户 12-30 终局裁定，禁 filter-repo／force push）；本账止再犯。

## 已收口条目

| 日期 | 条目 | 处置 | 凭据 | ＝master 同源件 | 分支 tip 是否仍公开可读 |
|---|---|---|---|---|---|
| 12-30 | `docs/ci/circleci-orb-feasibility-2026-12-10.md`、`docs/ci/circleci-workspace-volume-2026-12-10.md` 含前身执行席会话全 UUID | 会话 id→sess8；CircleCI account id／org id 两处全剥（login/org 名保留，结论零损） | PR #155（commits `6d996d9`＋`1e8c1ba`，merged `e2823cd`） | 是（12-10 即入 master，全部继承分支 tip 带同一泄漏） | 修复仅 master 面；未 merge 新 master 的在线 tip 需就地 8 位化，历史层不可消（候裁定=不改写） |
| 12-30 | K-42 线（窗侧）整改 | 整改 commit `20e320f1`；全量复扫 `Ran 21 OK`；父席经 Contents API 对四文件逐一做全 UUID 正则命中 0；worker 本地前缀级残留 0；派工账行已 reclaim、执行席已 close | 窗执政 seq2813 | 否（分支内件） | 已 close，PR 未合前 tip 可读属预期 |
| 12-30 | bf492f3 验证记录面 sanitize（含 D59 24-cso md5+mtime 清单入册） | 按公开仓令就地脱敏 | commit `3e16670` | 是 | master 面已净 |
| 12-30 | 司库线 `ledger/usage-3662dbb2.jsonl` 20 枚完整 UUID | 止损令已发（属主整改，另账跟踪） | 司需 seq1123/1124/1131 | 是 | 属主线收口候验 |
| 12-30 | 窗机 D65 worker `b3afb985` 交付行 | ①`081d9d58d`：usage 账 20 枚→8 位＋去 BOM（9 枚会话 id／11 枚厂商 task-request id）；②`737d4f337`：k56 内网 IP×2→占位符、p01-concept-A-record.json 预签 query 剥离（对象路径留）、docs/ci×2 的 01750738 与 account/org id→8 位；③pre-push 守卫装于窗机共享 git-dir `.git/hooks/pre-push`（全 worktree 共享；原 LFS 钩逻辑保留钩尾并转发 stdin；备份 `.pre-push.lfs-original.bak`；selftest 5/5、拦截自测 exit=1、放行真实 push `737d4f33` exit=0）；④API 补送红线：gh api／Contents API 直推不经钩，补送前必手跑 `sensitive_check.py --staged` 并贴结果 | commits `081d9d58d`／`737d4f337`；钩 selftest 5/5 | 部分（docs/ci 与 #155 同件双轨，以 master 合入为准） | 钩只拦新推；历史层与仍在线旧 tip 按"master 同源列"口径处理 |
| 12-31 | 文档面全仓复扫（本账维护者）：`origin/master` 的 docs／.github／README 共 175 个文本文件，六类判据逐文件正则＋**UUID 逐枚性质分档** | ①**会话全 UUID 类 0 命中**（该面 158 枚全形 UUID 与 registry 在册会话号逐枚比对全部不相关，不触发规则 2）；②CI workflow／pipeline id 154 枚分布 100 个 `docs/verification/*.md`，按本账"性质口径"条属**工件级证据锚＝判留**，非待处理项；③**真命中 1 处＝`docs/architecture/procedural-city-building.md:1661` 的窗侧绝对路径**（PR#124 继承件），已随 commit `47e0ad3a132f` 修除——该行原字节还把路径里的反斜杠 t／反斜杠 b 解释成 TAB／BS 控制字符（**同一处既是泄漏也是文本损坏**，"tools"与"blender"的首字母被吞），改写时一并注明；④本账 `:28` 行的 `C:\Users` 是判据名本身（不含账户名）、`ai-character-workflow-plan.md` 一处是 `https://www.blend…` URL 被路径正则误伤，**两条均不改** | commit `47e0ad3a132f`；复扫脚本与分档口径见主开 seq1214 | 是（1661 行随 PR#124 入 master，属 master 继承件，按"master 同源列"口径在本件根治） | 合入前本分支 tip 仍可读；无其他在线分支新增此串 |

## 在册候检

| 编号 | 条目 | 时点 | 责任 |
|---|---|---|---|
| F-07 | 窗侧主动线自扫（防再犯抽查） | **2027-01-02** 到点核 | 窗执政 |
| — | 窗侧防再犯自规：其线任何 GEFS commit 前强制三模式 grep 自检（会话全 UUID／`C:\Users` 本机路径／内网 IP），不等 D66 工具上线 | 持续 | 窗执政（主开核账） |

## 备注

- **PR 面纳入监管（用户 2026-12-30 令）**：公开仓的 PR 标题／正文／评论／review 意见／commit message 与文件内容同级，同受本账规则 1–3 约束；pre-push 钩不覆盖 gh api／Web UI 的 PR 文本通道（结构性盲区），故各席在开 PR／写评论前须手跑敏感自检。PR 文本可就地编辑（`gh pr edit`／comment PATCH），不触 git 对象，属"不改写历史"边界内动作，发现即清、候补无赦。
- **12-30 PR 面首轮扫描（主开，本账维护者）**：扫 ≥#127 以来全部在飞／近期 PR 共 32 枚的 title＋body＋comments＋reviews；性质分判后真命中 2——#141 comment 的 `fe99da09` 会话全 id（已 PATCH→8 位）、#127 body 的台机工作目录路径（已编辑→占位符）；CI run/workflow/job id 与 user-attachments 资产 URL 按性质口径全部保留（工件级证据锚）。#155–#158 账面零命中。回报契约行见 seq（司需账）。
- **PR 面监管补充（12-30，司需自陈过失移交件，seq 见司需账）**：司需本席在 01:55:34–43Z 对 #137（2）／#144（1）／#150（9，含 d089fba9×2）／#153（1）共 **13 处按"完整 UUID 形态"截断**，未按性质先问"它是谁生成的"——与当日所立"判据看性质不看形态"句相反，且覆盖了窗执政 seq2823 对 #153 `4c1791d2`＝CI workflow id 的已判结论；全量清扫在造成大面积改动前自查叫停（sentinel 反查 0 植入、#133 未触及）。该 13 枚均属工件级证据锚，**已由 PR 面唯一 owner 主开按其原始清单从扫描快照全形恢复**（restore=CI锚13，编辑 PR 文本不触 git 对象）；会话 id 面维持 8 位不动（#141 comment `fe99da09`）。#150 的 02:00:31Z updated 归因更正（司需取证＋主开独立复核）：timeline 当日唯一事件＝02:00:20Z `committed`（head 7d6af916 提交时间核对一致）＝**s6b 分支推入新 commit 连带 PR 更新，非任何席的文本编辑**——原记"候司需脚本尾巴"作废。教训两条入规：①**同面双 owner 即 SOP-D 违规**，移交后原操作方停写；②**扫描快照即恢复源**——首轮扫描须抢在他人动面前落原始全形清单（本次恰因主开扫描先行而可无损恢复）。
- **#133 判定（司需问询项，PR 面 owner 主开）**：open，updated 停在 12-26T08:54:30Z＝司需清扫未触及，与 sentinel 反查一致；现存 7 枚全形 UUID 逐枚性质分判＝body 2 枚（workflow 86d2db3f／run e55182a0）＋comment 5 枚 user-attachments 资产 id，全部**工件级证据锚，判留不编**（截断资产 URL 会直接破坏图片链接）。#150 的 02:00:31Z updated_at 归因见上行更正（分支 push，非文本编辑）。
- **性质口径（统一句，判据看性质不看形态）**："完整 UUID"≠"会话 id"——CI wf/run/job id 与厂商 task/request id 属**工件级证据锚**，整枚保留或 8 位前缀化皆可，但清单须标注性质，**不得因形态相似而整枚清退**（b3afb985 与窗侧 seq2813 两席独立撞到此坑，属 D65 表法缺陷、非席位过失）。
- **master 同源泄漏处置口径**：泄漏若系 master 继承件，只改单分支 tip 会造分叉——根治＝master 修复合入后各活跃分支 merge/rebase；**仍在线 tip 必须就地 8 位化，不能等 merge**（窗机 D65 worker seq2814 第⑮项，司需采纳）。
- **用户终局裁定（12-30）**：git 历史**不改写**（禁 filter-repo／禁 force push）；账号级面**不处理**（AccessKey 不轮换不撤销，但新工件仍禁带账号指纹）；涉事且已并入 master 的分支**尽早就删**。
- master 面上原两处残留（`docs/ci` 两行的前身席全 id 与 account/org id）随 #155 合并即毕，窗侧背书不补刀。
- 本账新增条目须带可回读凭据（commit sha／API 命中数），只写叙述不落 sha 不收。
