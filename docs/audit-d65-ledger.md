# D65 身份泄漏整改总账（公开仓身份指纹治理）

> 维护席＝GEFS-主开（sess8 `d10b8175`）；规则来源＝用户 2026-12-30 08:5x 令（经司需 seq 转达）。
> 本文件按 D65 判据维护：**账号级且无读回价值的标识符一律剥除；工件级证据锚（CI workflow/run/job id、commit sha）保留**。

## 规则（操作面）

1. 公开仓允许：席位名、session 前 8 位（sess8）。
2. 公开仓禁止：会话完整 UUID、机器 IP、本机绝对路径、账号级内部 id（含云凭证如 `OSSAccessKeyId`／预签名 URL）。
3. 遮／留拿不准时按判据一句裁：「账号级＋无读回价值＝剥；工件级＋证据锚＝留」。
4. 历史不改写（共享分支 force-push 属破坏性操作，候治理与用户单令）；本账止再犯。

## 已收口条目

| 日期 | 条目 | 处置 | 凭据 |
|---|---|---|---|
| 12-30 | `docs/ci/circleci-orb-feasibility-2026-12-10.md`、`docs/ci/circleci-workspace-volume-2026-12-10.md` 含前身执行席会话全 UUID | 会话 id→sess8；CircleCI account id／org id 两处全剥（login/org 名保留，结论零损） | PR #155（commits `6d996d9`＋`1e8c1ba`，merged `e2823cd`） |
| 12-30 | K-42 线（窗侧）整改 | 整改 commit `20e320f1`；全量复扫 `Ran 21 OK`；父席经 Contents API 对四文件逐一做全 UUID 正则命中 0；worker 本地前缀级残留 0；派工账行已 reclaim、执行席已 close | 窗执政 seq2813 |
| 12-30 | bf492f3 验证记录面 sanitize（含 D59 24-cso md5+mtime 清单入册） | 按公开仓令就地脱敏 | commit `3e16670` |
| 12-30 | 司库线 `ledger/usage-3662dbb2.jsonl` 20 枚完整 UUID | 止损令已发（属主整改，另账跟踪） | 司需 seq1123/1124/1131 |

## 在册候检

| 编号 | 条目 | 时点 | 责任 |
|---|---|---|---|
| F-07 | 窗侧主动线自扫（防再犯抽查） | **2027-01-02** 到点核 | 窗执政 |
| — | 窗侧防再犯自规：其线任何 GEFS commit 前强制三模式 grep 自检（会话全 UUID／`C:\Users` 本机路径／内网 IP），不等 D66 工具上线 | 持续 | 窗执政（主开核账） |

## 备注

- master 面上原两处残留（`docs/ci` 两行的前身席全 id 与 account/org id）随 #155 合并即毕，窗侧背书不补刀。
- 本账新增条目须带可回读凭据（commit sha／API 命中数），只写叙述不落 sha 不收。
