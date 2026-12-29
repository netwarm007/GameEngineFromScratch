# 云 GPU 按量接入与费用审计自动化设计（K-55 / D55）

- 卡片：K-55，死线 D55 = 2027-01-04（司需 seq884 裁定）。
- 背景：本机（小窗）无 NVIDIA GPU，StableGen/ComfyUI 等工具链按需接入云 GPU 按量实例；
  司库需要统一费用审计接口，司需需要用量上报规则。
- 本文范围：调研结论（含官方文档证据）、Provider 适配器抽象、司库审计数据模式、
  台账字段定稿与上报规程、接入清单、安全红线。**本次交付不含任何注册/付费/建实例操作**；
  骨架代码只实现只读调用，写操作一律 `NotImplementedError` 并注明需审批。
- 骨架位置：`scripts/cloudgpu/`（纯 Python 标准库，无第三方依赖）。

## 1. 调研结论速览（一句话/家）

| 平台 | 结论 |
| --- | --- |
| AutoDL | **可自动化**：容器实例 Pro API 覆盖创建/开关机/释放/镜像，通用 API 可查余额；无逐条账单 API（只有累计消费），需实名认证。 |
| 矩池云 Matpool | **部分可自动化（Beta）**：有 PaaS 开放 API（任务创建/查询/取消），但 Token 需微信联系客服人工发放、有效期 1 个月；总览宣称"查询余量"但端点文档未公开；无价格/账单 API。 |
| 阿里云 GPU ECS | **完全可自动化**：ECS OpenAPI 全生命周期 + DescribePrice 询价；BSS OpenAPI 查余额/账单/实例账单明细，RAM 可最小权限。 |
| Tripo3D | **完全可自动化（费用审计最完善）**：余额/用量/任务级积分与人民币金额字段 + `task.completed`/`balance.low` Webhook。 |
| 百炼 DashScope | **无原生费用 API**：费用走阿里云 BSS 账单（产品名"大模型服务平台百炼"）或控制台 CSV 导出；调用级 token 用量在推理响应 `usage` 字段自记台账。 |
| 优云智算 CompShare（UCloud） | **完全可自动化（D55 调研 2026-12-28，待凭据实测）**：UCompShare OpenAPI 全生命周期+**库存 API**+询价+自制镜像；UBill 余额/账单明细；4090 ¥2.15/h 按量**关机停收**；个人实名（人脸 AI ~30s）即用，无 AutoDL Pro 式开通坑。 |

## 2. 能力对比表

| 能力 | AutoDL | 矩池云 | 阿里云 ECS | Tripo3D | 百炼 DashScope | 优云智算 CompShare |
| --- | --- | --- | --- | --- | --- | --- |
| 生命周期 API | 创建/开机/关机/释放（Pro API，仅按量） | 任务创建/取消（PaaS Beta） | RunInstances/Start/Stop/Delete（含自动释放时间） | 任务创建/取消（非实例） | 不适用（Serverless API） | Create/Start/Stop/Terminate/Reboot/Reinstall CompShareInstance（Postpay/Day/Month/Spot） |
| 价格查询 | 实例详情 `payg_price`；弹性部署 `gpu_stock` 价格区间筛选（企业认证） | 无公开 API，仅网页 | DescribePrice（按量/包月，Hour 单价） | 定价页静态积分表；任务响应回填实际消耗 | 定价页静态表；响应 `usage` 自估 | GetCompShareInstancePrice/UserPrice；Describe 返回 InstancePrice（元/h） |
| 费用审计 | `wallet/balance`：余额+累计消费（÷1000=元）；无明细 | 总览称"查询余量"，端点未公开；无明细 | QueryAccountBalance / QueryBill / DescribeInstanceBill（18 个月，计费项粒度） | `GET /v3/account/balance`、`GET /v3/account/usage`（任务级 credits+¥） | BSS 账单按产品筛选；明细含 ApiKeyID/模型/业务空间 | UBill GetBalance（元）/ ListUBillDetail（月明细，~1 天延迟）/ ListUBillOverview |
| 鉴权 | Header `Authorization: <开发者Token>` | `Authorization: Bearer <token>`（人工发放，1 个月有效） | AccessKey + ACS3-HMAC-SHA256 签名（RAM 子账号） | `Authorization: Bearer <api_key>` | DashScope API Key（推理）；BSS 用阿里云 AK | public_key/private_key + UCloud SHA1 签名（控制台 API 管理；骨架已实现+官方向量自测） |
| 计费粒度 | 按量秒级计时、整点+关机扣费，最低 ¥0.01 | 按任务/时长（网页口径） | 按量秒级（ECS 按小时出账） | 积分制，1 积分=¥0.07；失败/取消不扣费 | 按 token（后付费）/资源包/吞吐单元 | 秒级计费；Postpay 按量**关机停收（保留数据）**；无卡模式 ¥0.15/h |
| 闲置策略 | 控制台定时关机（`timed_shutdown_at` 字段可见）；无卡模式仅网页 | 任务取消即停；`aotuRelease`/`releaseTime` 字段存在于任务 ctx | StopInstance `StoppedMode=StopCharging` 节省停机；RunInstances `AutoReleaseTime` 自动释放 | 无实例概念；`balance.low` 阈值提醒 | 无实例；预置吞吐需手动下线 | UpdateCompShareStopScheduler 定时关机；Postpay 关机停收；自制镜像存储 ¥0.008/GB/日（闲置沉没） |
| 库存/抢号 | Pro 无库存 API，create 即探针（热门卡需抢） | 无 | DescribeAvailableResource | 不适用 | 不适用 | **CheckCompShareResourceCapacity + DescribeCompShareGpuInventory**（创建前查库存） |
| 镜像持久化 | image/save 私有镜像（Pro） | 无 | CreateImage 自定义镜像（快照计费） | 不适用 | 不适用 | CreateCompShareCustomImage（运行中可制作）+进度查询+社区镜像；存储 ¥0.008/GB/日 |

## 3. 逐家细节与证据

### 3.1 AutoDL（autodl.com）

- 文档：
  - 容器实例 Pro API：<https://www.autodl.com/docs/instance_pro_api/>（镜像站 <https://docs.autodl.com/api/instance_pro_api.md>）
  - 通用 API（余额）：<https://docs.autodl.com/api/common_api>
  - 弹性部署 API（企业认证）：<https://docs.autodl.com/api/esd_api_doc.md>
  - 计费规则：<https://docs.autodl.com/guide/expense/price.md>
- HOST `https://api.autodl.com`；鉴权 `headers = {"Authorization": "<开发者Token>"}`，
  Token 在控制台 → 账号 → 设置 → 开发者 Token 生成。**Pro API 需个人实名或企业认证**。
- 端点（详见 §5 接入清单）：`/api/v1/dev/instance/pro/{create,snapshot,status,list,power_on,power_off,release,image/save,image/private/list}`、`/api/v1/dev/wallet/balance`。
- 余额响应：`assets`（余额）/`accumulate`（累计消费）/`voucher_balance`（代金券），**整数 ÷1000 = 元**。
- 价格：实例详情 `payg_price`/`origin_pay_price`（折后/折前按量价；元×1000 口径已两点实证——
  wallet ÷1000=元 + gpu_stock 价格筛选实测 4090≈¥2.08/h 与市场时价一致；`payg_price` 字段本身
  待 Pro 创建权限开通后直测）；弹性部署 `gpu_stock` 支持 `price_from/price_to`（明确 元×1000，
  **只读库存/价格查询个人实名账号即可用**，D55 趟实测；deployment 创建仍需企业认证）。
- 计费方式：API 创建**仅按量**（payg）；开机计费、关机停止，整点+关机时扣费，精确到秒。
- ComfyUI 镜像：Pro API 附录公共镜像只有 PyTorch/TF/Miniconda/TensorRT 基础镜像，**无官方 ComfyUI 公共镜像**；
  社区有 AutoDL.Art 发布的 ComfyUI 镜像（例：<https://github.com/616tree/comfyui-autodl>，PyTorch 2.8/CUDA 12.8）。
  推荐路径：基础镜像开机 → 装 ComfyUI → `image/save` 存私有镜像 → 之后 API 用 `image_uuid` 复用。
  AutoDL 不支持外部 Docker 镜像导入。
- 缺口：无逐条账单/消费明细 API；审计只能用 `accumulate` 差分（两次快照差 = 期间消费，估算口径）。
- **D55 趟区域矩阵实测（2026-12-28 第三回合，用户情报更正后）**：
  - 库存矩阵（`gpu_stock`，cuda 11.8–12.8，4090/A100 级，空闲/总量）：
    westDC3 = 4090D 11/240 + 4090 21/373；beijingDC2 = 4090 8/176；
    neimengDC3 = 4090 31/232；chongqingDC1 = 4090D 31/324 + 4090 18/150；
    foshanDC1 = A100-PCIE-40GB 8/64；westDC2（西北企业区）gpu_stock 亦拒「无当前资源访问权限」；
    其余区域（beijingDC1/3/4、neimengDC1、yangzhouDC1）无 4090/A100 级库存。
    注意：gpu_stock 是**弹性部署**库存口径，非 Pro 库存。
  - Pro create 逐区域试（同镜像 base-image-l2t43iu6uk，spec 4090D/4090/v-48g，
    显式 `data_center_list=[region]`）：**10 区域 24 组合全部 `BadRequest 无当前资源访问权限`，
    错误码零区域差异** → 按派工令判据（部分区域拒=区域白名单；全区域拒=账号级），
    判定为**账号/产品线级：Pro 创建权限未开通**，非区域白名单。
    （**此判断已被第五/六回合作废**：用户确认权限够，实为库存竞争耗尽，见下定稿口径。）
  - **用户网页侧证（2026-12-28）**：网页控制台在内蒙同样创建不了；网页可造性因区域而异
    （区域级可用性/资源策略差异）。网页默认下单走**普通容器实例**产品线（无官方 API），
    与 Pro（API 产品线）可用性相互独立——"网页可造区域 vs API 可造区域"差异的根源是
    **两条产品线**，而非同一产品线的区域白名单。
  - 结论：即使网页某区可下单（普通实例），亦不可自动化（无 API；网页会话 token 禁用令）；
    API 自动化唯一正路是开通 Pro 创建权限（控制台/客服）。待用户确认网页可下单区域与
    Pro 入口可见性后再续趟。
  - **第四回合（用户网页侧证：仅北京 A/B 区可造，卡型 V100 与摩尔线程）**：
    Pro create 北京 A/B/V100 专区（beijingDC1/DC2/DC3）× V100 规格候选
    （v100-32g/v100/v100-p/V100-32GB/v100-16g）**15 组合全拒同错**；累计 39 组合
    （含 r3 的 24）零成功零区域/规格差异 → **坐实账号 Pro 创建权限未开通**（产品线级），
    网页可造的 V100/摩尔线程属普通实例产品线，Pro 池对该账号整体不可达。
    **摩尔线程跳过**：MUSA 架构非 CUDA，ComfyUI/TRELLIS.2 生态基本无支持（用户令跳过）。
    **V100 兼容性备查**（即便可造）：V100=sm70、32GB 显存达标；TRELLIS.2 README 明示
    V100 可装 xformers 设 `ATTN_BACKEND=xformers` 替代 flash-attn（非硬拒），但自定义核
    （cumesh/o-voxel/flexgemm）sm70 支持未验证；贴图链 Qwen-Image-Edit-2509 在 sm70 无
    bf16/fp8 硬件支持（需 fp16+量化 offload，慢）。（此处"API 线不可用"判断已被
    第五/六回合用户确认修正：库存竞争而非权限，见下。）
  - **第五/六回合（用户确认：账号权限完全够，纯粹供需竞争）——定稿口径**：
    - **create 被拒「无当前资源访问权限」= 库存竞争耗尽的误导性错误码（非权限、非白名单）**。
      此前"区域白名单/账号 Pro 权限未开通"推断**作废**（用户两次确认权限够；网页可造组合
      北京 A/B+西北 B × V100 随库存动态浮动，西北 B 由不可造转可造实证）。
    - **AutoDL 区域可造性=动态库存函数，热门卡（4090）用的人多、间歇放号需抢**；
      扫区策略=按 idle>0 过滤+立即 create，一次失败下轮再抢。
    - 实测记录（竞争证据，非权限证据）：r3 矩阵 24 组合 + r4 V100 15 组合 + r5 动态扫区
      14 组合 + r6 V100 定案 36 组合，累计 75 次 create 被拒——与"放号窗口极短/Pro 池
      独立于 elastic gpu_stock 口径"一致；elastic idle>0 不等于 Pro 池有号。
    - **抢单策略见 `scripts/cloudgpu/snipe.py`**（D55 交付）：轮询 gpu_stock（30-60s），
      目标卡 idle>0 立即 create，保底卡有货先开（别为热门卡死等），预算到点退出，
      超价自动关机释放。V100 兼容性备查见上（sm70 xformers fallback）。
  - **第七回合定案（Pro 产品线边界，GPUScout regions.rs 源+官方附录交叉实证）**：
    - **Pro create 仅两区：westDC3（西北B）/beijingDC2（北京B）**（PRO_REGIONS）；
      **仅 7 规格：5090-p/4090D/v-48g/v-32g-p/v-48g-350w/pro6000-p/h800**。
    - **A800/6000D/V100/普通 4090-24G/摩尔线程均不在 Pro 产品线**——属普通容器实例
      （网页手动），API 不可造。A800 专区=neimengDC2、V100 专区=beijingDC3、
      摩尔线程专区=shanghaiDC1（区域码探测+GPUScout 实证），但均非 Pro 区。
    - 此前 84+ 次 create 被拒全解释：非 Pro 区/非 Pro 规格组合=资源不存在（错误码伪装）；
      合法组合（westDC3/beijingDC2 × 4090D/pro6000-p/5090-p）被拒=Pro 池库存竞争耗尽
      （elastic gpu_stock 是独立池，其 idle 不代表 Pro 有号；Pro 无库存 API，只能抢）。
    - **用户报价 A800 ¥5.59/h、6000D ¥6.46/h、5090 ¥2.98/h 均为普通实例网页价**；
      A800-80GB 实测 elastic 价带 ¥5.88/h（neimengDC2，idle 5）。
    - **可行路线**：① 混合——用户网页手动开 A800 专区实例（¥5.59/h，4h≈¥22.4）交 SSH，
      实例内链全自动（推荐，确定性）；② Pro 抢单 4090D/5090-p（snipe.py，仅两 Pro 区，
      24GB 卡需 fp8 权重变体）；③ 阿里云 ECS 线。
  - **第九回合（用户定夺：本趟 PRO 6000 96GB 西北区 ¥9.88/h 跑通流程，消费明确放行）**：
    - pro6000-p × westDC3/beijingDC2 三轮 6 次 + 收尾复探 1 次 create 全拒（Pro 池无号）。
    - **预算口径（用户放行本趟）**：软预警 ¥35 / 硬顶 ¥45；开机第一步 sm120 冒烟
      + TRELLIS.2 依赖试装，装不上记录+关机对平止损，别硬砸。
  - **第十回合（用户修正决策树：取消网页+SSH 混合分支）——AutoDL 本趟收手**：
    - Pro 池查证：pro6000-p 在 Pro 7 规格内（规格存在），但 create 全拒=**Pro 池当前
      无 PRO 6000 可用号**（Pro 无库存 API，create 即探针；累计 150+ 次零成功）。
    - **AutoDL 本趟就此收手**：¥50 充值留着今后用，不消耗（余额 ¥50/accumulate ¥0 实证）。
    - **直接转阿里云 ECS 线**（等鹅席 STS 验证结果，A10/L20 档；aliyun.py 骨架已备）。
      D55 清单 AutoDL 特有项（payg_price 元×1000 实证、抢单结论、Pro 边界）保持已交付；
      其余（开关机对平/webhook 真实投递/HF 主站复核）在 ECS 实例上补做。
    - **战略注记（用户令）**：今后 AutoDL 抢不到即转阿里云 ECS；用户另在找替代平台，
      K-55 观察列保持。

### 3.2 矩池云 Matpool

- 文档：<https://apidoc.matpool.com/>（Apifox 发布，llms.txt 索引 <https://apidoc.matpool.com/llms.txt>）。
- **有开放 API，不是纯网页**，但处于 Beta：
  - Token 需微信联系"矩池云小助手"人工获取，默认有效期 1 个月，到期人工续时；
  - 接入指南声明"仅支持 http 调用"，而 OpenAPI spec 的 server 与 curl 示例均为 `https://paas.matpool.com`——口径冲突，接入前需向客服确认；
  - 鉴权 `Authorization: Bearer <token>`（Header 或 Query，Query 优先——**避免 Query 方式，token 会进访问日志**）。
- 公开端点：`POST /v1/job`（创建，form：spec.gpuName/from_image_id/cmd/ports 等）、
  `GET /v1/job?id=`（单任务）、`GET /v1/job/stats`（状态统计）、`GET /v1/job/jobs`（分页详情）、
  `DELETE /v1/job?id=`（取消）。
- 总览页列出"查询余量"能力，但公开 API 文档目录中**没有对应端点页**——余额查询是否可用需客服确认（遗留问题）。
- 无价格查询 API、无账单明细 API。结论：**任务级自动化可行但受限；费用审计自动化目前不可行，仅手动网页对账**。

### 3.3 阿里云 GPU ECS + BSS

- ECS OpenAPI（版本 2014-05-26，endpoint `ecs.<region>.aliyuncs.com`）：
  - RunInstances：<https://help.aliyun.com/zh/ecs/developer-reference/api-ecs-2014-05-26-runinstances>
    （支持 `AutoReleaseTime` 自动释放、`Amount` 批量；异步，需轮询 DescribeInstanceStatus）
  - DescribePrice：<https://help.aliyun.com/zh/ecs/developer-reference/api-ecs-2014-05-26-describeprice>
    （`ResourceType=instance` + `InstanceType`，默认 PostPaid，`PriceUnit=Hour` 查时价）
  - DeleteInstance：<https://help.aliyun.com/zh/ecs/developer-reference/api-ecs-2014-05-26-deleteinstance>
  - StartInstance / StopInstance（`StoppedMode=StopCharging` 节省停机）/ DescribeInstances / DescribeInstanceStatus：
    同目录 <https://help.aliyun.com/zh/ecs/developer-reference/api-ecs-2014-05-26-dir-instances/>
  - GPU 规格：gn7i（A10）、gn6i（T4）等，DescribeInstanceTypes 可查。
- BSS OpenAPI（版本 2017-12-14，中国站 endpoint `business.aliyuncs.com`）：
  - QueryAccountBalance：<https://help.aliyun.com/zh/user-center/developer-reference/api-bssopenapi-2017-12-14-queryaccountbalance>
    （`Data.AvailableAmount/AvailableCashAmount/CreditAmount/Currency`；RAM Action 官方文档拼写为
    `bss:DescribeAcccount`——三个 c，系官方原文，自定义策略时照抄或直接用系统策略）
  - QueryBill：<https://help.aliyun.com/zh/user-center/developer-reference/api-bssopenapi-2017-12-14-querybill>
    （`BillingCycle=YYYY-MM`，可按 `ProductCode` 过滤；返回 ProductCode/ProductName/PretaxAmount/CashAmount 等）
  - DescribeInstanceBill：<https://help.aliyun.com/zh/user-center/developer-reference/api-bssopenapi-2017-12-14-describeinstancebill>
    （近 18 个月，实例/计费项粒度，`IsBillingItem=true`；当月数据仅供参考，次月 3 日 12 点后出终账）
- 鉴权：AccessKey ID/Secret + ACS3-HMAC-SHA256 签名（骨架已实现纯标准库签名，见 `aliyun.py`）。
- **最小权限 RAM 建议**：
  - 审计只读子账号：系统策略 `AliyunBSSReadOnlyAccess`（覆盖余额/账单，规避 Action 拼写坑）
    + 自定义 ECS 只读：`ecs:DescribePrice`、`ecs:DescribeInstances`、`ecs:DescribeInstanceStatus`、
    `ecs:DescribeImages`、`ecs:DescribeInstanceTypes`、`ecs:DescribeRegions`。
  - 操作账号（审批后才建）：上述 + `ecs:RunInstances`、`ecs:StartInstance`、`ecs:StopInstance`、
    `ecs:DeleteInstance`，Resource 限定 region/实例，Condition 限 `ecs:InstanceType` 白名单与
    `ecs:InstanceChargeType=PostPaid`；**不授予任何 BSS 写权限/支付权限**。
  - AK 只走环境变量 `ALIBABA_CLOUD_ACCESS_KEY_ID` / `ALIBABA_CLOUD_ACCESS_KEY_SECRET`。
- **首趟任务书预置（D55 用户令 2026-12-28）**：首趟结束前 `CreateImage`（ECS 自定义镜像，
  权重持久化）→ 后续开机即用；快照存储费持续计费（闲置沉没项，计入成本模型，见 §12）。

### 3.4 Tripo3D 原生 API

- 计费文档：<https://developers.tripo3d.com/zh/docs/billing>；Webhooks：<https://developers.tripo3d.com/zh/docs/webhooks>。
- Base `https://openapi.tripo3d.com/v3`，鉴权 `Authorization: Bearer <api_key>`。
- 积分制：**1 积分 = ¥0.07**（2026-12-01 起控制台以人民币显示；API 向后兼容，积分字段保留并新增金额字段）。
- 冻结模型：创建任务冻结积分 → 成功转扣除；失败/取消退回，**失败不收费**。
- `GET /v3/account/balance` → `balance`（可用积分）、`frozen`（冻结积分）、`currency:"CNY"`、
  `balance_amount`（= balance×0.07，字符串）、`frozen_amount`。
- `GET /v3/account/usage` → 数组，每项 `task_id/type/credits_consumed/cost_amount/currency/created_at`。
- 任务查询/提交响应含 `credits_consumed`、`cost_amount`、`currency`（本仓 `build-nprcheck/s15/s15_calls.jsonl`
  已有实证：rig 任务 25 积分 / ¥1.75）。
- Webhook（设置 → Webhooks 配置 HTTPS 端点，签名密钥 `whsec_…` 仅显示一次）：
  - `task.completed`：data 含 `task_id/type/status/output/credits_consumed/cost_amount/currency/files_expire_at`；
  - `task.failed`：失败/取消，含 error；
  - `balance.low`：data 含 `balance/threshold`（**均为积分**；控制台按 ¥ 设阈值会向上取整存为积分）。
  - 验签：`Tripo-Webhook-Signature: t=<unix>,v1=<hex>`，HMAC-SHA256(`t + "." + 原始body`)，
    常量时间比较，±5 分钟防重放；`Tripo-Webhook-Delivery` 去重；5 秒内回 2xx。
  - 产物 7 天保留期，收到 completed 后应立即转存。

### 3.5 百炼 DashScope

- 官方账单查询指引：<https://www.alibabacloud.com/help/zh/model-studio/bill-query-and-cost-management>
  （控制台镜像 <https://docs.bailian.console.aliyun.com/zh/model-studio/bill-query-and-cost-management>）。
- **无 DashScope 原生费用/余额 API**。程序化途径 = 阿里云 BSS：
  - QueryBill / DescribeInstanceBill 按产品"大模型服务平台百炼"过滤；
    商品名称区分计费类型：百炼大模型推理（token 后付费）/ 百炼大模型训练 / 百炼模型单元（按量）/
    百炼容量预留（预付费需退订才停计费）。
  - 出账粒度实例 ID 以 `;` 分隔编码 ApiKeyID、业务空间 ID（llm-xxx）、模型名、输入/输出规格、调用渠道——
    可程序化拆列归一到席/键级审计。
  - 百炼 ProductCode 具体取值未在公开文档明示（疑似 `dashscope`）：骨架做法是先不带 ProductCode 拉
    QueryBill，按 ProductName 含"百炼"匹配并从响应读回 ProductCode/PipCode（遗留问题 §10）。
  - 控制台"账单明细"仅支持 2026-04-01 之后数据；历史总花费需逐月导出 CSV 汇总（手动兜底）。
- 调用级用量：推理响应 `usage`（input/output tokens）——席间调用即写台账（estimate 口径，BSS 出账后对账转 actual）。
- 欠费按商品 Code 隔离：容量预留欠费不影响模型调用，反之亦然。

### 3.6 优云智算 CompShare（UCloud，compshare.cn）——D55 调研 2026-12-28

- 文档：API <https://compshare.cn/docs/gpus/instance/createcompshareinstance>；
  UCloud UCompShare 索引 <https://docs.ucloud.cn/api/ucompshare-api/index>；
  计费概览 <https://www.compshare.cn/docs/charge/bill>；签名 <https://docs.ucloud.cn/api/summary/signature>。
- HOST `https://api.compshare.cn`（UCompShare actions）；余额/账单走 UCloud UBill
  `https://api.ucloud.cn`（GetBalance/ListUBillDetail/ListUBillOverview，同账号体系，
  CompShare 密钥跨 host **待实测**）。鉴权 public_key/private_key（控制台→API 管理
  <https://console.compshare.cn/uaccount/api_manage>），UCloud SHA1 签名
  （参数升序 key+value 拼接+PrivateKey；bool→true/false、整值浮点→整数；骨架已实现+官方测试向量自测通过）。
- **生命周期**：CreateCompShareInstance（GpuType 枚举 4090/4090_48G/5090/A100/A800/3090/
  3080Ti/2080Ti/2080/P40/V100S；ChargeType=Postpay 按量后付费**关机停收保留数据**/Dynamic
  按小时预付/Day/Month/Spot 抢占内测）；Start/Stop/Terminate（须先 Stopped）/Reboot/Reinstall/
  ResetPassword/Resize；DescribeCompShareInstance 返回 State/InstancePrice(元/h)/
  **SshLoginCommand/Password(base64)**——SSH 交接全自动。
- **库存 API（AutoDL Pro 没有的关键能力）**：CheckCompShareResourceCapacity（创建前模拟调度，
  返回 ResourceEnough）+ DescribeCompShareGpuInventory（卡余量）+
  DescribeAvailableCompShareInstanceTypes（可售/售罄机型）。**免抢号盲猜**。
- **价格**：GetCompShareInstancePrice/UserPrice/UpgradePrice/RefundPrice（删除扣费可预查）。
  计费概览实证：**4090-24G ¥2.15/h**（日 ¥47.43/月 ¥1293.6）、4090-48G ¥3.3/h、5090 ¥3.2/h、
  A800 乌兰察布 ¥6.23/h（首页价，用户情报 ¥7.36 或为异区/配置）。
- **费用审计**：UBill GetBalance（Amount/AmountAvailable/AmountFreeze，元）；
  ListUBillDetail（账期 YYYY-MM，明细约 1 天延迟）；ListUBillOverview（产品/项目/用户维度）。
  司库轴可直接接。
- **镜像持久化（K-56 关键输入）**：CreateCompShareCustomImage（**运行中可制作**，
  GetCompShareImageCreateProgress 查进度）；DescribeCompShareImages/CustomImages/CommunityImages；
  CopyCompShareCustomImage 跨区复制。**自制镜像存储 ¥0.008/GB/日，无免费额度，当日最大容量计费**
  （80GB 镜像≈¥0.64/日≈¥19.2/月——闲置沉没项，计入成本模型 §12）。
- **30TB 预下载公共模型库**（DescribeModelRepositoryModels）：权重免下载直挂——
  **D55 趟实证（2026-12-28）**：挂载点 **`/model`**（UPFS fuse 只读；用户情报 `/models` 不存在，实际单数）。
  顶层：HuggingFace/ModelScope 组织树 + comfyui（chk/custom_nodes/models 预置树）+ offline/ollama/other/
  stable-diffusion-webui。链权重全命中：TRELLIS.2（Comfy-Org bf16+shape/texture VAE+dino_v3_vit_l）、
  Qwen-Image-Edit-2509（bf16/fp8 + Multiple-angles LoRA）、qwen_2.5_vl_7b 文本编码器、qwen_image_vae、
  marigold-v2-0（albedo/normals/depth LoRA+VAE+embeddings+int8 基座）、Qwen3-0.6B（SkinTokens 基座）；
  仅 SkinTokens ckpt（1.6GB）需 hf-mirror 补拉。**~78GB 权重零下载，链权重段 40min→~0**（K-56 §12 实证）。
  库内含 Qwen-Image-2.1（NC）——红线：贴图禁用，显式 Edit-2509。
- **磁盘**：系统盘 CLOUD_SSD 100GB 免费（在线扩容，单盘≤8TB）；扩容/数据盘 ¥0.0005/GB/h（后付费）。
  云存储 CFS ¥0.004/GB/天。无卡模式 ¥0.15/h（SupportWithoutGpuStart 字段）。
- **实名/门槛**：手机号/邮箱注册；个人实名=大陆身份证+人脸识别，AI 审核 ~30s（人工 1-2 工作日）；
  高校邮箱认证 95 折。**配额**：Level0（未充值）1 实例、Level1（已充值）5、Level2 20+——
  充值即用，**无 AutoDL Pro 式产品线开通坑**。账户有未支付订单时禁止创建。
- 区域：cn-wlcb（华北二A/乌兰察布）、cn-sh2（上海二）等，DescribeCompShareSupportZone 查。
- 定时关机：UpdateCompShareStopScheduler/DeleteCompShareStopScheduler（预算保全可自动）。
- 骨架：`compshare.py`（只读：balance/list/status/inventory/check_capacity/images/model_repository/
  price/billing；写操作 launch/start/stop/destroy/create_image 一律 ApprovalRequired）。
- **待实测项（需用户注册+实名+API 密钥，零成本准备已就绪）**：密钥跨 host UBill、
  Postpay 可用区范围、模型库覆盖度、4090 实际库存与开机速度。

## 4. Provider 适配器抽象（scripts/cloudgpu/common.py）

统一接口（读操作实现，写操作 `ApprovalRequired(NotImplementedError)`）：

```python
class ProviderAdapter(ABC):
    name: str                      # autodl | matpool | aliyun | tripo | dashscope
    def balance(self) -> dict                  # 归一化 {provider, available, currency, credits?, raw}
    def billing_report(self, period, **kw) -> dict   # 司库审计 envelope（§6）
    def price_estimate(self, spec: dict) -> dict     # {hourly_cny|per_task_cny, basis, source}
    def status(self, resource_id=None) -> dict       # 实例/任务状态（只读）
    # —— 写操作：基类一律抛 ApprovalRequired，注明"需用户审批 + 预算校验后方可实现" ——
    def launch(self, spec): ...
    def start(self, rid): ...
    def stop(self, rid): ...
    def destroy(self, rid): ...
```

- 凭据只从环境变量读取（§9），缺失时报错并列出所需 env 名，**绝不打印值**。
- 平台不支持的只读能力抛 `UnsupportedByProvider(NotImplementedError)`，消息附官方文档 URL 与替代口径。
- CLI：`python scripts/cloudgpu/cli.py <provider> <balance|status|list|price|billing> [options]`，
  另有 `python scripts/cloudgpu/cli.py audit --ledger <path>` 直通审计脚本。

## 5. 接入清单（逐端点：可自动 / 需人工）——D55 交付

> "可自动"= 有公开 API 且骨架已留位；"需人工"= 无 API 或前置条件必须人工完成。
> 所有**写操作**即使 API 可自动，也一律先走用户审批（本骨架未实现）。

### AutoDL

| 端点/事项 | 方法 | 判定 |
| --- | --- | --- |
| `/api/v1/dev/wallet/balance` | POST | 可自动（只读，骨架已实现） |
| `/api/v1/dev/instance/pro/list` | POST | 可自动（只读，已实现） |
| `/api/v1/dev/instance/pro/status` | GET | 可自动（只读，已实现） |
| `/api/v1/dev/instance/pro/snapshot`（含 payg_price） | GET | 可自动（只读，已实现） |
| `/api/v1/dev/instance/pro/image/private/list` | POST | 可自动（只读，已实现） |
| `/api/v1/dev/machine/region/gpu_stock`（弹性部署库存/价格筛选） | POST | 可自动（只读，**已实现**：个人实名账号可查；价格二分询价 basis=actual） |
| `/api/v1/dev/instance/pro/create` | POST | API 可自动；**需审批**，骨架 NotImplementedError。**D55 实测：被拒「无当前资源访问权限」=库存竞争耗尽伪装（非权限）；热门卡需 snipe.py 抢号** |
| `/api/v1/dev/instance/pro/power_on` / `power_off` | POST | 同上（power_off 为预算保全操作，审批流程应预授权） |
| `/api/v1/dev/instance/pro/release` | POST | 同上；释放前必须先关机 |
| `/api/v1/dev/instance/pro/image/save` | POST | 同上 |
| 开发者 Token 生成、实名/企业认证、充值 | 控制台 | **需人工** |
| ComfyUI 环境准备（首台装好后存私有镜像） | 实例内 | 首次需人工/半自动，之后镜像复用可自动 |
| 逐条消费明细 | — | **无 API，仅手动**（wallet accumulate 差分可自动估算） |
| 定时关机设置 | 控制台 | 需人工（API 仅可见 `timed_shutdown_at` 字段） |

### 矩池云 Matpool

| 端点/事项 | 方法 | 判定 |
| --- | --- | --- |
| `GET /v1/job?id=`（单任务详情） | GET | 可自动（只读，已实现；前提拿到 Beta Token） |
| `GET /v1/job/stats`（状态统计） | GET | 可自动（只读，已实现） |
| `GET /v1/job/jobs`（分页详情） | GET | 可自动（只读，已实现） |
| `POST /v1/job`（创建任务） | POST | API 可自动；**需审批**，骨架 NotImplementedError |
| `DELETE /v1/job?id=`（取消） | DELETE | 同上 |
| 查询余量 | ？ | 总览宣称支持但**端点文档未公开**——需客服确认，暂按不可用 |
| Token 获取/续期（1 个月） | 微信客服 | **需人工** |
| 价格查询、账单明细、充值 | 网页 | **需人工，无 API** |

### 阿里云（ECS + BSS）

| 端点/事项 | 版本 | 判定 |
| --- | --- | --- |
| BSS `QueryAccountBalance` | 2017-12-14 | 可自动（只读，已实现） |
| BSS `QueryBill` | 2017-12-14 | 可自动（只读，已实现） |
| BSS `DescribeInstanceBill` | 2017-12-14 | 可自动（只读，已实现） |
| ECS `DescribePrice` | 2014-05-26 | 可自动（只读，已实现） |
| ECS `DescribeInstances` / `DescribeInstanceStatus` | 2014-05-26 | 可自动（只读，已实现） |
| ECS `RunInstances`（含 AutoReleaseTime） | 2014-05-26 | API 可自动；**需审批**，骨架 NotImplementedError |
| ECS `StartInstance` / `StopInstance`(StopCharging) / `DeleteInstance` | 2014-05-26 | 同上 |
| RAM 子账号/AK 创建、授权、充值 | 控制台 | **需人工**（一次性） |
| GPU 规格库存/抢占式价格波动 | DescribePrice 可查价；库存无承诺 | 询价可自动，容量风险需人工兜底 |

### Tripo3D

| 端点/事项 | 方法 | 判定 |
| --- | --- | --- |
| `GET /v3/account/balance` | GET | 可自动（只读，已实现） |
| `GET /v3/account/usage` | GET | 可自动（只读，已实现） |
| `GET /v3/tasks/{task_id}`（任务查询，含 credits_consumed/cost_amount） | GET | 可自动（只读，已实现） |
| `POST /v3/task/*`（生成/贴图/rig 等） | POST | API 可自动；**需审批**，骨架 NotImplementedError |
| Webhook `task.completed` / `task.failed` / `balance.low` | 推送 | 可自动（需先人工在控制台配 HTTPS 端点+保存签名密钥；接收端本期未部署） |
| API Key 创建、充值、余额提醒阈值设置 | 控制台 | **需人工** |

### 百炼 DashScope

| 端点/事项 | 途径 | 判定 |
| --- | --- | --- |
| 费用明细（按 ApiKeyID/模型/业务空间拆列） | BSS QueryBill / DescribeInstanceBill | 可自动（只读，已实现；ProductCode 待实测确认） |
| 账户余额 | BSS QueryAccountBalance | 可自动（账户级，非百炼专属额度） |
| 调用级 token 用量 | 推理响应 `usage` 字段 | 可自动（席间自记台账，estimate） |
| 百炼专属余额/资源包余量 | 控制台 | **需人工，无公开 API** |
| 2026-04-01 前历史账单 | 控制台逐月 CSV 导出 | **需人工** |
| API Key 创建、资源包购买/退订 | 控制台 | **需人工** |

### 优云智算 CompShare（D55 调研新增）

| 端点/事项 | 方法 | 判定 |
| --- | --- | --- |
| `GetBalance` / `ListUBillDetail` / `ListUBillOverview`（UBill） | GET | 可自动（只读，已实现；密钥跨 host 待实测） |
| `DescribeCompShareInstance`（含 SSH 命令/密码/时价） | GET | 可自动（只读，已实现） |
| `CheckCompShareResourceCapacity` / `DescribeCompShareGpuInventory` | GET | 可自动（只读，已实现；**库存可查，免抢号**） |
| `GetCompShareInstancePrice` / `DescribeCompShareImages` / `DescribeModelRepositoryModels` | GET | 可自动（只读，已实现） |
| `CreateCompShareInstance`（Postpay 关机停收） | GET | API 可自动；**需审批**，骨架 ApprovalRequired |
| `Start/Stop/TerminateCompShareInstance` | GET | 同上（Stop 为预算保全，审批应预授权；Terminate 须先 Stopped） |
| `CreateCompShareCustomImage`（权重持久化） | GET | 同上；存储 ¥0.008/GB/日持续计费 |
| `UpdateCompShareStopScheduler`（定时关机） | GET | 同上（预算保全） |
| 注册、个人实名（人脸）、充值、API 密钥创建 | 控制台 | **需人工**（AI 审核 ~30s，无 Pro 式开通坑） |

## 6. 司库费用审计数据模式（JSON Schema 建议）

统一 report envelope（`common.build_report()` 产出；四家口径归一）：

```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "title": "CloudGPU billing report",
  "type": "object",
  "required": ["provider", "account", "period", "items", "snapshot_hash", "generated_at", "basis"],
  "properties": {
    "provider": {"enum": ["autodl", "matpool", "aliyun", "tripo", "dashscope"]},
    "account": {"type": "string", "description": "脱敏账号/键标识，如 tripo-main、ak:****abcd"},
    "period": {"type": "string", "description": "YYYY-MM 或 ISO8601 区间 start/end"},
    "items": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["usage_kind", "quantity", "unit", "cost", "currency"],
        "properties": {
          "usage_kind": {"type": "string", "description": "gpu_hour|task|token|credit 等，映射台账 kind"},
          "quantity": {"type": "number"},
          "unit": {"enum": ["hour", "credit", "task", "token", "image"]},
          "cost": {"type": "number", "description": "人民币元；积分口径按平台换算率折算"},
          "currency": {"const": "CNY"},
          "ref": {"type": "string", "description": "task_id / instance_id / 账单 RecordID"}
        }
      }
    },
    "snapshot_hash": {"type": "string", "description": "sha256(原始响应规范化 JSON)，供司库复核防篡改"},
    "generated_at": {"type": "string", "format": "date-time"},
    "basis": {"enum": ["actual", "estimate"]},
    "source_endpoint": {"type": "string"}
  }
}
```

归一口径：
- AutoDL：`accumulate` 差分 → 单条 `usage_kind=gpu_hour, basis=estimate`（无明细 API）。
- 矩池云：暂不可自动（余额端点未公开）；手动对账后以同一 schema 人工录入，`basis=actual`。
- 阿里云/百炼：DescribeInstanceBill 计费项 → items（`PretaxAmount` 为 cost，用量字段为 quantity）。
- Tripo：usage 数组逐任务 → items（quantity=credits_consumed, unit=credit, cost=cost_amount）。

## 7. 台账 jsonl 字段定稿（司需 seq884 裁定，K-55）

**每调用一行**，写入席间本地 jsonl 台账（建议路径 `build-<task>/<seat>/ledger.jsonl`，与产物同目录树）。
必填字段（`common.LEDGER_REQUIRED_FIELDS` 为唯一权威常量，audit_check 据此校验）：

| 字段 | 说明 |
| --- | --- |
| `ts` | ISO8601 UTC 时间戳 |
| `seat` | 席位标识（如 s15） |
| `child_sess` | 子会话 UUID |
| `card` | 卡片号 `K-xx`（缺失即审计④类违规） |
| `due` | 死线 `D-xx` |
| `provider` | autodl / matpool / aliyun / tripo / dashscope |
| `endpoint` | 方法+路径（如 `POST /v3/task/animate_rig`） |
| `model` | 模型或版本（如 `v3.0-20260909`、`ecs.gn7i-c8g1.2xlarge`、`pro6000-p`） |
| `kind` | `生成` \| `贴图` \| `rig` \| `推理`；实例开机/关机行用扩展值 `实例`（见下） |
| `cost` | `{"amount": <元>, "currency": "CNY"}` 或 `{"credits": <积分>}`；两者皆知则都写 |
| `credits_account` | 计费键/池标识（如 tripo-main、dashscope-key-A；脱敏，不写密钥本体） |
| `artifact_ref` | 产物 commit/PR/文件 SHA（40/64 hex）或仓内相对路径；**无产物写 `"none"`** |
| `batch_id` | 同次试验串联 ID |
| `basis` | `actual`（平台回填实扣）\| `estimate`（提交时预估） |

示例（由 `build-nprcheck/s15/s15_calls.jsonl` 现行留痕升级）：

```json
{"ts":"2026-12-27T13:32:36Z","seat":"s15","child_sess":"3662dbb2-…","card":"K-55","due":"D55","provider":"tripo","endpoint":"POST /v3/task/animate_rig","model":"v3.0-20260909","kind":"rig","cost":{"amount":1.75,"currency":"CNY","credits":25.0},"credits_account":"tripo-main","artifact_ref":"build-nprcheck/s15/s15_rigged_model_url.fbx","batch_id":"s15-p10v5-rig-01","basis":"actual"}
```

现状提炼（规范来源）：`build-nprcheck/s12|s13` 的 `*_task.json` 与 `s13/texlab/calls.jsonl`、
`s15/s15_calls.jsonl` 已记录 op/payload/task_id/submit/final（含 credits_consumed、cost_amount）与
`approval` 字段（如 `"user seq855 option1 rig 25cr budget<=50"`）。定稿字段在其上补齐
seat/card/due/batch_id/basis 等治理维度；`approval` 建议保留为选填字段延续审批留痕。

**实例生命周期行**：开机/关机各写一行，`kind:"实例"`（对四类 kind 的扩展，待司需确认措辞）、
`endpoint` 为 power_on/power_off/StopInstance 等、`cost:{"amount":0,"currency":"CNY"}`、
`artifact_ref:"none"`、`model` 填规格；关机行是 audit_check ③类核销依据。

## 8. 用量上报规则与运行规程（seq884 裁定）

### 8.1 上报节奏

1. **回合尾汇总**：每回合结束扫本地台账，汇总一行（期间消费 ¥/积分、笔数、异常），
   **同一封信同时报司需+司库（收件人并列/抄送，禁止双发两封）**。
2. **即时插报**：单席单日累计 **> ¥20 或 > 2000 积分** → 立即插报（不等回合尾）。
3. **实例开关机**：各写一行台账，并**即时抄送司需**。
4. **日终未关机 = 违规记账**：当日结束仍有平台侧 running 实例且无正当豁免 → 记违规行并入日报。

### 8.2 额度硬顶（触线即停 + 上报）

| 维度 | 上限 |
| --- | --- |
| 单次调用/单实例单次开机 | ≤ ¥30 |
| 单席单日 | ≤ ¥50 |
| 首月累计 | ≤ ¥100 |

触线动作：停止发起新的付费调用/开机，立即上报司需+司库等待裁决。常量见 `common.py`
（`SINGLE_CAP_CNY / DAILY_CAP_CNY / FIRST_MONTH_CAP_CNY / INSTANT_ALERT_CNY / INSTANT_ALERT_CREDITS`）。
（背景原则"单次 ¥10-25 量级"仍为常态预算；¥30 是硬顶不是目标。）

### 8.3 周期汇总 report envelope（给司需/司库）

```json
{"envelope":"cloudgpu-usage-report/v1","card":"K-55","due":"D55","seat":"s15",
 "period":{"start":"…","end":"…"},
 "totals":{"cny":0.0,"credits":0.0,"by_provider":{},"by_kind":{}},
 "lines":0,"ledger_sha256":"…","alerts":[],"violations":[]}
```

`common.build_usage_report()` 从台账聚合产出；`ledger_sha256` 锁定台账版本供复核。

### 8.4 防漏报

- **无台账视为违规**：任何付费调用/实例操作若查无台账行，审计按违规处理（audit_check ①②类检出）。
- 台账只追加不改写；修正用新行（同 batch_id，basis 修正）保留审计链。
- 平台侧凭证消费（如 Tripo usage 全量）与台账定期 diff，缺口即补录+说明。

## 9. 安全红线

1. 密钥只走 env / 本机私有文件（ACL 仅当前用户）；**仓库公开，任何凭据不得入树**——
   台账 `credits_account` 只写键别名，不写密钥本体；日志/报错不回显 Authorization 头。
2. 最小权限：审计账号只读（AliyunBSSReadOnlyAccess + ECS Describe*）；操作权限审批后单独授予。
3. 按量实例**强制自动关机/预算上限**：launch 实现时必须附带自动释放/定时关机
   （ECS AutoReleaseTime / StopCharging；AutoDL 关机预案）与 §8.2 预算校验，缺一不得上线。
4. 写操作（建实例/开机/任务提交）一律先经用户审批；本骨架全部 `NotImplementedError`。
5. 矩池云 token 禁走 URL Query（会进日志）；其"http only"声明与 https 示例冲突，确认前不传敏感数据。
6. Webhook 接收端必须验签（HMAC-SHA256 + 时间窗 + Delivery 去重）后才可入账。

## 10. 遗留问题

1. AutoDL `payg_price` 单位与逐条账单缺口：审计暂用 accumulate 差分。
   **D55 趟实测记录（2026-12-28，两回合）**：
   - **元×1000 口径已两点实证**：① wallet `assets=50000`=控制台 ¥50（÷1000=元，用户侧实证）；
     ② `gpu_stock` 价格筛选二分实测 RTX 4090（neimengDC3）价格带 raw [2077,2085] ≈ **¥2.08/h**，
     与网页市场时价一致（`price_estimate` 已实现该只读询价，basis=actual）。
     `payg_price` 字段本身因 create 库存竞争未开成实例未能直测，按同口径推定（wallet/gpu_stock 均已实证）。
   - **create 错误码定稿（用户两次确认：账号权限完全够，纯粹供需竞争）**：
     wallet/balance、instance/pro/list、image/private/list、gpu_stock（非企业区）只读均 Success；
     **instance/pro/create 被拒 `BadRequest 无当前资源访问权限` = 库存竞争耗尽的误导性错误码
     （非权限、非白名单）**。此前"区域白名单/账号 Pro 权限未开通"推断作废。
     实测 75 次 create 被拒（r3 矩阵 24+r4 V100 15+r5 动态扫区 14+r6 V100 定案 36）=
     热门卡放号窗口极短/Pro 池独立于 elastic gpu_stock 口径的竞争证据；
     elastic idle>0 不等于 Pro 池有号。**AutoDL 热门卡需抢号：`scripts/cloudgpu/snipe.py`**
     （轮询 gpu_stock 30-60s→idle>0 立即 create→保底卡有货先开→预算到点退出→超价自动释放）。
     区域可造性=动态库存函数（网页侧实证西北 B 转可造）；账号网页可造组合随库存浮动
     （北京 A/B+西北 B × V100 档实证）。弹性部署 deployment 创建需企业认证（文档）。
   - **实锤：普通容器实例（非 Pro）无官方 API**（官方对比表"是否支持 API：无"），
     网页会话 token 会话绑定不可用于自动化（用户令禁用）。
   - 旧 Token 失效模式存档：HTTP 200 + `code=AuthorizeFailed, data=null, msg=登录超时，请重新登录`；
     骨架已修：所有只读调用校验 `code=="Success"`，业务错误显式抛 `RuntimeError(code/msg/request_id)`。
2. 矩池云"查询余量"端点未公开、http/https 口径冲突、Beta Token 人工发放——接入前需客服确认三项。
3. 百炼在 BSS 的 ProductCode 具体取值待首份真实账单确认（骨架按 ProductName 匹配并回读 Code）。
4. 台账 `kind:"实例"` 扩展值与生命周期行 cost=0 口径：待司需确认措辞（不影响字段结构）。
   D55 趟派工令（2026-12-28）新增 `kind:"账单"`（平台账单/webhook 行），已入 `LEDGER_KINDS`。
5. **AutoDL 双 Token 体系（2026-12-28 社区实证补充，autodl-cli/ComputeCube/autodl_control 三源交叉）**：
   - **开发者 Token**（控制台→账号→设置→开发者 Token，`aud=develop_api` JWT，长期有效）：官方开放 API 只覆盖 **余额（/api/v1/dev/wallet/balance）/ NFS / 容器实例 Pro / 弹性部署**。社区 2026-12-24 实测开发者 Token 对 balance 端点返 Success，但**对普通按量实例的市场/网页端点（/api/v1/user/machine/list、/api/v1/instance）返 AuthorizeFailed**——普通按量容器实例无官方 API，需**网页登录 Token**。
   - **网页登录 Token**（浏览器 localStorage.token，与登录会话绑定，重登即作废旧 token，约 60 天）：可操作普通容器实例（网页内部接口），但**会话绑定特性不适合无人值守自动化**（重登=静默断链，与值守持久性冲突）。
   - **弹性部署（ESD）= 企业认证功能**，非本线目标。
   - 官方 API 前提=**账号完成实名认证（个人或企业）**；未实名时 dev 端点亦可能拒。
   - 我方 D55 趟 dev 端点全拒（token 为真开发者 JWT）→ 首要嫌疑=**实名认证未完成**，次为 token 被重置。复核路径：控制台完成实名→重生成开发者 Token→`wallet/balance` 冒烟。
   - **自动化含义**：若实名后 dev API 仍不覆盖我们所需的普通按量 4090 实例，AutoDL 自动化只剩两条腿——(a) 网页登录 Token 方案（脆弱，重登失效）；(b) 改走 **阿里云 GPU ECS**（STS 已授小企鹅，全生命周期官方 API）为主力，AutoDL 降级为手动备用。D55 续趟按此优先级。
6. Tripo Webhook 接收端：**已实现** `scripts/cloudgpu/tripo_webhook.py`（stdlib：HMAC-SHA256 验签
   `t=<unix>,v1=<hex>` ±300s 时间窗 + 常量时间比较、`Tripo-Webhook-Delivery` 去重、
   `task.completed(success)` 落台账 `kind=账单` 含 `cost_amount/currency/credits_consumed`，basis=actual；
   `--selftest` 合成签名载荷自测通过：验签/去重/时间窗/落账四项）。**真实投递未验证**：端点只能在
   Tripo 控制台配置（设置→Webhooks，无注册 API；签名密钥 `whsec_…` 仅显示一次），且需公网 HTTPS URL——
   本机在 NAT 后不可达，**需公网 IP 实例侧接收**（或隧道）。D55 趟以 `GET /v3/account/usage` 轮询回填
   一行 `kind=账单`（animate_rig ¥1.75/25 积分，actual）验证 cost_amount/currency 落账路径。
7. 周期汇总 envelope 的投递通道（通道 A 信封格式）待与司需/司库定稿。

## 11. 骨架清单与用法

```
scripts/cloudgpu/
  common.py      # 接口抽象 + 台账/预算常量 + envelope 构造（stdlib only）
  autodl.py      # 余额/实例列表/状态/详情/私有镜像（只读）；写操作需审批
  matpool.py     # 任务详情/统计/列表（只读）；余额端点未公开→Unsupported
  aliyun.py      # ACS3-HMAC-SHA256 签名 + BSS 余额/账单/实例账单 + ECS 询价/实例（只读）
  tripo.py       # 余额/用量/任务查询（只读）
  tripo_webhook.py # Tripo webhook 接收端（验签+去重+kind=账单落账；--selftest 本机自测）
  snipe.py       # AutoDL 动态库存抢单（轮询 gpu_stock→idle>0 立即 create；保底卡先开；超价自动释放）
  compshare.py   # 优云智算（UCloud SHA1 签名+官方向量自测；只读含库存/询价/模型库/UBill；写需审批）
  dashscope.py   # 复用 BSS 客户端，按产品名"百炼"过滤账单
  cli.py         # 统一 CLI 入口（含 audit 子命令）
  audit_check.py # 只读四类校验（见下）
```

```powershell
# 凭据（仅示例名，勿把值写入任何文件）
$env:AUTODL_TOKEN=…; $env:TRIPO_API_KEY=…
$env:ALIBABA_CLOUD_ACCESS_KEY_ID=…; $env:ALIBABA_CLOUD_ACCESS_KEY_SECRET=…
python scripts/cloudgpu/cli.py tripo balance
python scripts/cloudgpu/cli.py aliyun billing --cycle 2026-12
python scripts/cloudgpu/cli.py autodl list
python scripts/cloudgpu/cli.py autodl price --gpu-name "RTX 4090" --region-sign neimengDC3  # 只读询价（gpu_stock 二分）
python scripts/cloudgpu/compshare.py   # UCloud 签名官方向量自测（无需凭据）
python scripts/cloudgpu/cli.py compshare balance   # 需 COMPSHARE_PUBLIC_KEY/PRIVATE_KEY（待用户注册）
python scripts/cloudgpu/tripo_webhook.py --selftest   # 无需凭据；真实运行需 TRIPO_WEBHOOK_SECRET + 公网 HTTPS
python scripts/cloudgpu/audit_check.py --ledger build-nprcheck/s15/ledger.jsonl --artifacts-root build-nprcheck
```

`audit_check.py`（只读，可无凭据运行）检出四类：
①孤儿产物（artifacts-root 下模型产物无台账行覆盖，按路径/SHA256 匹配）
②孤儿调用（台账 artifact_ref 在仓内/ git 对象库无可指对象）
③未关机实例（平台侧 running 而台账无对应关机行；无凭据自动跳过并说明）
④缺 card 字段的台账行。退出码：0=干净，1=有检出，2=用法错误。

## 12. 镜像持久化与冷启动经济性（K-56 判据输入，D55 用户令 2026-12-28）

> K-56 评估已开题：见 [k56-cloudgpu-residency-eval.md](k56-cloudgpu-residency-eval.md)
> （段A骨架）及其 [镜像经济账](k56-image-economics.md)、[30TB 库量化](k56-model-library-quantification.md)。

**核心结论：云平台自定义镜像/快照能力 = 权重持久化。** 首趟装好环境+拉完权重后打自定义镜像，
后续开机即用——冷启动代价从"小时级下载"降到"分钟级开镜像"，值守载具可行性大不同。

### 12.1 各线镜像能力与存储成本

| 线 | 镜像 API | 存储计费（闲置沉没项） | 备注 |
| --- | --- | --- | --- |
| 优云智算 CompShare | CreateCompShareCustomImage（运行中可制作）+进度查询+跨区复制 | **¥0.008/GB/日**，无免费额度，当日最大容量 | 80GB 镜像≈¥0.64/日≈¥19.2/月；30TB 公共模型库或免打镜像（待查库） |
| 阿里云 ECS | CreateImage（首趟任务书预置步骤，§3.3） | 快照存储费（按快照容量×时长，OSS 价） | 首趟结束前必做；后续 RunInstances 指定 ImageId |
| AutoDL Pro | image/save 私有镜像 | 镜像存储费（Pro 磁盘口径，待实测） | 本趟未开成，待 Pro 有号 |

### 12.2 成本模型口径（司库/司需）

- **首趟（冷启动）**：环境 ~30min + 权重 ~40min（~78GB bf16）+ 链 90min + 复核 20min。
  CompShare 4090 ¥2.15/h × 3h ≈ **¥6.5**（若模型库覆盖 TRELLIS.2/Qwen-Edit，权重段可省，
  降至 ~2h ≈ ¥4.3）；阿里云 L20 实测 **¥14.457/h** × 3h ≈ ¥43。**成本差 ~8-10 倍**。
  **L20 实测定案（2026-12-28，鹅席 DescribePrice）**：gn8is.2xlarge（1×L20 48G）按量
  时价 ¥14.457/h、4xlarge ¥15.899/h，**沪/杭/京+张家口三区域同价＝全网挂牌无区域差**
  （省掉日后区域差价询价）；**该账号无竞价/抢占池**（四区域+对照组 ecs.g6 近1h/2h/7d 全 0 行，
  接口 200 非权限拒）——阿里云 L20 只作 GPU 兜底数据，常态线走 CompShare。
  **D55 实证（2026-12-28）**：CompShare `/model` 库全命中链权重，~78GB 零下载，
  权重段 40min→~0（仅 SkinTokens 1.6GB 补拉）；4090_48G 实测 ¥3.63/h（含盘），
  首趟环境 pip ~20min 为主要冷启动代价。
- **后续趟（镜像热启动）**：开机+链+复核 ≈ 2h；CompShare ≈ ¥4.3/趟 vs 阿里云 ≈ ¥20/趟。
  **D55 首趟实测（2026-12-28）**：4090_48G ¥3.63/h，14:32→17:12（2h40m，含环境排障 ~70min），
  余额 ¥50.00→¥39.84，**实付 ¥10.16**（台账双行 actual）；链产出全齐（TRELLIS.2 网格+PBR、
  Qwen-Edit-2509 三视+头、SkinTokens 46 关节绑骨、HF 主站复核）；质量未达入树（贴图烘焙/UV
  崩坏，见 build-nprcheck/s16/comparison-report.md）。实例 Stop 保留（盘 ¥0.02/h），下趟热启动
  排障脚本已固化，预计 <30min 全链。
- **闲置沉没**：镜像存储持续计费（CompShare 80GB ≈ ¥19.2/月）——台账应记 kind=账单
  月度镜像存储行；**镜像保留/删除决策 = 月趟数 × 节省下载成本 vs 存储费**：
  每月 ≥1 趟即回本（省 40min×¥2.15≈¥1.4/趟 + 失败面；阿里云省 ~¥6.7/趟）。
  低频（<1 趟/月）考虑删镜像、用公共模型库/重拉。
- **K-56 值守载具判据**：分钟级热启动 + 关机停收（CompShare Postpay）使"按需唤醒-跑链-关机"
  值守模式经济可行；无镜像持久化则每次冷启动小时级，值守载具不成立。
  镜像存储费是值守模式的固定底噪，纳入 K-56 月度成本表。
- **D55 策略修正实证（2026-12-28 用户令）：Stop 保留实例，不 Destroy**——
  Postpay 关机 GPU 停收，环境+权重原地留存，下趟开机即用（冷启动≈一次开机，分钟级）。
  **准热备载具**成立：对比 attached 环随宿主死的痛点，保留实例=跨会话持久载具。
  **关机非绝对零费**：create 响应 `PostPayPowerOffBillingResource` 明示系统盘 ¥0.02/h
  保留计费（≈¥0.48/日≈¥14.4/月）——GPU 零费、盘小额；关机后 1-2h 余额复查实证（待补）。
  长期保留划算判据：月趟数×省下的冷启动（~20min pip+clone ≈¥1.2/趟）vs ¥14.4/月盘费，
  ≥12 趟/月纯时间回本；但**权重在 /model 公共库零下载**，冷启动主代价仅 pip/clone，
  镜像/保留的边际收益须按实际冷启动时长重算。CreateImage 降级可选（防误删/开第二台才打，
  ¥0.008/GB/日先不花）。保留实例在册登记（防遗忘）：见 trip-log `instance_retained` 行。