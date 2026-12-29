# K-56 优云 30TB 预下载模型库量化方案（段A：账面+核对清单+实测方法设计）

> 状态：方案定稿待段B执行 ｜ 已知输入：D55 实测 78GB 零下载（`/model` 全命中）+
> 公共库目录清单快照 651 条目（paste-1798439601923.txt，2026-12-28 14:33 抓，存执行席会话目录）
> 关联：[stablegen-license-audit.md](../verification/stablegen-license-audit.md)（白名单唯一事实源）·
> [K-56 评估骨架](k56-cloudgpu-residency-eval.md)

## 1. 事实基线（已证）

- 挂载点 **`/model`**（UPFS fuse 只读；目录清单页写 `/models`，实际单数——D55 实证）。
- 区域支持逐条目不同（清单每行"已支持：华北一C、上海二A、华北二A"等字段）——**选区必须对齐**，
  cn-wlcb（D55 所用区）在快照行未直接出现，段B需以 `DescribeModelRepositoryModels` API 核对区域字段口径。
- D55 实际链路挂载方式（`extra_model_paths.yaml`，build-nprcheck/s16/model_paths.sh）：
  `/model/ModelScope/Comfy-Org/{TRELLIS.2, Qwen-Image-Edit_ComfyUI/split_files, Qwen-Image_ComfyUI/split_files, marigold-v2-0}` + `/model/comfyui/models`。

## 2. 白名单 × 公共库核对清单（许可红线优先于省事）

审计白名单四件（license-audit 横幅版）逐一对照目录清单与 D55 实际加载文件：

| 白名单件 | 审计依据（HF） | `/model` 清单命中 | D55 实际加载 | 核对状态 |
| --- | --- | --- | --- | --- |
| TRELLIS.2 | Comfy-Org repack `mit`@af44b45f；权重 trellis_2_bf16.safetensors | `/model/ModelScope/Comfy-Org/TRELLIS.2`（13GB）✓ 另有 microsoft/TRELLIS.2-4B（15GB） | extra_model_paths 挂 Comfy-Org/TRELLIS.2 的 diffusion_models+clip_vision+vae | **路径✓ 哈希待验** |
| Qwen-Image-Edit-2509 | `apache-2.0`@d3968ef9（基座）+ Comfy-Org repack | 清单有 Qwen-Image-Edit_ComfyUI（211GB 全 repack）、2511 系、GGUF 系、nunchaku 2509 | trip-log：base=`qwen_image_edit_2509_bf16`+Multiple-angles LoRA（红线：非 Qwen Image 2.1） | **版本名✓ 载体路径待查**（2509 文件名在 repack 内具体路径+哈希） |
| Marigold V2 | Comfy-Org repack `apache-2.0`@cdf9810f | `/model/ModelScope/Comfy-Org/marigold-v2-0`（25GB）✓ | 挂载 loras/vae/embeddings/diffusion_models | **路径✓ 哈希待验** |
| SkinTokens | VAST-AI/SkinTokens `mit`（grpo_1400.ckpt、skin_vae last.ckpt 共 ~1.6GB） | **目录清单无命中** | hf-mirror.com 补拉 1.6GB（D55 证可行） | **库缺口确认**：不在 30TB 库，走补拉+哈希登记 |
| （黄牌随附）DINOv3 | Meta gated，权重不入树，输出可用 | 非独立条目；Comfy-Org/TRELLIS.2 repack 的 clip_vision 或含 dino_v3_vit_l | TRELLIS.2 必经 encoder | 段B列 `clip_vision/` 目录清单，确认文件名；**权重严禁拷出入树** |

⚠️ 镜像库=ModelScope 同步仓，**revision 与 HF 主站不保证逐 commit 一致**（审计横幅同理要求主站复核）。
"路径命中"≠"许可等价"——**必须文件级 sha256 对白名单后才可采信**（下表 §4 步骤 3）。

## 3. "库取用 vs HF 拉取"实测方法（段B 跑一个大权重计时+流量）

选样：**marigold-v2-0 最大单文件**（≈10–20GB 级，够盖计时误差；库命中+HF 同源可双测）。

1. **冷/热两轮库读**：`time cat /model/.../<big>.safetensors > /dev/null`；第二轮验 page-cache 效应；
   记录 wall-seconds → MB/s（UPFS 无本地页缓存时两轮应接近，若差异大注明 fuse 缓存）。
2. **流量证据**：测前/测后 `cat /proc/net/dev`（eth0 rx_bytes 差）——库读应≈0 外网流量；
   HF 对照组：`curl -o /dev/null` 拉 hf-mirror 同文件，记录耗时+rx_bytes，得带宽与"下载等价分钟数"。
3. **等价性验证**：`sha256sum` 库文件 vs HF blob（`/api/models/.../tree/main` 的 sha 或下载件比对）
   ——一致则白名单哈希直接适用；不一致则记 revision 差，该件按"未审计件"处理禁用。
4. **判定式（进 K-56 结论）**：库读 ≥200MB/s 且哈希一致且区域支持 → 打镜像/囤盘需求消失，
   持久化仅剩环境段（见 [镜像经济表](k56-image-economics.md) §2 足迹 ≤10GB 情形）；
   库读 <50MB/s 或 fuse 抖动 → 回落"关机保留/打镜像"路线。
5. 顺手项：`du -sh /root/ComfyUI`（环境足迹，填镜像经济表 §5）；`ls /model` 顶层与
   `DescribeModelRepositoryModels` API 对照（快照 651 条目 vs API 全量+区域字段，存证 build-nprcheck/k56/）。

## 4. 量化输入汇总（账面）

- 目录清单规模：651 条目；StableGen 链路白名单需 5 件（含 DINOv3 附随），**现命中 4/5**
  （SkinTokens 缺口，补拉 1.6GB/趟已证）。
- 若段B哈希核对全过：后续每趟下载面 ≈ 1.6GB×~1min(hf-mirror) + 输入图 ≈ **零权重下载趟**成立。
- 30TB 库不可依赖面：ModelScope 同步滞后（新版发布窗口）、区域覆盖差异、许可 revision 漂移——
  全部收敛到 §3 步骤 3 的哈希纪律，**不省这个事**。

## 5. 风险与红线

- 公共库任何文件**未经哈希对白名单不得入树**（许可红线优先于省事，audit 纪律不变）。
- `/model` 只读——不得在库路径上写/删；工作副本一律拷 `/root`（段B计时勿用 dd 写库）。
- 快照清单为 web 页文本（GBK 转写乱码），正式对账以 API `DescribeModelRepositoryModels` 为准（段B留证）。
