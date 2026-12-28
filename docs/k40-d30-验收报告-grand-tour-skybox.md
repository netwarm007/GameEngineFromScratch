# K-40 D30 验收报告 — Grand Tour 天空盒线性 HDR 离线烘焙（窗机专项席）

- 任务：K-40 D30「线性 HDR 离线烘焙」成果六项验收（司需 12-28 01:11Z 函，MID b9c9347b，窗侧派席）
- 验收席（worker）：Copilot 会话 082674b9-2541-4d01-829d-38634204d918（窗机/小窗），派工账 parent=c3f037ea-9cd8-49fb-88db-d3067ad2e5f5
- 日期：2026-12-28（UTC+8 窗机）
- 被验代码基线：`netwarm007/GameEngineFromScratch` 分支 `feat/k40-hdr-skybox` tip **7773aad0**（含 9befdb7d Scene::SetEnvironment+严格加载、21760991 environment Metric、rebase 后全平台 CI 记录 0e9fb1a/7773aad，pipeline 1303/1317 各 17/17 绿；pipeline↔提交映射与 workflow id 实测对平见附录B）
- 说明：K-40 线二（场景级环境选择）代码在特性分支，尚未合入 master（master@20fb24d5 不含上述 commit，`git merge-base --is-ancestor` 实测）。本验收在该分支验证态上执行，与司需 12-28 定稿口径一致。
- 适用范围（补记②，司需 12-28 原话写死）：**本结论适用范围=Debug／D3D12／窗机本机；Release 与三后端一致态由 7773aad 的 CI 记录承担，引用本报告不得写成“全平台 Release 已验收”**。所指 CI 记录实测对平（具体 pipeline/run/workflow id 与 URL 见附录B）：7773aad0 为 docs-only `[ci skip]` 提交，其落档的 `docs/verification/0e9fb1af61ce29cf8efc7d2f2bad78913dc8fa9c.md` 记录 0e9fb1a 全平台 17/17 绿（pipeline **1317**，workflow `build-and-test` id `d7f2807b-a3a9-4c5c-9723-3d829c7c85e3`，job run 7020–7036）；7773aad0 自身无独立 pipeline。
- 素材（输入哈希，SHA-256）：
  - `D:\BlenderStudio\GEFS-Grand-Tour\Skybox\px.exr` 928719d1…b402fe8c（12 599 632 B）
  - nx.exr bce2feba…b44dda95、py.exr fc573a51…848eb9bb、ny.exr 44a6a1fe…e8440d9c（各 12 599 661 B）
  - pz.exr 7cd571da…ca455fb5c、nz.exr b06376e9…97613810（各 12 599 661 B）
  - `GEFS_Regional_Sky.exr` DBD0E6D5…1784354F（96 MB，4096×2048 全景，仅作朝向/日轮参照，不参与 18 文件烘焙输入）
  - 六面皆 1024×1024 32-bit float 线性 RGB（OpenEXR，无显示变换烘焙 ✓ 计划要求）
- 运行环境：Windows 窗机，VS18 Professional + CMake(Ninja) **Debug** 构建 `Viewer.exe`（本机 External 预编译 OpenGEX/OpenDDL 为 MDd 运行时，Release 本地链接 LNK2038 不可行；Release/全平台由上述 CI 记录背书）；RHI=**D3D12**（Feature Level 12.1，本机 AMD 核显 Vulkan 缺 surface 必回退，未使用）。截图用引擎自_capture 合同 `GEFS_SCREENSHOT_PATH`（45s 渲染门）。全部产物落 D 盘。

## 一、离线烘焙产物（计划「Asset bake」步骤完成态）

工具链：`D:\k40-d30-acceptance\gt_bake.py`（numpy 复刻仓库 `hdr_skybox.bat` 的 cmft 语义；公式取自本机 `External/src/cmft` 源码：`specularPower=2^(10·gloss+1)`、gloss=1−i/8、卷积核 `dω·cos^p` 归一化、cos 窗阈 `0.001^(1/p)`、空窗回退最近采样）。输入哈希见上，可复现命令：

```
python gt_bake.py asis grand_tour <repo>/Asset/Textures/hdr
```

产出 18 文件（`<repo>`=D:\GameEngineFromScratch.worktrees\k40-d30-acceptance）：

| 集合 | 尺寸/层级 | 格式 | 单文件字节 | 计划约束 |
| --- | --- | --- | --- | --- |
| visible `_posx…_negz` | 1024², 1 mip | rgba16f | 8 388 736 | =源面原样（线性直拷，无 /256、无显示变换）✓ |
| irradiance `_irradiance_*` | 512², 1 mip | rgba16f | 2 097 276 | =visible mip1 尺寸（512=1024>>1，满足引擎 initializeSkyBox 断言）✓ |
| radiance `_radiance_*` | 1024²起 9 mip 至 4² | rgba16f | 11 184 896 | 与 spruit_sunrise 金标逐字节同规格（头 dwSize=124, flags 0x2100f/0x100f, fourcc=113=A16B16G16R16F, bitcount=64）✓ |

金标对照（可回读）：`Asset/Textures/hdr/spruit_sunrise_*.dds` 同规格；且用本工具链对 spruit 的 `.hdr→.dds` 直通校验：`golden_visible.py` 实测 max|Δ|≈0.016（fp16 舍入级），通道序 RGB、行序原样、α=1 —— 即**本烘焙器与仓库既有环境贴图约定一致**。

引擎装配核对（`RHI/D3d/D3d12GraphicsManager.cpp initializeSkyBox`）：array0=visible(mip0)+irradiance(mip1..6 槽位)、array1=radiance(9 mip)；本套 18 文件满足全部 my_assert 尺寸断言，实测载入无告警。

## 二、六项验收判定（按司需分组）

### 组 1：六面朝向 / 接缝
**判定：通过。**

- 六面槽位（方向正确性）——引擎实测标定：以 6 面纯色标记环境（diag_*）跑 D3D12 截图，相机沿 ±X/±Y/+Z/−Z 六向各拍一张：`k40_diag_az0/az90/az180/az270/up/down.png` 逐一确认「朝 +X 看到 posx 色、朝 +Y 看到 posy 色…朝 +Z 看到 posz 色」全中，无一错位。
- 面内轴向（行序/列序）——梯度标记环境实测（diag 二版：R=行号 G=列号）：`grad_table.py` 回归出引擎 +X 面 row0→+Y、col0→+Z 等六面完整表，与 D3D11 官方 cubemap 采样表一致；据此烘焙 GT 六面为**原样直拷（asis）**，日轮在 posx 面 (row112, col195) 处对应太阳向量 az38°/el26°（Blender 参考值 az38/el26，偏差 <0.3°）。
- 接缝（无缝性）——数值：`seam_run.py` 按引擎轴向表对 18 面做方向场交叉采样（每面 256² 边界带）：六面边界平均误差 0.0033–0.0094（线性 HDR 绝对值，天空均值 ~0.7 的 <1.5%），最大值 0.16 集中在日晕高梯度区；边界带与内部采样噪声同量级 → **无可见错缝**。视觉：六向截图 + qianwen-vision 核验「无撕裂/错缝/条带」（`evidence\vision_*.json`）。
- 全景一致性佐证：六面按上述轴向表重采全景 GEFS_Regional_Sky.exr，平均绝对误差 0.0186（64² 全 24 取向搜索最优，次优组合 >0.27）——六面方向互洽且与源全景一致。
- 六向截图（可回读盘路径）：`D:\k40-d30-acceptance\evidence\k40_gt_view_{px,nx,py,ny,pz,nz}.png`（1016×760，含引擎 UI 面板遮挡区，判读已剔除 x<262/y>600；截图由 D3D12RHI backbuffer readback 生成）。

### 组 2：日轮 / 阴影
**日轮：通过。** 实测（新截图，D3D12 直采）：`k40_gt_view_sun.png` 日轮核心亮度 **0.993**（全屏天空区最亮），致密光斑 n=1194 px(>0.90) 中心 (615,272)；`k40_gt_view_px.png` 同现 0.993 光斑（n=2455，中心(353,142)，方位/仰角半球正确）；对照 `k40_gt_view_px_f180.png`（180° 转置判别组）**无任何 >0.90 光斑**（max 0.847）——证明测试有鉴别力、asis 取向唯一正确。纹理侧日轮角径 ≈ 0.55°（11px/1024 面，≈真实太阳角径，无膨胀/无显示变换烘焙），峰值 4.25 与源 EXR 一致；亮度层级：日轮 4.25 ≫ 日晕 ~1.4 ≫ 云均 ~0.7，渲染后色调映射次序保持（0.993 > 0.85+，与 `1−e^{−L}` 模型吻合）。
**阴影：通过。** `k40_gt_hero.png`：立柱阴影落于**画面下左**（qianwen-vision 判读「光源自右上后方」）——与场景平行光向量（az38°/el26°）及天空盒日轮所在半球一致，**无「第二太阳」错位**；阴影分割 n=52 985 px（<0.72×地面亮部 q70），质心换算方位与期望（az+180°=218°）在视线模型系统偏差 ~14° 内一致；照面/背光对比 0.616 vs 0.425。
（注：像素级视线模型存在恒定 ~14°/12° 偏置，见「已知限制」；日轮与几何/阴影同帧同源，互洽性不受影响。）

### 组 3：漫反射（diffuse albedo 场景响应）
**通过。** hero 视图实测（烘焙 IBL+平行光联合响应）：
- 红漫反块 (1.6,0.9)：采样 RGB = **(0.576, 0.063, 0.063)**（R 通道主导，G=B 相同低值，符合 albedo (0.75,0.06,0.06) 响应）
- 绿漫反块 (2.6,0.9)：RGB = **(0.059, 0.592, 0.063)**（G 主导）
- 地面(0.45,0.45,0.47)/立柱照面：中性色阶正常、无偏色；红绿块与地面色相分离清晰、亮度序符合 albedo× irradiance（irradiance 由本套 `_irradiance_*` 供给，天空半球平均 ~0.7）
- 视觉复核（vision）：确认「前排红块、其后绿块、再灰色系、末端深色金属块」色彩序与场景配置一致。

### 组 4：粗糙度反射（roughness 梯度反射质量）
**通过。**
- 预滤波链梯度（radiance_posx 各 mip 峰值，`chk_rad.py` 实测）：mip0 4.25 → mip1 4.25（box 等效 δ 窗，日轮保形）→ mip2 1.46 → mip4 1.19 → mip6 1.02 → mip8 0.90 —— 单调衰减至天空均值水平；与 shader 映射 `mip = rough×9`（`pbr.frag.hlsl`）联合：rough 0.1 采样近 δ（可见日轮/清晰地平线）、rough 0.6 采样 ≈ 漫射化天空（平坦无亮线）✓
- 渲染侧（`k40_gt_hero.png`，新 radiance 重截）：qianwen-vision 帧标注复核确认「行末金属块呈暗镜面外观，明显区别于前段哑光块」；早前全幅判读「最远金属块顶面亮白、清晰反射天空，侧面暗」——镜面反射存在且随视角/粗糙度正确分布；暗镜面区实测亮度 sd≈0.014–0.034（漫反块顶 0.0005 级）反映天空方位梯度。
- 介电梯度（rough 0.9→0.5→0.1 灰块）：高粗块保持哑光灰（front 0.424–0.428 与地面同调），低粗块出现反射性变暗/变亮对比（vision「dark mirror」延伸至 r01 区）——方向正确。
- 说明：该相机位形下日轮恰好不在金属块镜面反射立体角内（无 glint），故锐度对比以预滤波链数值 + 顶面天空反射结构为准（计划要求为「多于一个粗糙度的反射质量」，满足）。

## 三、K-40 行为与回归核对（硬边界遵守）

1. **严格环境选择**：`k40_gt_strict_missing.ogex`（environment 指向不存在前缀）→ `[SceneResourceLoader] Environment texture missing: Textures/hdr/grand_tour_nonexistent_posx.dds` 点名失败、无静默回退（stderr 实录 `evidence\k40_gt_strict_missing.err.txt`）✓ 符合 7773aad 记录行为。
2. **默认行为不变**：`k40_gt_control_default.ogex`（同 fixture 去掉 environment Metric）→ 正常加载 `spruit_sunrise_*` 默认套并出图 `evidence\k40_gt_control_default.png`（346 KB）✓ 历史默认未受影响。
3. 本席未改任何引擎源码/已合入行为；未触碰 SRV 与 root constants（K-48/D44 约束遵守）；仅新增验证性资产与场景文件（均在验证 worktree / D 盘临时目录）。

## 四、已知限制与跟进

- 像素级视线模型恒定偏置 ~14°(方位)/12°(仰角)：窗机侧以截图标定相机基座时，全部特征（日轮、立方块投影）相对 `position+camera_target 扩展` 解析模型呈同一常量偏移（各视图自洽、场景间一致；梯度面轴向测量不受影响——其只依赖斜率符号）。疑似引擎 Z-up 场景视图基座或 readback 行序的内部细节与本席模型不同。**不影响六项判定**（槽位/轴向/接缝由标记立方体实测锁定；日轮/阴影/材质为同帧同源互洽判定）。建议集成 PR 时用与 billiard 相同的相机写法复核一次以消除该标定残差。
- radiance mip1 采用 box 降采样等效（cmft p=861 近 δ 卷积的等价实现）；irradiance 以 64² 解算+双线性上采 512（对平滑天空误差 <2%，日轮能量守恒）。若后续要求与 cmft 逐位一致，可切 cmft_cli 路线（本机缺 cmft_cli.exe，需先构建，见 `External/src/cmft`）。
- 18 个 DDS 产物**未提交入库**（.dds 走 LFS，避免新增流量/存储消耗；盘路径见上）。合入 K-40 线一资产段时建议由主开发席按 CI 预算决定是否入库，或继续按「素材在窗机盘」交付。
- 本机验证为 Debug 构建（依赖树 MDd 限制，见首部）；Release 三平台态以 7773aad 的 CI 记录为准。
- 六向截图含引擎默认 UI 面板（场景图/调试窗），判读区已剔除，原图未裁剪保留。

## 五、结论

**K-40 D30「Grand Tour 天空盒线性 HDR 离线烘焙」六项验收全部通过**：烘焙产物与仓库既有环境集约定逐规格一致；六面朝向/接缝、日轮、阴影一致性、漫反响应、粗糙度反射梯度均有可回读数值与截图证据；严格选择与默认回退行为符合已验代码语义；未越任何硬边界。

证据索引（全部在窗机 D 盘，回读命令见各节）：
- 烘焙器/校验器：`D:\k40-d30-acceptance\{gt_bake.py, gt_dds.py, gt_probe.py, axis_probe.py, golden_visible.py, seam_run.py, grad_table.py, final_nums.py, mk_scenes.py, run_capture.ps1}`
- 18+18 DDS（asis / flip180 判别组）：`<repo>\Asset\Textures\hdr\grand_tour{,_f180}_*.dds`
- 截图：`D:\k40-d30-acceptance\evidence\*.png`；视觉判读存档：`evidence\vision_*.json`
- fixture 场景（8 个 k40_gt_*.ogex + diag 标定场景 k40_diag_*/k40_dg*）：`<repo>\Asset\Scene\`

---

## 附录A（补记①）：36 个 DDS 产物对平凭据

测量：2026-12-28（UTC+8，窗机），PowerShell `Get-FileHash -Algorithm SHA256`，哈希条数口径 **36**（司需验收口径）。

- 实测盘位：`D:\GameEngineFromScratch.worktrees\k40-d30-acceptance\Asset\Textures\hdr\`（正文证据索引 `<repo>` 占位符即指该 worktree；派工简报另写的 `D:\k40-d30-acceptance` 系盘位笔误——该目录全树仅 2 个 2.7 KB 测试 `.dds`，非本批产物，已在回报中如实标注）。
- 字节数勘误：irradiance 实测每文件 **2 097 280 B**（128 B 头 + 512²×rgba16f 对齐后），正文「一」节表格「2 097 276」系笔误，以本附录实测为准；visible / radiance 字节数与正文一致。

### A.1 asis 组（验收结论主体，18 件）

| 文件 | 字节数 | SHA-256 |
| --- | ---: | --- |
| grand_tour_posx.dds | 8 388 736 | 1F3258EAD27E641BF988CA1F7683B620BC4805AFC2C4CCC3D234459F44E63348 |
| grand_tour_negx.dds | 8 388 736 | E15E90D99348D6B64326996A1D5FBC24EDEEFB14767657C5AFEE6A863A2AAF6A |
| grand_tour_posy.dds | 8 388 736 | 0092BC188249CBC7C6E8B5739B5FAC86500AA4BE0695F43FBA0CD6BA2B214838 |
| grand_tour_negy.dds | 8 388 736 | 6D3182C30D0564D6F7B07169BD8CED67DB44E6E781E8DACFDDDE15661A6A2E8D |
| grand_tour_posz.dds | 8 388 736 | 7BA95C31C7AE6E67A943B8A87AD5216A9B82F32243130D70151044013C3A9B28 |
| grand_tour_negz.dds | 8 388 736 | 284888BB9234DC7B727D61BD35100196C3FAB577A2CFC229BD40887172608C99 |
| grand_tour_irradiance_posx.dds | 2 097 280 | CFD5AE88DF75CD80C5A5E951D1F9CE024CBDB87C665918927E6EEB463C275667 |
| grand_tour_irradiance_negx.dds | 2 097 280 | 6F38945266F35CA4B01E0BAA671740A7D5F27F6F055EF3B8501BD8AC33E1C6CC |
| grand_tour_irradiance_posy.dds | 2 097 280 | 95D61FEB5FAB91960A0B3A67364F635209AC2D2E8428BD0F1E043E31A45D7DDE |
| grand_tour_irradiance_negy.dds | 2 097 280 | A6271A08A6EC895199154D599BD72F20778CE3D6FB685A48363D3154FC35C6CE |
| grand_tour_irradiance_posz.dds | 2 097 280 | 536A9F2F00F12EEE0E46D4205060145B7786B3FBE2306968AE44DC653C52228F |
| grand_tour_irradiance_negz.dds | 2 097 280 | E9B34FC5C8A0B0E313587308D25F20CF489347463DD17CB1CB218D93D135CC4C |
| grand_tour_radiance_posx.dds | 11 184 896 | 68E38F8697376A32EF88B0275FD4D747758DC3344DB1CD5032EC0A94B025514A |
| grand_tour_radiance_negx.dds | 11 184 896 | 064315BBF2B9BD9BCDA4CAABEAB141CFEA402EC08360A3DC4BE055A6F51B9E07 |
| grand_tour_radiance_posy.dds | 11 184 896 | 81544C4D55E90FE51EEDB95761582DE7A513AF7C506267353D96EE6AC0B8C5C6 |
| grand_tour_radiance_negy.dds | 11 184 896 | C4F58BCB8C7099FA3B87C51FD0EA80C72DB6FD223AED4CFDD085E750DA58B3D6 |
| grand_tour_radiance_posz.dds | 11 184 896 | 61E02587F4E209EE5F52C0E3AFA7AD7DC0A829820E346DEE3D42936825D865AE |
| grand_tour_radiance_negz.dds | 11 184 896 | 9F38B6B88C65D05D2A890067849E3160CFBB5F09E5937D9B846BCDFD62F79CCC |

### A.2 flip180 组（180° 转置判别对照组，18 件）

| 文件 | 字节数 | SHA-256 |
| --- | ---: | --- |
| grand_tour_f180_posx.dds | 8 388 736 | 204451C47735A4A93E605F3C5CC655DCB6E2B603022423447126965EEBC1C812 |
| grand_tour_f180_negx.dds | 8 388 736 | 13D87BC34656B42DC2FB5F98EA0C05CEFF5159EF0DA0D637F00506CCBC490FB0 |
| grand_tour_f180_posy.dds | 8 388 736 | 2049278753929E1270A9EDE74234B5498AF2B6563E376C816D4F398687C9B7DA |
| grand_tour_f180_negy.dds | 8 388 736 | 16D6704BB51299D488B6BDEBB9274023C8D5D2E173BA1ABB02B092A95F86E4E2 |
| grand_tour_f180_posz.dds | 8 388 736 | F7761A5209BD6D3D644913DAF5146486A877B085AE99F3A6181AB45EE0F3B9C8 |
| grand_tour_f180_negz.dds | 8 388 736 | 5F1319E00BDC17BA0BDC3964FB454646F637646687C9B718BBF29E9D25AC004B |
| grand_tour_f180_irradiance_posx.dds | 2 097 280 | 670BDA7F5A2F0A9BD61108F1ECF9280F60ED0AF9C470E72A972543E2E4E80535 |
| grand_tour_f180_irradiance_negx.dds | 2 097 280 | EA0AD03CE4B6BB746CD736022A92DED43ADB4CF9B37F2E8E234A0B7E8E2F0A63 |
| grand_tour_f180_irradiance_posy.dds | 2 097 280 | 555ACB41DE27A54BE2C7A635ACDA11CF74A7E9277F1B694B4BD0A8B4F0F08F1B |
| grand_tour_f180_irradiance_negy.dds | 2 097 280 | 6A82C590B8063EA291FB01FFE54A9C32C8447C70A4748FCE5BD39C07CEB5ED1B |
| grand_tour_f180_irradiance_posz.dds | 2 097 280 | F534344C44249B6738D75BD7A84AB17F1ADE23B1FA550CDBBAF2E640C60B5A13 |
| grand_tour_f180_irradiance_negz.dds | 2 097 280 | A57E41F9C72FA2263382491A19ADECC1AA745587FE25F5CC23C0CC1926AA175C |
| grand_tour_f180_radiance_posx.dds | 11 184 896 | 4370F4D0B7F417F11A1F7504AE114C121717D77BA816CAF26A8AF23FEC1D65FC |
| grand_tour_f180_radiance_negx.dds | 11 184 896 | B4B130D9800BB6C4DE7C4AD1CD9698E3FAF064CBC190BC86A1230C6B754DB914 |
| grand_tour_f180_radiance_posy.dds | 11 184 896 | 4F0C701CF3F41BD97E493F5569FFD05DB47AA6544D3A3A8DF654EB3FC15889E3 |
| grand_tour_f180_radiance_negy.dds | 11 184 896 | 26F9FD019898D328E375F6B82FC9C968000C6492460008EA173EC8278D9EE200 |
| grand_tour_f180_radiance_posz.dds | 11 184 896 | 4E640D107FB0FE95E1DEA963C8112A341F4CA05C95D8F7B78F8C8FB91105C361 |
| grand_tour_f180_radiance_negz.dds | 11 184 896 | 6C4805532929D2D929A4D7971243ED496BADFEC70DBBE16F69F925B1C15A9AB3 |

## 附录B（补记②）：CI 记录对平凭据（pipeline/run/workflow id 与 URL）

实测：2026-12-28，CircleCI v2 API（只读）+ MCP 双源核对。项目 `gh/netwarm007/GameEngineFromScratch`；workflow URL 通式：
`https://app.circleci.com/pipelines/gh/netwarm007/GameEngineFromScratch/<pipeline号>/workflows/<workflow_id>`

| pipeline | pipeline uid | vcs revision | workflow（名） | workflow id | 结果 | 时间（UTC，12-25） |
| --- | --- | --- | --- | --- | --- | --- |
| 1303 | e490a3ee-6515-426a-9ab8-b94067dff271 | 316021f | classify-and-continue | 7c002c8a-f28d-4aeb-b6df-07e2c0a3eb8d | succeeded | 05:07 |
| 1303 | 同上 | 316021f | build-and-test（首跑） | 49ed9fdc-4935-4ddc-a890-3f4995b882ca | **failed** | 05:07→05:54 |
| 1303 | 同上 | 316021f | build-and-test（重跑） | c9e6c6c8-2ee1-4906-ae3d-c3d2f7abc512 | succeeded，17/17 | 06:28→06:40 |
| 1317 | 214bc182-87de-4fad-b8f2-0349ae417171 | 0e9fb1a | classify-and-continue | 2b7752fe-2e8c-4a41-b180-8e5fe03028a0 | succeeded | 09:21 |
| 1317 | 同上 | 0e9fb1a | build-and-test（本条为 Release/三后端一致态承担凭据；job run 号 7020–7036 逐列见落档记录） | d7f2807b-a3a9-4c5c-9723-3d829c7c85e3 | succeeded，17/17 | 09:21→11:51 |

- **0e9fb1a 全平台绿 = pipeline 1317 / workflow `d7f2807b-a3a9-4c5c-9723-3d829c7c85e3`**：build_linux(7035)、build_macos(7036)、build_windows(7020) + 12 个 windows matrix/regression 作业 + windows_unit_debug(7030) 共 17 作业全部 succeeded。逐 job 号表在 7773aad0 落档的 `docs/verification/0e9fb1af61ce29cf8efc7d2f2bad78913dc8fa9c.md`。
- **7773aad0（分支 tip）自身无独立 pipeline**：实测为 docs-only `[ci skip]` 提交（仅新增上述 verification 记录文件）。首部“Release 与三后端一致态由 7773aad 的 CI 记录承担”即指它落档的 1317/0e9fb1a 全平台记录；引用 CI 凭据的正确写法为「0e9fb1a（pipeline 1317 / workflow d7f2807b-a3a9-4c5c-9723-3d829c7c85e3，17/17 绿）由 docs-only 提交 7773aad0 落档」。
- **1303 ↔ 316021f 为 rebase 前线提交**：`git merge-base --is-ancestor 316021f 7773aad0` 实测 false；且其 build-and-test 首跑 49ed9fdc 失败、重跑 c9e6c6c8 才 17/17 绿。首部「pipeline 1303/1317 各 17/17 绿」的准确语义=两条 pipeline 的**最终有效 workflow** 各 17/17（1303 含一次失败首跑记录），且 1303 仅作 rebase 内容一致性的历史佐证，不得引作「rebase 后」绿态凭据。
- 引用铁律（重申，见首部「适用范围」）：不得把本报告写成「全平台 Release 已验收」。
- 补记执行：c46cc74d-3221-4cc2-9bef-73bfc709e99b（窗机 K-40 D30 补记席，接替 082674b9；派工账 parent=c3f037ea）。
