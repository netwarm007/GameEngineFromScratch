# K-40 D30 验收报告 — Grand Tour 天空盒线性 HDR 离线烘焙（窗机专项席）

- 任务：K-40 D30「线性 HDR 离线烘焙」成果六项验收（司需 12-28 01:11Z 函，MID b9c9347b，窗侧派席）
- 验收席（worker）：Copilot 会话 082674b9-2541-4d01-829d-38634204d918（窗机/小窗），派工账 parent=c3f037ea-9cd8-49fb-88db-d3067ad2e5f5
- 日期：2026-12-28（UTC+8 窗机）
- 被验代码基线：`netwarm007/GameEngineFromScratch` 分支 `feat/k40-hdr-skybox` tip **7773aad0**（含 9befdb7d Scene::SetEnvironment+严格加载、21760991 environment Metric、rebase 后全平台 CI 记录 0e9fb1a/7773aad，pipeline 1303/1317 各 17/17 绿）
- 说明：K-40 线二（场景级环境选择）代码在特性分支，尚未合入 master（master@20fb24d5 不含上述 commit，`git merge-base --is-ancestor` 实测）。本验收在该分支验证态上执行，与司需 12-28 定稿口径一致。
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
