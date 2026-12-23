# 建模助手（Catalyst Builder Agent）

> **当前版本：v2.6.0**（2026-12-23）｜专注表面催化结构建模、模型审查、吸附构型构建与数据/格式/非晶构建的本地 PySide6 + 3Dmol 桌面应用，无 Web 服务器，配置仅保存在本机 `config.ini`。**CHGNet 计算仅在用户明确要求时启动，否则只生成/检查/保存模型；不确定的关键参数可通过会话内交互式问题组件确认后继续。**
>
> 仓库：<https://github.com/moyulyy/buildmodel-only> ｜ 发布：[v2.6.0](https://github.com/moyulyy/buildmodel-only/releases/tag/v2.6.0)

建模助手是面向计算化学 / 表面催化建模的**本地桌面智能体**：Python + PySide6 原生窗口 + 内嵌 3Dmol 3D 视图（`QWebEngineView` + `QWebChannel` 进程内桥接，**不启动任何 Web 服务器**）。左侧「文件 / 会话」分段面板、中间 3D 结构视图、右侧「智能体」消息流对话；既可用中文自然语言驱动 LLM 智能体自动调用工具，也可用顶部菜单栏「构建 / 编辑」图形对话框逐步操作，还内置**离线命令模式**。

**功能范围**：建模与审查（切晶面 / 超胞 / 晶格 / 吸附 / 原子编辑 / 异质结 / NEB 插点 / 水盒子 / 分子生成 / 模型审查 / 几何测量 / 成键分析 / 对称性 / 结构对比 / 计算路径）＋ **吸附构型构建智能体**（对称性不等效位点识别、吸附物单位点/多位点结合模式遍历、尽可能全面且多样化的吸附构型库、空间结构拓扑校验与近似重复构型归并、候选库浏览与侧车元数据恢复；**只生成模型，不自动触发计算**）＋ **交互式提问确认组件 `ask_user`**（会话内单选/多选/自定义输入问题卡片，用户确认后自动继续后续步骤）＋ **COD 在线 CIF 检索**（补充 MP 库找不到的 CIF）＋ **本地补充结构库**（`data/CoRE-COFs_1242-v7.0`、`data/Crystal_structures-master`）＋ **结构格式互转**（CIF / POSCAR / XSD / CAR / ARC / XYZ / PDB）＋ **三个 CHGNet 计算器工具**（固定晶胞弛豫 `chgnet_relax`、变胞体相优化 `chgnet_bulk`、单点能 `chgnet_single_point`，默认弛豫力收敛 `fmax=0.05 eV/Å`，内置运行器不引用外部路径；**仅用户明确要求使用 CHGNet 时才启动，否则工具层阻止计算、只生成/检查/保存模型**）＋ **非晶结构构建智能体**（五段首尾连接熔融-淬火 CHGNet AIMD 协议，温度/步长/步数等参数均可自由修改；非 dry_run 同样仅明确要求时提交）＋ **RDF 径向分布函数工具**（支持立方/非立方任意周期晶胞 PBC，用于评估非晶状态）。不包含振动频率/ZPE-TS、NEB 能垒、能量台阶图、结构出图、写报告、知识库与语音输入。

---

## v2.6.0 主要更新（会话内交互式提问确认组件）

- **新增 `ask_user` 交互式提问工具**：当关键参数不明确、存在多种合理方案或需要用户拍板时，智能体调用 `ask_user` 在会话消息流中插入**结构化问题卡片**（而非只发文字提问后停下）：
  - 一次支持 1–6 个问题；每题可设置 `question` / `header`、`options`（含选项说明）、`multiple`（单选/多选）、`allow_custom`（其他/自定义输入）、`required`（必答/可选）、`default`（默认选中）、`placeholder`；卡片可带 `title` / `reason`、`confirm_label` / `cancel_label`、`allow_cancel`。
  - 工具返回 `pending_interaction` 后本轮暂停，`ChatPanel` 移除占位工具卡并显示 `QuestionBlock` 交互组件；输入区保持停止按钮可用。
  - 用户提交后，答案（`answers` 列表 + 可读 `summary`）作为 `ask_user` 工具结果写回 LLM 历史，**自动继续执行后续建模/审查/保存步骤**（`_run_tool_at(idx+1)` → 后续工具/下一轮 LLM），不会重复提问或卡住；若用户点击取消或停止，本次执行结束并标记已取消。
  - 问题/回答作为 `type="question"` 事件写入会话：支持会话保存/恢复回放（已回答只读显示；历史中未回答的问题标记失效，避免无上下文的伪继续）、会话 Markdown/JSON 导出与全文搜索；已回答答案也会进入任务锚点/进度台账。
  - 已加入计划模式只读工具集合（计划阶段也可用组件确认关键信息）；统一主控/确认计划提示词明确要求：**关键分歧无法合理默认时用 `ask_user` 确认，用户提交后直接继续后续步骤；常规可默认步骤不要滥用提问**。
- GUI 增加 `QuestionBlock` 交互卡片（单选/多选/自定义输入/必答校验/默认选项/按钮状态），欢迎页/帮助/关于同步说明。
- 测试增至 **69 项**，全部通过；新增 `ask_user` 规范化/非法输入/计划模式放行测试，以及离屏 Qt 集成测试（弹出卡片→选择/多选/自定义填写→提交→答案写入工具历史→自动继续下一轮；取消/停止；会话回放与 Markdown 导出）。工具总数 **73 个**，智能体 **8 个**；`python main.py --check` 与 GUI 离屏 smoke 通过。

---

## v2.5.0 主要更新

- **CHGNet 严格显式授权（未明确要求则绝不启动计算，只生成模型）**：
  - 工具层新增启动守卫：`chgnet_relax` / `chgnet_bulk` / `chgnet_single_point` 与 `build_amorphous_structure`（非 `dry_run`）只有在 `controller.chgnet_explicit_request` 为真时才允许提交；否则直接返回“已阻止启动 CHGNet 计算：本次任务未明确要求使用 CHGNet……当前仅生成/检查模型”，不会调用 `ChgnetJobManager` 或启动子进程。
  - `ChatPanel` 根据当前用户消息识别明确计算意图（`CHGNet` / 弛豫 / relax / 结构优化 / 单点能 / 受力 / 应力 / 变胞 / 体相优化 / 非晶 / AIMD / 熔融 / 淬火 / 吸附能 / 结合能等）；普通建模/枚举/审查消息不赋权；计划模式确认执行时沿用制定计划时的明确计算意图；`plan_amorphous_protocol` 与 `build_amorphous_structure(dry_run=true)` 仅规划不启动计算，始终可用。
  - 统一主控/确认计划提示词、CHGNet 工具描述与 README 同步强调：生成/枚举吸附构型后**只输出模型与静态拓扑/审查结果，绝不自动追加 CHGNet 预筛、弛豫或能量排序**；用户只要求模型时不要启动任何计算。
- **候选库浏览与侧车元数据自动恢复（仍然只生成/查看模型，不触发计算）**：
  - 新增只读工具 `list_adsorption_candidates`：读取 `enumerate_adsorption_configurations` 输出目录的 `summary.json`（省略目录时自动选择 `adsorbates/*/summary.json` 中最新生成者），按 `mode` / `priority` / `site_label` / `only_valid` / `limit` 筛选，返回候选表（ID、位点、锚定原子、高度、方位/roll、优先级/评分、接触数、约束/拓扑状态、文件路径）与生成/校验/去重摘要；已加入计划模式只读工具集合，不启动任何计算。
  - 新增核心模块 `app/core/candidate_meta.py`（`load_candidate_meta` / `candidate_to_adsorbate_entry` / `candidate_doc_meta`）：通过 GUI 或 `open_structure` 重新打开候选文件时，自动读取同名 `.meta.json` 侧车（缺失时回退父目录 `summary.json`），恢复 `adsorbates` 元数据（吸附物原子序号、位点、锚定原子、高度、优先级、candidate_id 等），使 3D 高亮、`audit_model`、`analyze_structure_topology`、`deduplicate_adsorption_configurations` 仍能直接识别该候选。
- **拓扑校验阈值可配置**：`analyze_structure_topology` 新增 `surface_min_factor`（表面接触合理下限，默认 0.85×共价半径和）、`internal_min_factor`（吸附物内部键长下限，默认 0.75×）、`penetration_tolerance`（允许最低原子低于表面顶层平面的深度，默认 0.30 Å，0–3），并在结果/报告/数据中返回实际阈值；强金属–氧/多重键体系或不同表面起伏可按需调整，无需改代码。
- **测试与回归**：测试增至 **67 项**，全部通过；新增 CHGNet 显式授权守卫（未授权阻止、dry_run 豁免、意图识别）、候选库筛选/自动定位与侧车元数据恢复、可配置拓扑阈值（表面/内部/穿入）测试。工具总数 **72 个**，智能体 **8 个**；`python main.py --check` 与 GUI 离屏 smoke 通过。

---

## v2.4.0 主要更新

- **单位点方位角采样与化学合理性优先级**：`enumerate_adsorption_configurations` 新增 `azimuth_angles`（默认 `auto`：非线形多原子分子绕表面法向采样 `0/90/180/270°`，双原子/线形分子用 `0`；也可显式如 `"0,90"`），并新增 `chemistry_score` / `priority=recommended|extended` 标注（默认锚定原子、非 H 锚定、多位点双锚定接触、合理吸附高度加分；H 锚点/低高度/拓扑警告减分；不丢弃扩展构型）；组内按评分和接近请求高度排序，组间 single/multi **真交错**轮询选取，保证两种模式与位点/锚定环境多样性；候选表/sidecar/summary 同步记录方位角、评分、优先级与说明。
- **孤立分子模板图同构校验**：新增 `graph_isomorphic`（元素标签 + WL 颜色细化 + 回溯，返回原子映射），吸附物内部成键校验从“键对数量相同”升级为**带元素标签的连接关系图同构**，同时比较映射后键长相对模板的最大偏差（>0.40 Å 给出畸变警告），可捕获“键对数量相同但连接方式不同”的异构/成键 bug。
- **对称性/空间位置精确去重**：新增 `surface_symmetry_ops`、`adsorbate_spatial_rmsd`、`structures_are_duplicates`：先由 WL 拓扑哈希 + 接触模式/近邻基底距离/相对顶层高度/内部原子对距离快速筛选，再用基底 spglib 对称操作变换吸附物分数坐标，并通过按元素分组的匈牙利匹配 + 周期最小镜像计算最大匹配距离（≤ `dedupe_tolerance` 才判重）。这样既能合并仅差晶格平移/对称操作的等价构型，又避免“距离分布相同但取向/位置不同”的构型被误合并；`enumerate_adsorption_configurations` 与 `deduplicate_adsorption_configurations` 均已接入该精确判定。
- **多吸附物联合校验**：新增 `validate_adsorbate_groups_topology`；当文档元数据包含多个吸附物条目时，`analyze_structure_topology` 自动按吸附物分组分别校验（每组只把真实基底当作表面，不再把其它吸附物误算成表面接触），并检查吸附物–吸附物之间的最近距离、过近/碰撞及判键阈值内的可能成键接触，报告多吸附物联合结论。
- **性能优化**：`compute_topology` 合并为单次最小镜像距离矩阵同时完成成键判定/最短间距/重叠检测，键角计算改为按中心原子向量化，并复用已计算的吸附物几何；在 64 原子 Cu(111) 4×4 上 COOH 24 个候选（含默认 4 方位角与单/多位点）约 10 秒完成遍历、校验、精确去重与保存。
- **更多表面与回归测试**：测试增至 **64 项**，新增图同构（路径 vs 星形/元素标签/断键）、对称等价位点精确去重、COOH 方位角 0/90° 构型区分、多吸附物联合校验与碰撞检测、Cu(110) 四重空位、Pt(111) 不同晶格常数单/多位点、Au 掺杂 Cu(111) 多元素/对称性破缺表面等回归。工具总数保持 71 个，智能体 8 个。

---

## v2.3.0 主要更新

- **新增吸附构型构建智能体（`adsorbate`）**：`find_inequivalent_adsorption_sites` 基于 spglib 对称操作与局部配位环境识别表面全部吸附位点并划分为不等效位点类——区分 **ontop/top 顶位（1 配位）→ bridge 桥位（2 配位）→ hollow/fcc/hcp/hollow4 空位（3/4 配位）**，给出每类位点的对称倍数（等价位点数）、代表位点分数坐标、配位顶层原子序号及顶层/第二/第三层近邻元素与距离环境；spglib 无法给出对称性时自动回退为局部配位环境签名分组；已加入计划模式只读工具集合。
- **新增吸附构型遍历构建工具 `enumerate_adsorption_configurations`**：把不等效位点与吸附物**单位点 / 多位点（双齿/双位点）**结合模式组合，尽可能全面、多样化地生成并保存吸附模型：
  - **单位点模式**：默认遍历吸附物全部**非等价重原子锚定环境**（如 COOH 的 C、羰基 O、羟基 O 三种环境；也可用 `anchor_elements` 限定），分别放到每个不等效位点（top/bridge/hollow 对应与 1/2/3/4 个表面原子成键）。
  - **多位点/双齿模式**：默认遍历吸附物重原子锚定原子对（如 C–O、O–O，也可用 `multi_pairs` 指定），与对称不等效的表面位点对（ontop/bridge/hollow 任意组合、双向锚定原子-位点分配、`roll_angles` 绕锚定轴取向采样）进行刚体匹配，保持分子内部键长键角不变；两锚定原子都必须与表面成键，避免“名为多位点、实际单点接触”的伪构型。
  - **高度自适应**：优先使用指定 `height`（默认 2.0 Å）；若空位/四重空位较远导致锚定原子未形成成键接触，自动按 0.25 Å 步长降低高度重试（最低 0.9 Å）直到锚定原子成键且不发生重叠/过短接触；候选中的 `height` 记录实际高度（如 Cu(100) hollow4 上 O 端吸附自动降至 1.5 Å）。
  - **自动校验与去重**：每个候选经过吸附体系约束（a/b ≥ 10 Å、真空 ≥ 15 Å、镜像距离 > 5 Å）+ 空间拓扑合理性校验（内部成键/模板一致、键长/键角、无重叠/过短键、有合理表面成键接触、不穿入表面顶层），再用 WL 拓扑哈希 + 局部几何描述符去除近似重复构型，并按位点类型/模式/锚定原子/位点对分组轮询选取保证多样性；`max_models` 控制最终模型数量（默认 24），`site_types`/`modes` 可筛选。
  - **输出**：默认保存每个候选为 POSCAR（保留 Selective dynamics 固定原子标记；可选 CIF/XYZ）与同名 `.meta.json` 侧车元数据，并写 `summary.json` / `summary.md` 到 `adsorbates/<基底>_<吸附物>_<时间戳>/`；默认打开首个候选文档（带吸附物元数据，可直接被 `audit_model` 审查、3D 查看）；`open_count` 可设 0 不打开或 -1 打开全部。
- **新增空间结构拓扑计算与校验工具 `analyze_structure_topology`**（核心 `app/core/topology.py`）：基于共价半径与最小镜像构建三维周期/非周期成键图，输出键长统计（按元素对数量/最短/最长/平均）、键角与异常键角（偏离常见范围）、配位数、连通分量、环秩、孤立原子、原子重叠/过近接触、最短原子间距，以及置换不变的 **Weisfeiler–Lehman（WL）图拓扑哈希 / 等价类**；指定吸附物（原子序号或文档/候选文件自带的吸附物元数据）时进一步校验：吸附物内部成键拓扑/元素组成/原子数与孤立分子模板一致、内部键长（< 0.75×共价半径和判异常偏短）与键角合理性、吸附物–表面成键接触及过短接触（< 0.85×共价半径和判异常偏短）、重叠/过近碰撞、以及吸附物是否穿入表面顶层（最低原子低于顶层平面 0.30 Å 以上判错）。可直接检查文档或已保存候选文件，用于发现吸附结构/候选构型中明显的键长、键角或成键 bug。
- **基于拓扑的近似重复构型归并**：`adsorption_descriptor` + `configs_are_duplicates` 以 WL 拓扑哈希一致为前提，比较吸附物–表面接触元素对/数量/距离、各吸附原子最近 3 个基底原子距离、相对表面顶层高度与内部原子对距离判断近似重复（容差 `dedupe_tolerance`，默认 0.25 Å）；新增只读工具 `deduplicate_adsorption_configurations`，可对 `enumerate_adsorption_configurations` 输出目录或候选文件列表分组归并（输出唯一构型代表与近似重复成员），便于复核候选库多样性。
- 智能体配置增至 8 个（新增 `adsorbate` 吸附构型构建智能体）；工具总数 71 个；测试增至 60 项（新增 spglib 不等效位点/Cu(100) hollow4、单/多位点遍历与高度自适应、COOH 多锚定环境、空间拓扑校验（重叠/过短键/拉断成键/键角异常/WL 哈希置换不变）、候选文件输出与侧车/summary、近似重复归并、工作流进度推进等测试）。

---

## v2.2.0 主要更新

- **非晶协议参数完全可自定义**：五段首尾连接协议不再固定为示意图数值——温度（`preparation_temperature` / `low_temperature`、`melting_temperature`、`equilibration_temperature`，或用 `stages` 逐段给起止温度）、步长（`timestep_fs`，0.25–2.0 fs）、每段步数/时长（`steps` 或 `durations_ps` / `stages`）、斜坡子段数（`ramp_chunks`）均可按材料与算力自由修改；`standard` / `image` / `quick` 仅作参考预设；校验仍强制五段顺序、相邻段温度首尾连接、时间/步数连续累计、统一 timestep 下 `steps×timestep=duration`、斜坡子段守恒，并将偏离常规流程的情况（如熔化温度 <800 K、非对称循环）作为 warning 返回而非硬编码锁定。
- **新增 RDF 工具 `calculate_rdf`**：计算径向分布函数 g(r) 与配位数，用于评估非晶/无序状态；支持**立方晶胞与非立方晶胞（正交/六方/单斜/三斜等任意晶胞）的三维周期性边界条件**（ASE neighbor_list 按晶胞矢量平移枚举近邻，不只最小镜像近似）；支持总 RDF 与偏 RDF（元素对 `Cu-O`/`Cu-Cu`/`all`）；返回第一峰/第一谷、第一壳层配位数、长程尾部 g(r) 均值/标准差、非晶/晶态诊断提示，并输出 CSV 与曲线图 PNG（可作为多模态图像附加给模型）；已加入计划模式只读工具集合与 `amorphous` 智能体工具。
- 测试增至 56 项（新增自定义五段协议参数/步数/步长/温度组合、立方与非立方三斜/六方晶胞 RDF、偏 RDF、CSV/PNG 输出等测试）。

---

## v2.1.0 主要更新

- **COD 检索智能体**：新增 `cod_search` / `cod_import_cif`，通过 Crystallography Open Database（<https://qiserver.ugr.es/cod/search.html> 的 JSON 接口）按 COD ID / 化学式（自动 Hill 记法规范化 + 文本回退）/ 元素组合 / 名称 / 空间群 / DOI 等检索并下载 CIF 到工作区 `cod_cif/` 打开，用于寻找 MP 数据库找不到的 CIF。
- **本地补充结构库**：`local_structure_library_info` / `local_structure_search` / `local_structure_import` 离线检索 `data/CoRE-COFs_1242-v7.0`（1242 个 COF CIF + `ALL-COF-1242.xlsx` 名称/拓扑/文献/密度/孔径元数据）与 `data/Crystal_structures-master`（83 个 CIF/VASP/POSCAR 等结构），支持元素/化学式/类别/来源过滤、导入时自动格式转换。
- **结构格式互转工具**：`convert_structure` 支持 CIF、POSCAR/VASP/CONTCAR、XSD、CAR、ARC、XYZ、PDB 相互转换（输入可为工作区文件或当前活动文档；自动识别格式；POSCAR 保留 Selective dynamics）。
- **三个 CHGNet 计算器工具**（集成进项目，不引用外部路径）：`chgnet_relax`（固定晶胞弛豫，保留固定原子，默认 `fmax=0.05`）、`chgnet_bulk`（变胞体相优化，默认 `fmax=0.05`）、`chgnet_single_point`（固定结构单点能/最大力/RMS 力/应力）；内置 `app/core/chgnet_opt_runner.py` 与严格串行后台队列 `app/core/chgnet_jobs.py`，对话中自动异步等待。
- **非晶构建智能体**：参考五段首尾连接熔融-淬火 AIMD 示意（Preparation → Melting → Melting plateau → Quenching → Equilibration），新增 `plan_amorphous_protocol` 与 `build_amorphous_structure` 工具及 `amorphous` 智能体配置；内置 `app/core/amorphous.py`（参数严格校验、温度/时间/步数首尾连接、斜坡子段拆分）与 `app/core/chgnet_aimd_runner.py`（段间复用最终原子位置/晶胞/速度并逐段校验连续性）。
- **修复 `run.bat` 打不开的 bug**：批处理文件原为 LF-only 行尾且 `start` 使用带尾反斜杠的 `/D "%ROOT%"`，`cmd.exe` 解析多行块时错乱；现统一为 **CRLF** 行尾并改为 `cd /d "%ROOT%"` 后 `start "建模助手" "%PY%" "%ROOT%main.py" %*`，`run_debug.bat` 同步规范为 CRLF。
- 智能体配置增至 7 个（新增 `cod`、`amorphous`）；工具总数 67 个；测试增至 56 项。

---

## 快速开始

```powershell
# 推荐环境：D:\miniconda3\envs\chem_env（Python 3.11，含 ase / pymatgen / spglib / PySide6 / httpx / chgnet / torch）
pip install -r requirements.txt

# 启动
python main.py                     # GUI
python main.py path\to\POSCAR      # 启动并打开指定结构
python main.py --check             # 检查依赖与核心模块导入
# 或双击 run.bat（无控制台窗口）；排查启动问题双击 run_debug.bat

# 单元测试（69 项）
python -m unittest discover -s tests -v
```

**依赖**：
- 基础依赖（`requirements.txt`）：`PySide6`（含 QtWebEngine）、`numpy`、`scipy`、`ase`、`pymatgen`、`spglib`、`httpx`。
- **CHGNet 计算 / 非晶 AIMD（可选）**：需要与本机 CUDA 匹配的 `torch` 与 `chgnet`（当前环境已验证 torch 2.5.1+cu118 / chgnet 0.4.2 / CUDA 可用；无 CUDA 时运行器自动回退 CPU，较慢）。未安装时其余建模/审查/检索/格式转换功能仍正常，仅 CHGNet 工具会失败并返回环境错误。

**数据目录（`data/` 在 `.gitignore` 中，不随仓库提交）**：
- `data/mp_open_data/mp.db`：本地离线 MP 晶体库（约 21 万条，507 MB，可选）；可用 `CATALYST_MP_CIF_DB` / `CATALYST_MP_CIF_DIR` 指定。
- `data/CoRE-COFs_1242-v7.0/`：1242 个 COF CIF + `ALL-COF-1242.xlsx`；`data/Crystal_structures-master/`：83 个 CIF/VASP/POSCAR 结构。首次检索自动建立索引缓存 `data/local_structure_index.json`。
- 配置仅保存在应用根目录 `config.ini`；`workspace/` 默认工作区。

---

## 新增功能使用说明

### 1. COD 在线检索（`cod` 检索智能体）

当 `mp_search` 在本地 MP-CIF 库找不到所需 CIF 时，用 COD 在线检索（需要联网）：

- `cod_search(query, mode="auto", size=15, page=1, filters=None)`：请求 `https://qiserver.ugr.es/cod/result?...&format=json`。
  - 自动识别：纯数字→COD ID；`Ti O`→元素组合；`sg:225`→空间群编号；`doi:10.xxxx`→DOI；化学式如 `TiO2` 会依次尝试原始写法、COD Hill 记法（如 `O2 Ti`、`O2Ti`）并失败回退文本检索；其他名称如 `UiO-66` 走文本检索。
  - 显式 `mode`：`auto / id / formula / element / text / spacegroup / doi / journal / year`；`filters` 可传 COD 接口字段（`space_group_number`、`year`、`journal`、`doi`、`el1..el8`、`nel1..`、`vmin/vmax`、`amin..`、`text1/text2` 等）。
  - 返回 COD ID、化学式、名称/标题、空间群与编号、晶胞参数、年份/期刊/DOI、CIF 链接。
- `cod_import_cif(cod_id="1010942", output=None, open_doc=True)`：下载 `https://qiserver.ugr.es/cod/<id>.cif` 保存到工作区 `cod_cif/<id>.cif`，解析并打开为新结构文档（元数据 `cod_id / source=COD / formula`）；可继续 `convert_structure` 转成 POSCAR/XSD/CAR/XYZ 等。
- 离线命令：`COD 检索 TiO2`、`COD 检索 sg:225`、`COD 导入 1010942`。

### 2. 本地补充结构库（CoRE-COFs / Crystal_structures）

- `local_structure_library_info()`：查看各来源结构数、类别、格式与索引缓存状态。
- `local_structure_search(query / source / elements / formula / category / format / limit / offset)`：
  - **CoRE-COFs_1242-v7.0**：`1.cif … 1242.cif` 与 Excel 元数据（`Number`→文件号，`Input name / COF name / Type / Topology / reference / Density / PLD / LCD / Sacc`）；CIF 元素组成由 atom_site 环轻量统计为化学式。
  - **Crystal_structures-master**：按类别（MOFs / Kesterites / Spinels / Chalcohalides / V-VI-VII / BiVO4 等）组织的 `.cif` / `.vasp` / `POSCAR` 结构。
  - 示例：`local_structure_search(query="COF-1", source="CoRE-COFs")`、`local_structure_search(elements="Ti O")`、`local_structure_search(query="UiO-66")`。
- `local_structure_import(id="crystal:MOFs/UiO/UiO-66.cif", target_format="xsd", output=None, open_doc=True)`：复制到工作区 `local_structures/<来源>/...` 并打开；`target_format` 可在导入时直接转换格式。
- 离线命令：`本地结构检索 UiO-66`、`本地结构导入 crystal:MOFs/UiO/UiO-66.cif`。

### 3. 结构格式转换（`convert_structure`）

| 格式 | 扩展名/别名 | 读取 | 写入 | 保留晶胞 | 保留固定原子标记 |
| --- | --- | --- | --- | --- | --- |
| CIF | `.cif` | app.core.io（pymatgen） | pymatgen CifWriter | ✓ | ✗ |
| POSCAR/VASP | `.vasp` / `.poscar` / `POSCAR` / `CONTCAR` / format `poscar`/`vasp` | app.core.io（VASP5 + Selective dynamics） | app.core.io | ✓ | ✓ |
| XSD | `.xsd`（Materials Studio XML） | ASE `xsd` | ASE `xsd` | ✓ | ✗ |
| CAR / ARC | `.car` / `.arc`（DMol3 / Materials Studio） | ASE `dmol-car` / `dmol-arc` | ASE | ✓ | ✗ |
| XYZ | `.xyz` | app.core.io | app.core.io | ✗（仅坐标） | ✗ |
| PDB | `.pdb` | ASE `proteindatabank` | ASE | ✓ | ✗ |

- 工具参数：`input`（工作区内文件路径；**省略则转换当前活动文档**）、`output`（工作区内输出路径；省略或为目录时自动放 `converted/<名称>.<ext>`，或用 `output_format`）、`output_format`（可省略，按扩展名判断）、`input_format`（可选，通常自动识别）、`open_doc`（默认 true 打开转换结果）。
- 转换结果会提示不保留信息的格式（XYZ 丢失晶胞；非 POSCAR 丢失 Selective dynamics）。
- 离线命令：`转换格式 cod_cif/1010942.cif converted/TiO2.xsd`。

### 4. 三个 CHGNet 计算器工具（内置运行器，不引用外部路径）

| 工具 | 说明 | 默认参数 | 输出（输入结构所在目录） |
| --- | --- | --- | --- |
| `chgnet_relax` | 固定晶胞结构弛豫（仅优化原子位置；**保留 POSCAR Selective dynamics 中 F F F 固定原子不动**） | `fmax=0.05 eV/Å`、`max_steps=300`、`device=auto`、`output=CONTCAR_relax` | `CONTCAR_relax`、`OSZICAR`、`XDATCAR`、`OUTCAR`、`relax.pkl`、`chgnet_relax.log`、`chgnet_result.json` |
| `chgnet_bulk` | 变胞体相优化（同时优化晶胞与原子；忽略固定标记） | `fmax=0.05 eV/Å`、`max_steps=300`、`output=CONTCAR` | `CONTCAR`、`OSZICAR`、`XDATCAR`、`OUTCAR`、`relax.pkl`、`chgnet_bulk.log`、`chgnet_result.json` |
| `chgnet_single_point` | 固定结构单点能（不移动原子；返回总能量、最大力、RMS 力、应力） | `device=auto`、`output=CONTCAR_sp` | `CONTCAR_sp`、`OSZICAR`、`OUTCAR`、`chgnet_single_point.log`、`chgnet_result.json` |

- **严格授权（重要）**：**只有用户明确要求使用 CHGNet 计算时（明确提到 CHGNet/结构弛豫 relax/单点能/受力/应力/体相变胞优化/非晶 AIMD 等），工具层才允许提交 CHGNet 计算**；否则一律阻止启动并返回提示，只生成/检查/保存模型。`plan_amorphous_protocol` 和 `build_amorphous_structure(dry_run=true)` 只规划、不启动计算。枚举/构建吸附构型后不得自动调用 CHGNet 做预筛、弛豫或能量排序。
- **集成方式**：`app/core/chgnet_opt_runner.py`（本项目内置，参考 `chgnet-opt` 的弛豫与单点能流程并修复固定原子问题、支持 CIF/XSD/CAR/XYZ 等输入）＋ `app/core/chgnet_jobs.py`（唯一工作线程严格串行 FIFO 队列，避免并发占满显存；`pythonw` 启动时优先用兄弟 `python.exe` 捕获输出）。**不引用任何外部目录或脚本路径**。
- 输入结构必须在当前工作区内（相对工作区路径或工作区内绝对路径；未保存文档先 `save_structure` 到相应目录如 `task-files/<structure>/relax/POSCAR`）；输出全部写入输入结构所在目录，不创建平行任务目录。
- 对话中工具提交后进入后台串行队列，`ChatPanel` 用 QTimer 每 300 ms 轮询状态并显示「任务标题 · 排队中/运行中 · 耗时 · 日志尾行」，完成后自动把结果写回工具卡片并继续 LLM；界面全程可操作，可点「停止」结束等待（任务仍在后台继续）。串行执行，不要同时提交多个 CHGNet 任务。
- 结果只列出真实存在的输出文件；`chgnet_result.json` 保存结构化结果（能量、步数、最大力、体积、输出文件等）。

### 5. 非晶结构构建智能体（五段首尾连接熔融-淬火 AIMD）

**物理原理**（提示词与方案说明）：非晶形成基于非晶形成的动力学和热力学过程——在高温下，原子具有较高动能，运动剧烈，体系高度无序，原子间相互作用相对较弱，原子可在较大范围内自由移动和扩散；随着温度降低，原子动能减小、相互作用增强；在快速冷却过程中，由于冷却速率极快，原子来不及按规则晶格排列进行有序排列，就被快速"冻结"在无序状态，从而形成非晶结构。

**五段首尾连接协议模板**（参数严格校验但**数值完全可自定义**，`app/core/amorphous.py`）：

| 序号 | 阶段 | 模式 | 温度（可自定义） | 示意图参考（`preset="image"`，仅参考） | 默认 `standard` 参考（示意图 ÷10，仅参考） |
| --- | --- | --- | --- | --- | --- |
| 1 | Preparation | 恒温 hold | 300 K | 0 → 20 ps（20 ps） | 0 → 2 ps（2 ps） |
| 2 | Melting | 线性升温 ramp | 300 → 1500 K | 20 → 75 ps（55 ps） | 2 → 7.5 ps（5.5 ps） |
| 3 | Melting plateau | 恒温 hold | 1500 K | 75 → 125 ps（50 ps） | 7.5 → 12.5 ps（5 ps） |
| 4 | Quenching | 线性降温 ramp | 1500 → 300 K | 125 → 185 ps（60 ps） | 12.5 → 18.5 ps（6 ps） |
| 5 | Equilibration | 恒温 hold | 300 K | 185 → 260 ps（75 ps） | 18.5 → 26 ps（7.5 ps） |

- **参数完全可自定义（不要求与示意图一致）**：`stages` 逐段 `{start_temperature, end_temperature, steps 或 duration_ps, ramp_chunks?}`；或 `preparation_temperature`/`low_temperature`、`melting_temperature`、`equilibration_temperature` + `timestep_fs` + `steps`/`durations_ps` 五元列表。`preset` 的 `image`/`standard`/`quick` 只是参考基线。
- **参数校验**（`validate_protocol` / `build_protocol`）：必须恰好 5 个阶段且顺序正确；**相邻阶段温度首尾连接**（前段结束温度 = 后段起始温度，误差 ≤1e-4 K）；**时间/步数连续累计**（无重叠/无空隙，统一 `timestep_fs` 下每段 `steps × timestep_fs = duration_ps` 且为整数步）；升温/淬火斜坡按 `ramp_chunks` 拆分为子段并线性控温，子段温度首尾连接、步数之和守恒；`timestep_fs` 限 0.25–2.0 fs（含 H 体系建议 ≤1.0 fs），所有温度 >0 K 且 `melting_temperature > preparation 温度`；`max_total_steps` 默认上限 500000。对偏离常规的语义情况（准备/平台/平衡段非恒温、熔化未升温、淬火未降温、最高温度 <800 K、平衡温度与准备温度不同、timestep>1.5 fs 等）返回 `warnings` 语义提示而不是锁死参数。
- **结构连续性**（`chgnet_aimd_runner.py`）：第一段以 `starting_temperature=low_temperature` 初始化 Maxwell-Boltzmann 速度；之后每一段/子段直接把上一段最终 ASE Atoms（原子位置、晶胞、速度/momenta）作为下一段初态（`starting_temperature=None`，**不重置速度**）；每段边界记录并校验位置/晶胞/momenta 一致性；时间轴、轨迹（`md_out.traj`）与日志连续。
- **工具**：
  - `plan_amorphous_protocol(preset, stages?, durations_ps?, steps?, timestep_fs, low_temperature, preparation_temperature?, melting_temperature, equilibration_temperature?, ramp_chunks, thermostat, ensemble, loginterval, seed)`：只读规划并严格校验，返回 Markdown 参数表、完整协议 JSON（含 stages / segments / continuity 校验项）与 warnings。
  - `build_amorphous_structure(input?, output?, device, dry_run, stages?, durations_ps?, steps?, preset, ...)`：`input` 可为工作区结构文件；省略时自动保存当前活动文档到 `amorphous_run/<名称>_<时间>/POSCAR`；`dry_run=true` 仅规划校验不提交；执行时提交后台串行队列。输出：`CONTCAR_amorphous`、`OSZICAR`、`XDATCAR`、`OUTCAR`、`log.dat`、`md_out.traj`、`md_out.log`、`protocol.json`（含执行记录/阶段耗时/连续性校验）、`chgnet_amorphous.log`、`chgnet_result.json`。
  - 预设：`quick`（2.6 ps / 2600 步，测试用）、`standard`（默认 26 ps / 26000 步，示意图比例缩放）、`image`（示意时间轴完整 260 ps / 260000 步）、`custom`（用 `durations_ps` 五段时长）。
- **注意**：AIMD 计算量很大，先向用户说明总时长/总步数与预计耗时，建议先用 `quick` 或短时长小体系测试后再运行完整协议；含 H 体系用 `timestep_fs ≤ 1.0`；可调整 `melting_temperature`（须高于材料熔点）、平台时长（使晶格记忆充分熔化）、淬火速率（越快越易玻璃化）与平衡时长。

### 6. RDF 径向分布函数工具（非晶状态评估，`calculate_rdf`）

- **用途**：评估 AIMD/其他方法所得结构是否为非晶/无序状态。输入可为工作区结构文件（`input`，如 `CONTCAR_amorphous` / POSCAR / CIF / XSD / CAR / XYZ 等）或当前活动文档（可用 `doc` 指定其它文档）。
- **周期性边界条件**：支持**立方晶胞与非立方晶胞（正交、六方、单斜、三斜等任意晶胞三维 PBC）**；使用 ASE `neighbor_list` 按晶胞矢量平移枚举近邻（不只最小镜像近似），对非正交晶胞和大截断半径同样正确。
- **参数**：`rmax`（默认 8.0 Å，0.5–60）、`dr`（默认 0.05 Å，0.005–1.0）、`pairs`（如 `"Cu-O"`、`"Cu-Cu,Cu-O"`、`"all"`）或 `partial=true`（计算全部元素对偏 RDF）、`output`（输出基准路径，默认 `rdf/rdf_<名称>_<时间>.csv/.png`）、`plot`（默认 true，matplotlib 可用时绘制曲线图 PNG 并作为图像附加给多模态模型）。
- **返回指标**：总 RDF 与偏 RDF 的完整 `r / g(r) / coordination` 数组；第一峰位置与高度、第一谷位置、第一壳层平均配位数、长程尾部 g(r) 均值/标准差；非晶/晶态诊断提示（非晶通常第一峰较宽、长程振荡快速衰减趋于 1；晶态常出现尖锐分裂峰与长程周期振荡）；CSV 与 PNG（`image_path` / 相对路径）。日志与 Markdown 明确标注立方/非立方晶胞与 PBC 方法。
- **只读属性**：已加入计划模式只读工具集合与 `amorphous` 智能体；离线命令 `RDF`（分析当前文档）/ `RDF <路径>` / `RDF rmax=10`。
- **测试**：fcc Cu 第一峰 ≈ 2.556 Å、第一壳层配位数 12；对同一周期结构施加整数幺模矩阵变换为非正交三斜晶胞后 g(r) 与配位数完全一致；hcp Ti 六方晶胞正常计算；偏 RDF、CSV/PNG 输出与 `calculate_rdf` 工具均通过单元测试。

### 7. 吸附构型构建智能体与空间结构拓扑（`adsorbate`）

**目标**：在给定清洁表面 slab 与吸附物后，尽可能全面、系统地考察表面不等效位点与吸附物单/多位点结合方式，生成多样化、无近似重复、空间合理的吸附构型库，并用空间结构拓扑计算及时发现键长/键角/成键/碰撞 bug。

**推荐流程**：

1. `find_inequivalent_adsorption_sites`（只读）：按 spglib 对称性把表面全部位点归并成不等效位点类；查看每类位点的 `type/label`（ontop / bridge / fcc / hcp / hollow4）、对称倍数、代表位点分数坐标、配位顶层原子（1-based）和局部配位环境（顶层/第二/第三层近邻元素与距离）。Cu(111) 4×4 通常为 4 类（ontop ×16、bridge ×48、fcc ×16、hcp ×16）；Cu(100) 为 ontop ×16、bridge ×32、hollow4 ×16。若结构被扰动/asymmetric 导致 spglib 退化，工具自动按环境签名回退分组。
2. `enumerate_adsorption_configurations`（写文件/打开文档）：
   - 关键参数：`species`（或 `atoms_text`）、`doc`（可选基底文档，默认当前活动文档；若文档已有吸附物元数据会先移除吸附物）、`site_types`（`all` 或 `ontop,bridge,fcc,hcp,hollow4`）、`modes`（`single,multi`、仅 `single` 或仅 `multi`）、`height`（默认 2.0 Å）、`max_models`（默认 24，1–200）、`anchor_elements`（默认 `auto` = 吸附物全部非等价重原子环境；也可如 `"C,O"` 或 1-based 模板原子序号）、`multi_pairs`（如 `"1-2,1-3"`，默认自动重原子对）、`roll_angles`（如 `"0,90,180,270"`，默认 ≥3 原子用四角度、双原子用 0）、`azimuth_angles`（单位点方位角，默认 `auto`：非线形多原子分子绕表面法向 0/90/180/270°，线形/双原子用 0；可显式 `"0,90"`）、`dedupe_tolerance`（默认 0.25 Å）、`max_tilt`（默认 1.2 Å）、`max_pairs_per_anchor` / `max_pairs_per_label_combo`（控制位点对数量）、`symprec` / `tol`（默认 0.05 / 0.35 Å）、`output_dir`、`output_format`（`poscar` / `cif` / `xyz`，默认 `poscar` 保留固定原子）、`save`（默认 true）、`open_count`（默认 1，0 不打开，-1 打开全部）。**本流程只生成/校验/保存模型，绝不自动启动 CHGNet 计算。**
   - 单位点模式：对每个非等价锚定原子环境 × 每个不等效位点 × 方位角采样放置吸附物；候选必须锚定原子本身与表面成键；方位角旋转绕通过锚定原子的表面法向轴进行并重新校验吸附约束。
   - 多位点/双齿模式：对每个锚定原子对 × 对称不等效表面位点对（ontop/bridge/hollow 任意组合）× 双向锚定分配 × `roll_angles` 做刚体对齐；两锚定原子都必须与表面成键（否则重建/丢弃），避免伪多位点构型。
   - 高度自适应：优先用 `height`；若锚定原子在该高度未与表面形成合理成键接触，按 0.25 Å 步长降低重试（最低 0.9 Å），直到成键且不产生重叠/过短接触；输出候选的 `height` 为实际采用高度。
   - 化学优先级：按默认锚定原子（+）、非 H 锚定（H 锚点扣分）、多位点双锚定接触（+）、合理高度与接触数（+）、拓扑警告（−）计算 `chemistry_score`，并标注 `priority=recommended` 或 `extended`；组内按评分/贴合请求高度排序，组间 single/multi 交错轮询（第一轮覆盖各类位点/锚定环境，增大 `max_models` 可继续选取更多方位角与扩展构型）。
   - 输出目录：默认 `adsorbates/<基底>_<吸附物>_<时间戳>/`，包含 `M001_single_ontop_C.vasp` 等模型文件、每个文件的同名 `.meta.json` 侧车（记录 `species_template`、`added_indices`（0-based）、`adsorbate_indices_1based`、锚定原子/位点/模式/高度/方位角/roll/化学评分/优先级/接触/图哈希等）、`summary.json` 与 `summary.md`；默认把 M001 打开为带吸附物元数据的新文档（可直接 3D 显示、`audit_model` 审查、`analyze_structure_topology` 检查）。
   - 内部校验/去重：每个候选经过空间拓扑校验（内部成键与孤立分子模板**图同构**一致 + 键长偏差提示、内部键长/键角、表面接触不过短、无重叠/过近、不穿入顶层、有吸附接触）+ 吸附体系约束；去重先用 WL 拓扑哈希 + 局部几何描述符（接触模式/近邻基底距离/相对高度/内部原子对距离）快速筛选，再用基底 spglib 对称操作变换 + 按元素匈牙利匹配的最大空间距离（≤ `dedupe_tolerance`）确认真实重复；最后按位点/模式/锚定原子/位点对分组轮询选取，报告生成数、有效数、去重移除数、拒绝原因统计、优先级分布与未选中数。
3. `analyze_structure_topology`（只读）：空间拓扑计算 + 吸附物校验。输入可为当前/指定文档或工作区结构文件；`adsorbate_indices`（1-based，如 `"65-68"`）省略时自动读取文档吸附物元数据/候选侧车元数据（多吸附物文档自动按条目分组联合校验）；`species` / `atoms_text` 指定孤立分子模板以做图同构与键长偏差检查；`bond_factor` 默认 1.25；可调阈值 `surface_min_factor`（默认 0.85）、`internal_min_factor`（默认 0.75）、`penetration_tolerance`（默认 0.30 Å）。输出成键图统计、键长/键角/配位/环秩/孤立原子/重叠/近邻接触、WL 图哈希与吸附物校验结论（✅/⚠/❌ 与具体错误/警告）；多吸附物时额外输出各组摘要与吸附物间最近距离/碰撞/可能成键检查。
4. `deduplicate_adsorption_configurations`（只读）：对候选目录（`input_dir`）或 `files` 列表重新归并近似重复构型；默认从 `.meta.json`/`summary.json` 读取吸附物原子序号，也可用 `adsorbate_indices` 对所有文件显式指定；`tol` 默认 0.25 Å。采用“描述符快速筛选 + 基底对称性允许的元素匹配空间距离确认”两阶段判定，返回唯一构型代表、近似重复成员及其描述符。
5. `list_adsorption_candidates`（只读）：按 `input_dir`（省略则选 `adsorbates/*/summary.json` 最新）浏览/筛选候选库，可按 `mode`、`priority`、`site_label`、`only_valid` 过滤，仅输出模型清单与摘要，不启动任何计算。重新打开候选文件（GUI 或 `open_structure`）会自动从同名 `.meta.json`/`summary.json` 恢复吸附物元数据，可直接 3D 查看、`audit_model` 与 `analyze_structure_topology` 检查。
5. 最后用 `audit_model` / `inspect_slab` 复核已打开的候选，向用户汇总不等效位点类、单/多位点覆盖、校验/去重统计与输出路径。

**空间拓扑校验会捕获的典型问题**：

- 吸附物内部断键/成键拓扑与孤立分子模板不一致（含元素组成/原子数不符、键对数量相同但连接关系图同构失败）、键长相对模板明显畸变（>0.40 Å 提示）；
- 内部键长异常偏短（< 0.75×共价半径和）或内部键角超出常见范围（如错误 CH3OH 模板 ∠O–C–H ≈ 70.5°）；
- 吸附物–表面接触过短（< 0.85×共价半径和，如 H/O 被压到 Cu 表面 1.3 Å）、原子重叠/过近（< 0.75×共价半径和）；
- 吸附物最低原子穿入表面顶层平面（< −0.30 Å）、悬空无表面成键接触；
- 多吸附物文档中某个吸附物自身拓扑错误，或不同吸附物之间过近/碰撞（< 0.75×共价半径和报告错误）或可能在判键阈值内成键（警告）；
- 多个候选是否为真实近似重复（先 WL 拓扑哈希 + 接触模式/近邻距离/高度/内部距离，再经基底对称操作允许的元素匹配空间距离确认；避免同距离不同取向误合并）。

**示例工具调用**：

```json
{"tool": "enumerate_adsorption_configurations", "args": {
  "species": "COOH", "site_types": "all", "modes": "single,multi",
  "height": 2.0, "max_models": 24, "output_format": "poscar", "open_count": 1
}}
```

```json
{"tool": "analyze_structure_topology", "args": {
  "input": "adsorbates/Cu64_COOH_20261223_120000/M007_multi_bridge-ontop_C-O.vasp"
}}
```

**测试覆盖**：spglib 不等效位点与 Cu(100)/Cu(110) hollow4、Pt(111)、Au 掺杂 Cu(111) 多元素/对称性破缺表面、CO 单位点 C/O × 四类位点与多位点（两锚定原子均成键）、高度自适应、COOH 三个非等价锚定环境（C、羰基 O、羟基 O）与三个锚定对、COOH 0/90° 方位角构型区分与 chemistry_score/priority、空间拓扑校验（压入表面/拉断 C–O/CH3OH 键角异常/WL 哈希置换不变/图同构路径 vs 星形）、对称等价位点精确去重、多吸附物联合校验与碰撞检测、候选文件/侧车/summary 输出、`audit_model` 与 `analyze_structure_topology` 检查打开文档与候选文件、近似重复复制微扰归并、工作流进度推进。

### 8. 交互式提问组件（`ask_user`）

- **使用场景**：关键参数不明确、存在多种合理方案或需要用户决定后再继续时（如晶面/位点/单多位点模式取舍、吸附物范围、是否包含某步骤等），智能体调用 `ask_user`，在会话消息流中弹出交互式问题卡片；**不会只发一句文字提问就结束回合**。
- **参数**：`title`、`reason`、`questions`（1–6 个，每个含 `question`、`header`、`options`（标签/说明）、`multiple`、`allow_custom`、`required`、`default`、`placeholder`）、`allow_cancel`、`confirm_label`、`cancel_label`。支持纯选项单选/多选、带“其他/自定义”输入、纯填空问题。
- **交互流程**：工具返回 `pending_interaction` → 本轮暂停并显示 `QuestionBlock` 卡片（默认选中、必答校验、提交/取消按钮）→ 用户提交后答案（`answers` + 可读 `summary`）写入工具结果 → 智能体自动继续后续建模/审查/保存/汇总步骤；点击「取消并停止」或输入区「停止」则结束本轮并标记取消。
- **会话与导出**：问题与回答保存为 `type="question"` 事件；切换/恢复会话时已回答卡片只读展示答案，历史未回答问题标为失效以免无上下文继续；支持会话 Markdown/JSON 导出与全文搜索。
- **只读属性**：`ask_user` 不修改结构/文件，已加入计划模式只读工具集合（计划阶段也可先用组件确认关键信息）；普通可合理默认的常规步骤不应滥用提问。

## 功能总览（建模 / 审查 / 吸附构型构建与拓扑 / 路径 / 数据 / 格式 / CHGNet / 非晶 / RDF）

| 模块 | 功能 | GUI 入口 | 智能体工具（LLM / 离线命令） |
| --- | --- | --- | --- |
| **获取体相 / CIF** | 本地 MP-CIF 晶体库（离线）、COD 在线检索（MP 找不到的 CIF）、本地补充结构库（CoRE-COFs / Crystal_structures）、打开结构文件 | 对话；文件 → 打开 / 拖拽；智能体菜单 | `mp_library_info`、`mp_search`、`mp_import_cif`、`cod_search`、`cod_import_cif`、`local_structure_library_info`、`local_structure_search`、`local_structure_import`、`open_structure` |
| **格式转换** | CIF / POSCAR / XSD / CAR / ARC / XYZ / PDB 互转；转换当前文档或工作区文件；导入时转换 | 对话 | `convert_structure`；离线：`转换格式 <输入> <输出>` |
| **切晶面** | Miller 指数、厚度、真空（默认 18 Å）、Top 终端、面内 U×V 超胞、加帽 H、固定底层；惯用胞自动约化；slab 自动置底（距底约 2 Å） | 构建 → 切晶面 | `cleave_surface`、`list_surface_terminations` |
| **超胞 / 晶格** | a×b×c 超胞、3×3 整数矩阵、Niggli 建议、修改 a/b/c/α/β/γ、重定义晶格、翻转真空层、居中/设置真空、标准取向 | 构建 → 超胞 / 晶格… | `build_supercell`、`modify_lattice`、`redefine_lattice`、`suggest_reduced_matrix`、`flip_vacuum`、`center_slab`、`orient_standard` |
| **吸附物** | ontop / bridge / fcc / hcp / hollow4 位点（靠近晶胞中心优先）、高度、偏移、旋转、锚定元素、自定义坐标；强制吸附体系约束 | 构建 → 添加吸附物 / 查看吸附位点 | `find_adsorption_sites`、`add_adsorbate`；离线：`列出 fcc 位点`、`在 fcc 第 1 个位点加 CO，高度 1.8` |
| **吸附构型构建智能体** | spglib 对称性/局部配位环境不等效吸附位点类（ontop/bridge/fcc/hcp/hollow4、倍数、配位顶层原子、近邻环境）；遍历吸附物单位点（全非等价重原子锚定环境 + 绕表面法向方位角采样）与多位点/双齿（重原子锚定对 × 对称不等效位点对、双向分配、roll 取向）；两锚定原子均须成键；高度自适应；chemistry_score/recommended-extended 优先级；模板图同构与空间拓扑校验、描述符+对称性空间匹配精确去重、分组交错多样性选取；保存 POSCAR（+ `.meta.json`/`summary.json`/`summary.md`）并打开首个候选；候选库只读筛选、重新打开自动恢复侧车元数据；**只生成模型，不自动触发 CHGNet** | 对话 | `find_inequivalent_adsorption_sites`、`enumerate_adsorption_configurations`、`analyze_structure_topology`、`deduplicate_adsorption_configurations`、`list_adsorption_candidates`、`open_structure` |
| **原子编辑 / 整理** | 增删改查、按元素/层/z/固定状态筛选、固定/取消固定、切分（T/F、层、片段、元素、选中）、平移、旋转、折回晶胞、移除吸附物 | 编辑菜单 | `add_atom`、`modify_atoms`、`delete_atoms`、`list_atoms`、`get_structure_info`、`select_atoms`、`clear_selection`、`fix_atoms`、`unfix_atoms`、`split_structure`、`translate_structure`、`rotate_structure`、`wrap_atoms`、`strip_adsorbates` |
| **分子 / 异质结 / NEB / 水盒子** | MK-MOLE 式 LLM 生成分子 POSCAR / 46 个本地模板；2–4 层异质结直接堆叠、UP/DN 晶格匹配与共格应变构建；IDPP/线性 NEB 插点与写出；TIP3P/SPC 水盒子 | 构建菜单 | `build_molecule`、`list_molecules`、`hetero_stack`、`lattice_match`、`build_hetero_from_match`、`neb_interpolate`、`write_neb_images`、`build_water_box` |
| **模型审查** | 原子间距/重叠、成键与键长统计、配位数/孤立原子、吸附物内部成键与内部键角、锚定接触与位点核对、吸附约束（a/b、真空、镜像距离）、slab 厚度/底部/真空、固定原子；Markdown 报告，可用 `doc` 指定文档 | 构建 / 智能体 → 模型审查；建完模型自动审查兜底 | `audit_model`；离线：`模型审查` |
| **交互式提问确认** | `ask_user` 在会话中插入单选/多选/自定义输入问题卡片（必答校验/默认选项/取消）；提交后自动继续后续步骤并回写答案；会话保存/回放/导出支持；只能提问不修改结构/文件 | 对话消息流内交互卡片 | `ask_user`（计划模式只读放行） |
| **建模分析** | Slab 指标与约束校验、几何测量（距离/键角/二面角，最小镜像，多组）、成键分析、spglib 对称性（空间群/点群/操作/Wyckoff/独立位点）、结构对比（组成/晶格差异/位移 RMSD）、**空间结构拓扑计算与吸附物校验**（周期成键图、键长/键角/配位/连通分量/环秩/孤立原子/重叠、WL 图哈希；内部成键模板图同构与键长偏差、表面接触过短、穿入顶层；阈值 surface_min_factor/internal_min_factor/penetration_tolerance 可调；多吸附物分组联合校验与吸附物间碰撞检查） | 对话 | `inspect_slab`、`measure_geometry`、`analyze_bonds`、`analyze_symmetry`、`compare_structures`、`analyze_structure_topology`；离线：`slab 指标`、`成键分析`、`对称性`、`距离 1 2`、`键角 1 2 3`、`二面角 1 2 3 4` |
| **CHGNet 计算（仅明确要求时）** | 三个内置计算器工具：固定晶胞弛豫（默认 fmax=0.05、保留固定原子）、变胞体相优化（默认 fmax=0.05）、单点能（能量/最大力/RMS 力/应力）；严格串行后台队列，对话自动异步等待；**未得到用户明确 CHGNet 请求时工具层阻止启动，只生成/检查模型** | 对话（仅明确要求） | `chgnet_relax`、`chgnet_bulk`、`chgnet_single_point` |
| **非晶构建智能体** | 五段首尾连接熔融-淬火协议规划/严格校验 + CHGNet AIMD 执行；段间温度、时间、步数、位置/晶胞/速度连续；段边界连续性校验 | 对话 | `plan_amorphous_protocol`、`build_amorphous_structure` |
| **RDF 非晶评估** | 计算径向分布函数 g(r) 与配位数（支持立方/非立方任意周期晶胞 PBC 平移枚举，可算总 RDF 与元素对偏 RDF；返回第一峰/第一谷/第一壳层配位数/长程尾部统计与无序/晶态诊断，输出 CSV 与曲线图 PNG） | 对话 | `calculate_rdf`；离线：`RDF`、`RDF <结构文件>`、`RDF rmax=10` |
| **计算路径构建** | `task-files/<结构>[/ads_<物种>]/<calc>` 标准目录：结构化批量创建+自动规范化名称+补齐 relax+展开 optical/band+自动核验；批量/单个目录创建与核验；`0.model/` 拒绝、`1.job/` 自动改写、路径限工作区 | 智能体 → 构建路径结构（路径智能体）… 弹窗（readme 编码识别/流式工具卡片/核验摘要/目录树实时刷新） | `build_calculation_paths`、`create_directories`、`create_directory`、`check_path_exists`、`get_directory_tree` |
| **计划模式 + 泳道流程图** | 默认计划模式（只读：含 COD/本地检索/协议规划等只读工具 + `present_workflow`）；确认语自动切执行模式并连续执行；中途停下自动续跑 ≤3 次；泳道流程图（横轴=次序、纵轴=智能体/工具泳道）防重叠走线、缩放/拖拽/全屏/步骤详情 | 输入区「执行 / 计划」；智能体菜单；流程图卡片 | `present_workflow` |
| **悬浮当前进度追踪** | 会话框右上角悬浮卡片按实际工具调用实时推进步骤状态（pending/running/done/failed/skipped），显示进度条/当前步骤/下一步/步骤列表；切换会话清空并重放恢复 | 自动生效 | `workflow_progress.py`、`FloatingFlowchart` |
| **智能体界面** | Codex / OpenCode 风格消息流：用户卡片、助手 Markdown 正文、可折叠思考过程、可折叠工具卡片（参数/结果/耗时/截图缩略图，失败自动展开）、通知/错误/回合总结；流式输出、可停止 | 右侧「智能体」面板 | — |
| **长对话上下文** | 会话任务锚点（用户消息 + 最新/最终方案 + 已完成进度台账 + 防示例污染）；`compact_history` 按完整工具调用组裁剪，保留首条需求与最新消息；自动续跑 | 自动生效 | `prompts.build_task_anchor` / `build_progress_ledger`、`chat_panel.compact_history` |
| **会话 / 附件 / 导出** | 新建/切换/删除/重命名/全文搜索；自动保存 `data/sessions/<id>.json`；导出 Markdown / JSON（Ctrl+E）；📎 文件 / 🖼 图像引用、`@路径`、拖拽/粘贴图像、只读文本提取 | 左侧「会话」；文件菜单；输入框按钮 | `sessions.export_session_markdown/json`、`attachments.py` |
| **3D 可视化** | 3Dmol 球棍/空间填充/棍状/线框、晶胞线框、元素标签、固定原子蓝色网格球、选中高亮、周期镜像与跨边界成键、六标准视角、正交/透视投影、点击原子信息、测距、重置、3D 截图、NEB 帧播放 | 3D 视图工具条 + 视图菜单 | 工具调用后自动刷新；`capture_viewer_screenshot` 截图附加给多模态模型 |
| **文档标签 / 文件树 / 设置** | 多页面缩略/折叠/页面菜单、独立撤销重做（60 步）；文件树实时刷新（watcher + 轮询兜底）、文本预览、图片查看器；iOS 双栏设置（模型服务 / 8 个智能体 / 工作区与外观 / 关于） | 标签栏、左侧文件页、顶栏齿轮 | `close_document`、`list_docs`、`undo`、`redo` |

**离线命令补充**：`转换格式 <输入> <输出>`、`COD 检索 TiO2`、`COD 检索 sg:225`、`COD 导入 1010942`、`本地结构检索 UiO-66`、`本地结构导入 crystal:MOFs/UiO/UiO-66.cif`；其余建模/审查命令见 `app/agent/offline.py: HELP_TEXT`。

## 计划模式（PLAN MODE）与流程图

- 右侧对话使用**统一主控建模智能体**（全部 73 个工具开放）；**默认计划模式（只读）**：只放行只读工具（结构/文档查询、位点/终端、`audit_model`、`inspect_slab`、`analyze_bonds`、`analyze_structure_topology`、`analyze_symmetry`、`measure_geometry`、`compare_structures`、`find_inequivalent_adsorption_sites`、`deduplicate_adsorption_configurations`、`list_adsorption_candidates`、`ask_user`、3D 截图、`mp_search`、`cod_search`、`local_structure_search`、`plan_amorphous_protocol`、目录树/路径检查等）与 `present_workflow`；写工具（切面/吸附/保存、`enumerate_adsorption_configurations`、`cod_import_cif`、`local_structure_import`、`convert_structure`、`build_calculation_paths`、`chgnet_*`、`build_amorphous_structure` 等）在执行层被拒绝；`chgnet_*`/非 dry_run 的非晶 AIMD 即使执行模式也需用户明确要求 CHGNet 计算才放行。**
- `present_workflow` 生成泳道流程图（横轴=操作次序，纵轴=智能体/工具泳道，如 MP-CIF / COD 检索 / 本地结构库 / 格式转换 / 建模工具 / 吸附构型构建 / 模型审查 / CHGNet / 非晶构建 / 主控智能体）；支持节点类型、`depends_on`、`true/false`、`loop_back`、`column`；三次贝塞尔大圆角 + 白色衬底 + 开放 V 形箭头；动态列间距/独立端口/独立通道/底部走线走廊防重叠；支持缩放、拖拽、适应窗口、100%、全屏（F11）、点击步骤详情。
- 用户回复「确认执行」「按最终方案执行」「改完直接执行」等自动切执行模式并按最终方案连续执行；执行中模型停下询问时自动续跑（≤3 次/回合）；会话保存并恢复 `mode`、`workflow` 事件。

---

## 核心实现说明

- **COD 模块** `app/core/cod.py`：`build_search_params` / `_formula_candidates`（pymatgen 化学式→Hill 记法空格与无空格候选）/ `_request_json` / `search_cod` / `fetch_cif` / `normalize_record` / `library_info`；httpx 请求、超时 25 s、分页切片与排序；仅联网访问 COD 服务（可用环境变量 `CATALYST_COD_URL` 覆盖基址）。
- **本地补充库** `app/core/local_db.py`：`_build_index` 扫描两个数据源；CoRE CIF 轻量解析晶胞/空间群/元素计数，叠加 `ALL-COF-1242.xlsx`（zip+XML 标准库解析共享字符串与单元格）元数据；VASP/POSCAR 解析晶格与化学式；索引签名（版本+文件数+总大小+最大 mtime）缓存到 `data/local_structure_index.json`；`search_local` 支持关键词（多词 AND）、元素子集、化学式、来源/类别/格式过滤与打分排序；`import_local` 复制或调用格式转换写入工作区并防越界。
- **格式转换** `app/core/format_convert.py`：`detect_format`（显式格式→扩展名/文件名 POSCAR/CONTCAR→文件头嗅探）；CIF/POSCAR/XYZ 走 `app.core.io`（保留 POSCAR Selective dynamics）、XSD/CAR/ARC/PDB 走 ASE 内置读写器；`read_structure_any` / `write_structure_any` / `convert_structure_file`。
- **CHGNet 运行器**：
  - `app/core/chgnet_opt_runner.py`：`--type relax|bulk|single_point`；relax/bulk 通过 `StructOptimizer`（设备 auto→cuda/cpu）优化；relax 把 POSCAR 固定原子转为 ASE `FixAtoms` 约束，输出保留 Selective dynamics；single_point 用 `CHGNet.load(use_device=...)` + `predict_structure` 计算能量/力/应力并原样回写；统一写 `OSZICAR`（VASP 风格能量）、`OUTCAR`（stdout 日志）、`XDATCAR`（标准：头只写一次 + 逐帧 Direct configuration）、`relax.pkl`、`chgnet_result.json`；采用绝对导入 + 启动时把项目根加入 `sys.path`，可被独立子进程执行。
  - `app/core/chgnet_jobs.py`：`ChgnetJobManager` 单工作线程 + FIFO 队列；`start_opt` / `start_single_point` / `start_amorphous`；子进程 stdout 逐行入日志与 tail；取消排队任务不启动、运行中 `taskkill /T /F`（Windows）；解析 `chgnet_result.json`；`status/wait/list_jobs/cancel`。
  - `app/agent/chgnet_tools.py`：三个计算器工具 + 非晶规划/构建工具；运行中返回 `job_id`，`ChatPanel._run_tool_at` 检测 `ASYNC_CHGNET_TOOLS` 后用 QTimer 异步轮询 `poll_async_job` 直到完成，期间状态行显示任务状态/耗时/日志尾行。
- **吸附构型构建** `app/core/adsorption_builder.py`：`find_inequivalent_sites`（spglib 对称操作 + 占位映射并查集归类不等效位点，局部环境签名含配位顶层原子/顶层距离/第二/第三层近邻；spglib 退化回退环境签名分组，并返回对称操作供精确去重）；`_select_single_anchors`（锚定原子按内部成键环境去重，默认遍历全部非等价重原子环境）；`_select_multi_anchor_pairs`（重原子对按元素对/距离/环境去重）；`_parse_azimuth_angles` / `_rotate_adsorbate_about_normal`（单位点绕表面法向方位角采样，保持锚定原子与固定原子标记不变）；`_place_multidentate`（刚体旋转对齐两锚定原子到两位点上方，保持内部键长键角，较低锚定高度=height、较高=height+垂直错位量）；`_chemistry_score`（recommended/extended 优先级评分）；`enumerate_adsorption_configurations` 集成吸附约束、空间拓扑校验、锚定原子成键检查、高度自适应、方位角采样、优先级排序、描述符+对称性空间精确去重、single/multi 交错分组轮询；`summarize_enumeration_markdown` 输出报告。
- **空间拓扑** `app/core/topology.py`：`compute_topology`（单次最小镜像距离矩阵同时完成判键/最短间距/重叠检查，向量化键角统计与异常键角，配位数/连通分量/环秩/孤立原子、WL 图哈希/等价类）、`graph_isomorphic`（元素标签 + WL 颜色细化 + 回溯，用于模板连接关系检查）、`validate_adsorbate_topology`（模板原子数/元素组成/图同构/键长偏差警告、内部键长 <0.75×半径和异常、键角异常、吸附物–表面接触 <0.85×半径和异常过短、重叠/过近、穿入顶层 <-0.30 Å、无吸附接触）、`validate_spatial_topology`、`validate_adsorbate_groups_topology`（多吸附物分组校验 + 组间距离/碰撞/可能成键检查）、`adsorption_descriptor`（接触模式/近邻基底距离/相对高度/内部距离/图哈希）、`configs_are_duplicates`（快速描述符判定）、`surface_symmetry_ops` + `adsorbate_spatial_rmsd` + `structures_are_duplicates`（基底对称操作 + 按元素匈牙利匹配 + 最小镜像的精确空间重复判定）。
- **吸附构型工具** `app/agent/adsorbate_tools.py`：`find_inequivalent_adsorption_sites`（只读）、`enumerate_adsorption_configurations`（写 POSCAR/CIF/XYZ + `.meta.json` 侧车 + `summary.json/md`、可打开候选文档并写入吸附物元数据，支持 azimuth_angles/priority/精确去重，**不启动 CHGNet**）、`analyze_structure_topology`（只读，支持文档/候选文件/吸附物序号/模板、surface_min_factor/internal_min_factor/penetration_tolerance 阈值，自动多吸附物分组联合校验）、`deduplicate_adsorption_configurations`（只读，候选目录/文件列表近似重复归并，接入对称性空间匹配确认）、`list_adsorption_candidates`（只读候选库浏览/筛选，仅列模型）。
- **候选侧车元数据** `app/core/candidate_meta.py`：`load_candidate_meta`（同名 `.meta.json` → 省略扩展名 `.meta.json` → 父目录 `summary.json`）、`candidate_to_adsorbate_entry`（恢复 0-based `added_indices`、位点/锚定/优先级等）、`candidate_doc_meta`；供 `open_structure`/GUI 重新打开候选文件时恢复吸附物元数据。
- **CHGNet 显式授权** `app/agent/chgnet_tools.py`：`text_requests_chgnet` + `_chgnet_launch_guard`；`chgnet_relax` / `chgnet_bulk` / `chgnet_single_point` 及非 `dry_run` 的 `build_amorphous_structure` 未检测到 `controller.chgnet_explicit_request` 时直接返回阻止提示、不提交任务；`ChatPanel._handle_user_text` 按用户消息设置该标记并在计划确认时沿用制定计划时的明确 CHGNet 请求。
- **交互式提问组件** `app/agent/interaction_tools.py`：`normalize_questions` / `build_interaction_payload` / `answers_to_summary` / `ask_user` 工具（1–6 问题、单选/多选/自定义、默认项/必答/取消）。`app/gui/chat_widgets.py:QuestionBlock` 渲染问题卡片并发出 `answered` / `cancelled` 信号；`app/gui/chat_panel.py` 在 `_run_tool_at` 拦截 `pending_interaction`，暂停当前轮并通过 `_begin_pending_question` / `_on_question_answered` / `_cancel_pending_question` 在用户提交后写入工具结果并调用 `_run_tool_at(idx+1)` 自动继续；`sessions.py` 支持 question 事件搜索与 Markdown 导出；`prompts.build_progress_ledger` 纳入已回答结论。
- **RDF** `app/core/rdf.py`：ASE `neighbor_list('ijd', atoms, r_max)` 在任意三斜/立方周期晶胞平移枚举近邻；壳层体积 `4/3π(r_hi³−r_lo³)`，`g(r)=counts·V/(N_A·N_B·shell_vol)`；总 RDF 与元素对偏 RDF；第一峰/第一谷、配位数（累积计数/中心原子数）、长程尾部统计与非晶诊断。
- **非晶协议** `app/core/amorphous.py`：`STAGE_ORDER` 五段、`PRESETS_PS`（image 20/55/50/60/75 ps；standard 2/5.5/5/6/7.5 ps；quick 0.2/0.55/0.5/0.6/0.75 ps）；`build_protocol` 生成 stages 与 segments（斜坡阶段步数整数分配并线性插值目标温度，首段起始=阶段起始，末段结束=阶段结束，子段首尾相连）；`validate_protocol` 校验阶段顺序/形态、温度首尾连接、时间/步数连续、steps×dt=duration、子段步数与时间守恒、总步数上限等；`format_protocol_markdown` 输出参数表与校验清单。
- **AIMD 运行器** `app/core/chgnet_aimd_runner.py`：加载输入结构（format_convert 支持多格式）→ 校验协议 → 一次加载 CHGNet 模型 → 创建共享 `Trajectory` 与 `md_out.log` → 对每个 segment 调 `MolecularDynamics`（首段 `starting_temperature=low_temperature`，后续段 `starting_temperature=None` 复用当前 ASE Atoms 的 position/cell/momenta）→ 段边界断言/记录位置、晶胞、动量一致性 → 分小块运行并打印进度 → 汇总写出 `CONTCAR_amorphous`、`XDATCAR`、`OSZICAR`、`log.dat`、`protocol.json`（含 execution 阶段记录与连续性校验）、`chgnet_result.json`；同时支持参考脚本式单段 AIMD 参数。
- **模型审查 `app/core/audit.py`**：最小镜像距离矩阵；间距/重叠（<0.55×共价半径和严重、<0.75×提示）；成键 1.25×共价半径和、键长统计、配位数、孤立原子；吸附物元数据/连通片段推断、内部成键与键角、锚定原子接触、位点一致性、吸附约束；slab 指标与固定原子；输出 errors/warnings/verdict/info/markdown。
- **建模分析 `app/core/modeling.py`**：`measure_geometry`（最小镜像距离/键角/二面角）、`bond_analysis`、`symmetry_analysis`（spglib，兼容 dict/对象返回）、`compare_structures`（晶格差与最小镜像位移 RMSD）、`slab_metrics`。
- **切晶面 `app/core/surface.py` + `cleave_surface/`**：Material Studio 网格 + pymatgen SlabGenerator；惯用胞约化与 Miller 映射；`place_slab_bottom` 置底（距底 2 Å）、默认真空 18 Å；终端枚举、加帽、固定底层修复。
- **吸附 / 异质结 / NEB / 水盒子 / 分子 / 路径构建**：同 v2.0.0（`adsorb.py` 吸附约束与位点识别；`lattice_match.py` + `hetero.py`；`neb.py` 匈牙利原子匹配 + IDPP/线性；`water_box.py`；`molecules.py` + `templates/poscar/llm`；`path_agent.py` 目录规范/名称规范化/`build_calculation_paths`/确定性核验）。

---

## 项目结构

```
buildmodel-only/
├── main.py                         # 启动入口（--check 自检）
├── run.bat / run_debug.bat         # Windows 启动脚本（CRLF 行尾）
├── requirements.txt / README.md / LICENSE (MIT)
├── config.ini                      # 本机配置（已 .gitignore）
├── data/                           # 运行时数据（已 .gitignore）：
│   ├── sessions/ tmp/ screenshots/ #   会话、临时、截图
│   ├── mp_open_data/mp.db          #   可选离线 MP 晶体库
│   ├── CoRE-COFs_1242-v7.0/        #   本地补充 COF 库（1242 CIF + xlsx 元数据）
│   ├── Crystal_structures-master/  #   本地补充晶体结构集
│   └── local_structure_index.json  #   本地补充库索引缓存（自动生成）
├── workspace/                      # 默认工作区（已 .gitignore）
├── app/
│   ├── paths.py, settings.py, sessions.py
│   ├── core/
│   │   ├── io.py structure.py ops.py surface.py + cleave_surface/
│   │   ├── molecules.py molecule_templates.py molecule_poscar.py molecule_llm.py
│   │   ├── adsorb.py audit.py modeling.py water_box.py water.py
│   │   ├── lattice_match.py hetero.py neb.py
│   │   ├── mp_cif.py + mp_cif_lib/
│   │   ├── cod.py                  # COD 在线检索/下载（新增）
│   │   ├── local_db.py             # 本地补充结构库索引/检索/导入（新增）
│   │   ├── format_convert.py       # CIF/POSCAR/XSD/CAR/ARC/XYZ/PDB 格式转换（新增）
│   │   ├── chgnet_opt_runner.py    # 内置 CHGNet relax/bulk/single_point 运行器（新增）
│   │   ├── chgnet_aimd_runner.py   # 内置五段非晶 AIMD 运行器（新增）
│   │   ├── chgnet_jobs.py          # CHGNet 严格串行 FIFO 任务管理（新增）
│   │   ├── amorphous.py            # 五段非晶协议构造/校验/格式化（参数可自定义）（新增）
│   │   ├── rdf.py                  # 径向分布函数 RDF（立方/非立方任意周期晶胞 PBC，新增）
│   │   ├── topology.py             # 空间结构拓扑计算 / 吸附物校验 / 近似重复描述符（新增）
│   │   ├── adsorption_builder.py   # 不等效位点识别 + 单/多位点吸附构型遍历构建（新增）
│   │   ├── candidate_meta.py       # 候选 .meta.json/summary.json 侧车元数据读取与文档元数据恢复（新增）
│   │   └── attachments.py
│   ├── agent/
│   │   ├── llm.py tools.py modeling_tools.py specialist_tools.py workflow_progress.py prompts.py offline.py path_agent.py
│   │   ├── chgnet_tools.py         # 三个 CHGNet 计算器工具 + 非晶规划/构建工具（新增）
│   │   ├── data_tools.py           # COD / 本地补充库 / 格式转换工具（新增）
│   │   ├── adsorbate_tools.py      # 吸附构型构建智能体工具：不等效位点/遍历构建/空间拓扑/去重（新增）
│   │   └── interaction_tools.py    # 交互式提问工具 ask_user + 问题规范化/答案摘要（新增）
│   └── gui/                        # main_window / chat_panel / chat_widgets / flowchart / viewer / dialogs / ...
│       └── assets/                 # viewer.html, viewer.js, 3Dmol-min.js
└── tests/test_core.py              # 69 项单元测试
```

---

## 测试与其他说明

- 测试：`python -m unittest discover -s tests -v`（69 项，全部通过；覆盖 COD 参数与 mock 检索/导入、本地补充库检索/导入/格式转换、CIF→XSD/CAR/XYZ/PDB/POSCAR 往返、CHGNet 三工具注册/默认 fmax=0.05/串行队列与**显式授权守卫（未授权阻止、dry_run 豁免、意图识别）**、五段非晶协议校验与段间连续性/工具 dry_run、立方与非立方晶胞 RDF、spglib 不等效吸附位点/Cu(100)/Cu(110) hollow4/Pt(111)/Au 掺杂 Cu(111)、单/多位点吸附构型遍历、高度自适应与方位角采样、COOH 多锚定环境、化学优先级、空间拓扑校验（重叠/过短键/断键/异常键角/图同构/WL 哈希置换不变/可配置阈值）、对称性精确去重、多吸附物联合校验与碰撞检测、候选文件/侧车/summary 输出、候选库筛选与侧车元数据恢复、近似重复归并、**ask_user 问题规范化与离屏 Qt 交互卡片（选择/多选/自定义/提交继续/取消/会话回放导出）**、吸附/拓扑工作流进度推进、run.bat CRLF 校验等）。
- `config.ini` 含 LLM API Key 明文（已 `.gitignore`），请勿提交/分享；会话在 `data/sessions/`。
- COD 检索需联网访问 `https://qiserver.ugr.es/cod/`；本地补充库、MP-CIF 与所有建模/审查/格式转换功能离线可用。
- CHGNet 工具依赖本机 `chgnet` / `torch` 与可选 CUDA（`device=auto` 自动回退 CPU）；内置运行器均在本项目 `app/core/` 下，不引用外部 `ChGNetCalculater` 路径；输出写入输入结构所在目录。
- 非晶构建计算量较大，先用 `plan_amorphous_protocol` 核对参数与总步数；`build_amorphous_structure(dry_run=true)` 仅校验/规划；完整 `image` 预设为 260 ps / 260000 步（1 fs），请按资源选择 `quick` / 自定义时长。
- 吸附体系硬约束：表面 a、b ≥ 10 Å（特殊 8–10 Å 可放行，<8 Å 拒绝）；c 方向真空 ≥ 15 Å；吸附物与周期镜像距离 > 5 Å。
- 切晶面后 slab 自动置底（最低原子距底约 2 Å，真空在上方）；切面默认真空 18 Å；写出 CIF/XYZ 不保留 Selective dynamics；3D 周期镜像最多补充 700 个镜像原子（原始 >260 不扩展）。
- 本助手不执行振动频率/ZPE-TS、NEB 能垒、能量台阶图、结构出图或报告撰写。

## 参考项目与致谢

- **Sci-Circle**：cleave-surface 切面、水盒子、晶格参数/重定义、异质结堆叠与失配核验、NEB IDPP、分子生成与「创建路径结构」目录规范/受限目录工具链。
- **Binary-heterojunction**（MIT）：UP/DN 晶格矢量遍历、旋转矩阵、失配率与角度差过滤、按 N(atom) 排序匹配算法。
- **sc 系列工具**：`fixatom`、`split-POSCAR`、`idpp_win`、`cleave-surface`、`mk-back` 等交互与语义参考。
- **MK-MOLE**（MIT）：DeepSeek 流式思考生成 POSCAR 流程、提示词、重试与 POSCAR 严格解析/居中/成键推断。
- **Vasper**（MIT）与 **vasp-agent**：3Dmol 进程内桥接与周期显示、function calling / 计划模式 / 流程图布局思路。
- **MP-cif-data**（MIT）：本地离线 MP 晶体库检索/导出模块（`app/core/mp_cif_lib/`）。
- **Crystallography Open Database (COD)**：<https://qiserver.ugr.es/cod/search.html>，CC0 公共领域晶体结构数据。
- **CoRE-COFs 1242 v7.0** 与 **Crystal_structures**：本地补充结构数据集（位于 `data/`）。
- **CHGNet**（<https://github.com/CederGroupHub/chgnet>）：机器学习势模型与 `StructOptimizer` / `MolecularDynamics` 接口；`chgnet_opt_runner.py` / `chgnet_aimd_runner.py` 为项目内置实现（参考结构优化/单点能/分子动力学脚本流程并集成修复）。
- **ASE**（XSD/CAR/ARC/PDB 读写、FixAtoms、Trajectory/MD）与 **3Dmol.js**（本地渲染）。
