# 建模助手（Catalyst Builder Agent）

> **当前版本：v2.0.0**（2026-12-23）｜专注表面催化建模与模型审查的本地 PySide6 + 3Dmol 桌面应用，无 Web 服务器，配置仅保存在本机 `config.ini`。
>
> 仓库：<https://github.com/moyulyy/buildmodel-only> ｜ 发布：[v2.0.0](https://github.com/moyulyy/buildmodel-only/releases/tag/v2.0.0)

建模助手是面向计算化学 / 表面催化建模的**本地桌面建模智能体**：Python + PySide6 原生窗口 + 内嵌 3Dmol 3D 视图（`QWebEngineView` + `QWebChannel` 进程内桥接，**不启动任何 Web 服务器**）。左侧「文件 / 会话」分段面板、中间 3D 结构视图、右侧「智能体」消息流对话；既可用中文自然语言驱动 LLM 智能体自动调用建模与审查工具，也可用顶部菜单栏「构建 / 编辑」中的图形对话框逐步操作，还内置**离线命令模式**（未配置 LLM 时也能执行常见建模指令）。

**v2.0.0 起仅专注于建模**：应用标题由「表面催化demo」改为「**建模助手**」，移除了 CHGNet 能量计算、能量台阶图、结构出图、写报告、本地知识库与语音输入等非建模 / 计算后处理功能；优化了系统提示词与计算路径构建流程，并新增了一批模型建立与审查工具（几何测量、Slab 指标、成键分析、对称性、结构对比、折回晶胞、移除吸附物、批量 / 结构化路径构建）。

---

## 快速开始

```powershell
# 推荐环境：D:\miniconda3\envs\chem_env（Python 3.11，已含 ase / pymatgen / spglib / PySide6 / httpx）
# 1) 安装依赖
pip install -r requirements.txt

# 2) 启动（以下任一方式）
python main.py
python main.py path\to\POSCAR        # 启动并打开指定结构文件
python main.py --check               # 仅检查依赖与自检核心模块
# 或双击 run.bat（Windows 无控制台窗口，自动寻找 chem_env 的 pythonw.exe）
# 排查启动问题可双击 run_debug.bat（带控制台显示报错）

# 3) 单元测试（48 项）
python -m unittest discover -s tests -v
```

- 依赖见 `requirements.txt`：`PySide6`（含 QtWebEngine）、`numpy`、`scipy`、`ase`、`pymatgen`、`spglib`、`httpx`。**不再依赖** `matplotlib` / `playwright` / `pillow`。
- 默认工作区为项目根目录下的 `workspace/`（首次启动自动创建，也可在界面中切换工作区并保存到 `config.ini`）；`config.ini`、`data/`、`workspace/` 已在 `.gitignore` 中忽略，不会提交。
- 本地 MP 晶体库：`mp_*` 工具读取本地离线 Materials Project SQLite 快照 `data/mp_open_data/mp.db`（约 21 万条，507 MB，不随 Git 仓库提交）。把 `mp.db` 放到 `data/mp_open_data/mp.db`，或用环境变量 `CATALYST_MP_CIF_DB` / `CATALYST_MP_CIF_DIR` 指定路径即可启用；没有该库时 `mp_library_info` 会提示不可用，仍可通过 `open_structure` / `build_molecule` / 离线命令建模。

---

## 功能总览

| 模块 | 功能 | GUI 入口 | 智能体工具（LLM / 离线命令） |
| --- | --- | --- | --- |
| **获取体相 / 晶体** | 本地离线 MP-CIF 晶体库检索与 CIF 导出；打开 POSCAR / CONTCAR / CIF / XYZ | 对话；文件 → 打开结构… / 拖拽文件 | `mp_library_info`、`mp_search`、`mp_import_cif`、`open_structure` |
| **切晶面** | Miller 指数、厚度、真空（**默认 18 Å**）、Top 终端、面内 U×V 超胞、加帽 H、固定底层；惯用胞自动约化为原胞；**slab 自动置于晶胞底部，距底约 2 Å** | 构建 → 切晶面（枚举终端、实时网格） | `cleave_surface`、`list_surface_terminations`（离线：`切 (111) 面，厚度 8，真空 18，4x4 超胞，固定底部 2 层`） |
| **超胞 / 晶格** | a×b×c 超胞、任意 3×3 整数矩阵、Niggli 约化建议、修改 a/b/c/α/β/γ、重定义晶格、翻转真空层、居中 / 设置真空、标准取向 | 构建 → 超胞 / 修改晶格参数 / 重定义晶格 / 翻转真空层 / 居中 / 标准取向 | `build_supercell`、`modify_lattice`、`redefine_lattice`、`suggest_reduced_matrix`、`flip_vacuum`、`center_slab`、`orient_standard` |
| **吸附物** | ontop / bridge / fcc / hcp / hollow4 位点识别（同类型靠近晶胞中心优先）、高度、面内偏移、欧拉旋转、锚定元素、自定义坐标；**强制吸附体系约束** | 构建 → 添加吸附物 / 查看吸附位点 | `find_adsorption_sites`、`add_adsorbate`（离线：`列出 fcc 位点`、`在 fcc 第 1 个位点加 CO，高度 1.8`） |
| **增删改查原子** | 添加 / 修改 / 删除原子、选择、按元素/层/z 范围/固定状态/序号筛选；3D 中 Shift 点击多选 | 编辑 → 添加原子 / 修改原子 / 删除原子 / 选择原子… | `add_atom`、`modify_atoms`、`delete_atoms`、`list_atoms`、`get_structure_info`、`select_atoms`、`clear_selection` |
| **切分原子** | 按固定/自由 T/F → A_fixed / B_free / AB_all；按原子层；按成键片段；按元素；选中/其余 | 编辑 → 切分原子 | `split_structure`（离线：`切分固定原子`、`按层切分 2 份`、`按片段切分`） |
| **固定原子** | 底部/顶部 N 层、z 范围、序号、元素固定 / 取消固定；3D 蓝色线框高亮固定原子 | 编辑 → 固定 / 取消固定 | `fix_atoms`、`unfix_atoms`（离线：`固定底部 2 层`、`固定 z<5`、`取消固定全部`） |
| **结构整理** | 原子坐标折回晶胞 `[0,1)`；移除已记录吸附物恢复清洁基底 | 编辑 → 平移 / 旋转 / 删除原子等 | `wrap_atoms`、`strip_adsorbates`（离线：`折回晶胞`、`移除吸附物`） |
| **生成分子** | 参考 MK-MOLE：LLM 流式推理生成 VASP5 POSCAR（分子式 / 名称 / 英文名 / CAS / SMILES / molfile / 补充说明），严格解析校验、居中、失败关闭思考重试；未配置 LLM 时回退本地 46 个自建分子模板；**不使用 ASE 内置分子库** | 构建 → 生成分子（专用流式对话框） | `build_molecule`、`list_molecules`（离线：`生成分子 苯`） |
| **过渡态插点** | IDPP 或最小镜像线性插值，初末态原子匹配、保留固定标记、3D 逐帧播放、写出 00/POSCAR… | 构建 → NEB 插点 / 写出 NEB 图像 | `neb_interpolate`、`write_neb_images`（离线：`NEB 插点 初态 末态 4 张 写出`） |
| **水盒子** | 三种参数模式（密度↔分子数↔c）、TIP3P / SPC、三斜晶胞、随机种子 | 构建 → 显式水盒子 | `build_water_box`（离线：`构建水盒子 12x12x12 密度 1.0`） |
| **异质结** | 2–4 层直接堆叠、层间距、真空、应变模式、逐层扭转与分数平移、失配核验；UP/DN 晶格矢量遍历匹配 + 一键构建 | 构建 → 构建异质结 / 晶格匹配与异质结构建 | `hetero_stack`、`lattice_match`、`build_hetero_from_match`（离线：`异质结 层1 层2 间距 2.5 真空 15 应变 average`） |
| **平移、旋转** | 向量/沿轴平移并可选折回晶胞；绕 x/y/z/晶格轴/任意向量旋转，整体旋转同步晶胞，局部只转选中原子 | 编辑 → 平移 / 旋转 | `translate_structure`、`rotate_structure`（离线：`沿 z 平移 2.0`、`绕 z 轴旋转 30 度`） |
| **模型审查（全面）** | 原子间距/重叠、成键方式与键长统计、配位数/孤立原子、吸附物内部成键与**内部键角**、锚定原子接触与位点核对、吸附体系约束（a/b、真空、镜像距离）、slab 厚度/底部位置/真空、固定原子；Markdown 报告 | 构建 / 智能体 → 模型审查…；建完模型自动审查兜底 | `audit_model`（可用 `doc` 指定文档）；离线：`模型审查` |
| **Slab 指标与约束检查** | 面内 a/b/γ、c、slab 厚度、底部距晶胞底、顶部真空、c 方向真空、层数与每层原子/固定数、固定原子 z 范围、吸附物镜像距离；校验 a/b ≥ 10 Å（特殊 8–10 Å）、真空 ≥ 15 Å、镜像距离 > 5 Å | 对话 | `inspect_slab`；离线：`slab 指标` / `吸附约束` |
| **几何测量** | 2 原子距离、3 原子键角（第 2 个为顶点）、4 原子二面角（1-based 序号，周期结构自动最小镜像）；支持一次多组测量 | 对话 | `measure_geometry`；离线：`距离 1 2`、`键角 1 2 3`、`二面角 1 2 3 4` |
| **成键分析** | 化学键数量、按元素对键长统计（数量/最短/最长/平均）、各元素配位数、孤立原子、重叠与过近接触、最短原子间距 | 对话 | `analyze_bonds`；离线：`成键分析` |
| **对称性分析** | spglib 空间群符号与编号、点群、Hall 符号、对称操作数、Wyckoff 位置、独立原子位点数、晶系判断（可设 symprec） | 对话 | `analyze_symmetry`；离线：`对称性` / `空间群` |
| **结构对比** | 对比两个文档或文件：原子数、化学式、组成/元素顺序一致性、晶格参数差、同序号原子位移（RMSD / 平均 / 最大位移 / 移动原子数，最小镜像） | 对话 | `compare_structures` |
| **计算路径构建** | 优选 `build_calculation_paths`：按结构化体系列表一次性创建并核验标准 `task-files/<结构>[/ads_<物种>]/<calc>` 目录（自动规范化名称：`*CO`→`ads_CO`、`Cu(111)`→`Cu111`；自动补齐 `relax/`；`optical`/`band` 展开为 `scf`+`opt`；可选子目录 `root` 与 `clean`；自动核验）；`create_directories` 批量创建自定义目录；`create_directory` / `check_path_exists` / `get_directory_tree`；**不创建 `0.model/`、不使用 `1.job/`（旧写法自动改写）**；路径限制在工作区内 | 智能体 → 构建路径结构（路径智能体）… 弹窗（读取根目录 readme，自动识别 UTF-8/BOM/GB18030/GBK/Big5；流式思考与工具卡片；完成显示核验摘要与最终目录树；目录树实时刷新） | `build_calculation_paths`、`create_directories`、`create_directory`、`check_path_exists`、`get_directory_tree`；路径智能体独立工具集（`app/agent/path_agent.py`） |
| **计划模式 + 泳道流程图** | **默认进入计划模式（只读）**：先用 `present_workflow` 推送泳道流程图（横轴=操作次序，纵轴=智能体/工具泳道）并给出分步方案与风险；仅放行只读工具（含新增审查分析工具）+ `present_workflow`，其余工具在执行层拒绝；识别「确认执行」等确认语后自动切到执行模式并按最终方案连续执行；执行中模型停下询问时自动续跑（≤3 次/回合） | 输入区左下角「执行 / 计划」；菜单「智能体 → 计划/执行模式」；流程图卡片嵌入消息流，支持放大/全屏/点击步骤查看详情 | `present_workflow`（steps：title/type/agent/lane/detail/result/status/depends_on/true/false/loop_back/column；可选 lanes/columns/edges） |
| **悬浮当前进度追踪** | 会话框右上角悬浮卡片读取最新流程图，按**实际工具调用**实时推进步骤 `pending → running → done / failed / skipped`，显示完成计数、进度条、当前步骤 / 下一步与可滚动步骤列表；切换会话自动清空并重放恢复 | 自动生效（`app/agent/workflow_progress.py` + `app/gui/flowchart.py: FloatingFlowchart`） | — |
| **智能体对话界面** | Codex / OpenCode 风格消息流：用户卡片、助手 Markdown 正文、可折叠思考过程、可折叠工具卡片（参数/结果/耗时，失败自动展开）、通知/错误/回合总结；流式思考与正文实时输出；可停止生成 | 右侧「智能体」面板 | — |
| **长对话与子智能体** | 每次请求附带【会话任务锚点】（用户消息 + 最新/最终方案 + 已完成进度台账 + 防示例污染纪律）；`compact_history` 以完整工具调用组按条数/字符预算安全裁剪，保留首条需求与最新消息、不留孤立 tool 消息；自动续跑 ≤3 次/回合 | 自动生效 | `prompts.build_task_anchor` / `build_progress_ledger`、`chat_panel.compact_history` |
| **会话管理 / 导出** | 新建 / 切换 / 删除 / 重命名 / 全文搜索（标题与全部消息）；自动保存到 `data/sessions/<id>.json`；导出 Markdown 报告或 JSON 数据（Ctrl+E） | 左侧「会话」分段页；文件 → 导出当前会话 | `sessions.export_session_markdown` / `export_session_json` |
| **输入附件** | 📎 文件 / 🖼 图像引用按钮、`@路径` 自动解析、拖拽 / 粘贴剪贴板图像；文件按预算只读提取（txt/md/csv/json/日志/结构文件等），图像缩略图可点击放大（Office/PDF 仅路径引用，不提取正文） | 输入框右下角 📎 / 🖼；拖拽 / Ctrl+V | 附件元数据保存在会话事件与 LLM 历史（图像以紧凑 `image_path` 存储） |
| **3D 可视化** | 3Dmol 球棍 / 空间填充 / 棍状 / 线框；晶胞线框；元素标签；固定原子蓝色网格球（含周期镜像同步高亮）；选中原子橙色线框；周期镜像原子与跨边界完整键；**六标准视角**（默认正视）；**正交投影（默认）/ 透视投影**；点击原子查看信息（Shift 多选）；测距模式；图例；重置视角；保存 3D 截图；NEB 帧播放 | 3D 视图工具条 + 视图菜单 | 所有工具调用后视图自动刷新；每文档独立撤销/重做（60 步）；`capture_viewer_screenshot` 可将 3D 截图附加给多模态 LLM 查看 |
| **文档标签页** | 多页面缩略 / 折叠 / 页面列表下拉 / 关闭当前、其他、全部；每文档独立撤销重做栈 | 文档标签栏 + 页面下拉菜单 | `close_document`、`list_docs`、`undo`、`redo` |
| **工作区文件树** | 显示工作区全部目录与文件；`QFileSystemWatcher` 实时刷新（保留展开/选中/滚动）+ 轮询兜底；双击结构打开 3D、文本应用内预览、图像查看器；右键资源管理器定位 | 左侧「文件」分段页 | — |
| **设置** | iOS 双栏设置弹窗：模型服务（OpenAI 兼容 Base URL / API Key / 模型 / 思考强度 / Temperature / Max Tokens / 超时 / 测试连接）、智能体（5 个智能体独立模型覆盖与参数）、工作区与外观、关于；仅保存到应用根目录 `config.ini` | 顶栏齿轮 / 帮助菜单 | — |

---

## 计划模式（PLAN MODE）与流程图

右侧对话使用**统一主控建模智能体**（建模、审查、路径目录、MP-CIF 全部工具对其开放）。**默认模式为计划模式（plan）**：新会话、未记录 mode 的历史会话与每次启动均为计划模式；切换会话时恢复该会话保存的 mode；计划模式内严格只读。

1. **只读约束**：计划模式下仅提供只读工具（结构查询、文档/原子列表、吸附位点、表面终端、分子模板、Niggli 建议、`audit_model`、`inspect_slab`、`analyze_bonds`、`analyze_symmetry`、`measure_geometry`、`compare_structures`、3D 截图、`mp_library_info` / `mp_search`、`get_directory_tree` / `check_path_exists`）与 `present_workflow`；写工具（切面、吸附、编辑、保存、`wrap_atoms`、`strip_adsorbates`、`build_calculation_paths`、`create_directory(s)`、`mp_import_cif` 等）即使被模型调用也会在 ChatPanel 执行层被拒绝并返回说明。计划模式不运行离线命令回退、不自动触发模型审查。
2. **流程图**：`present_workflow` 推送**泳道式流程图**：横轴=操作次序（01,02,…，可 `column` 指定），纵轴=各智能体/工具泳道（步骤 `agent` / `lane`，如 MP-CIF / 路径工具 / 建模工具 / 模型审查 / 主控智能体）；支持节点类型 `start/end/process/decision/io/loop`、`depends_on`、`true`/`false`、`loop_back`；卡片为白底圆角+状态色条，连线为三次贝塞尔大圆角+白色衬底+V 形开放箭头；动态列间距 / 独立端口 / 独立通道轨道 / 底部走线走廊防重叠；支持滚轮缩放、拖拽平移、适应窗口、100%、全屏（F11 / 按钮）、点击步骤弹出详情。
3. **确认执行**：方案定稿后回复「确认执行」「按最终方案执行」「改完直接执行」等（问句 / 纯修改意见 / 无方案不触发）→ 自动切到执行模式并注入 `CONFIRMED_PLAN_INSTRUCTION` + 最终方案摘要，主控按最终方案连续执行全部步骤；若本轮同时有修改，先更新流程图再执行。会话保存并恢复 `mode` 与 `workflow` 事件。
4. **自动续跑 / 防漂移**：执行模式若模型在任务未完成时停下询问（「是否需要继续 / 需要我直接执行吗 / 回复继续我就做完」），`looks_like_midway_pause` 检测后自动追加 `AUTO_CONTINUE_INSTRUCTION` 续跑（界面显示“自动继续按方案执行 n/3”），最多 3 次/回合。每次请求附带会话任务锚点：用户真实消息 + 最新/最终方案 + **已完成进度台账**（最近阶段结论 + 关键工具成功产物）+ 反示例污染纪律；`compact_history` 以完整工具调用组为单位安全裁剪，固定保留首条用户需求与最新消息。

---

## 工具清单（共 55 个）

- **结构与文件**：`get_structure_info`、`list_docs`、`list_atoms`、`open_structure`、`save_structure`、`close_document`、`capture_viewer_screenshot`、`undo`、`redo`
- **模型审查与分析**：`audit_model`、`inspect_slab`、`analyze_bonds`、`analyze_symmetry`、`measure_geometry`、`compare_structures`
- **切面与晶格**：`list_surface_terminations`、`cleave_surface`、`build_supercell`、`modify_lattice`、`redefine_lattice`、`suggest_reduced_matrix`、`flip_vacuum`、`center_slab`、`orient_standard`
- **吸附与分子**：`find_adsorption_sites`、`add_adsorbate`、`build_molecule`、`list_molecules`
- **原子与变换**：`add_atom`、`delete_atoms`、`modify_atoms`、`fix_atoms`、`unfix_atoms`、`select_atoms`、`clear_selection`、`split_structure`、`translate_structure`、`rotate_structure`、`wrap_atoms`、`strip_adsorbates`
- **异质结 / NEB 插点 / 水盒子**：`hetero_stack`、`lattice_match`、`build_hetero_from_match`、`neb_interpolate`、`write_neb_images`、`build_water_box`
- **计算路径目录**：`get_directory_tree`、`build_calculation_paths`、`create_directories`、`create_directory`、`check_path_exists`
- **MP-CIF 本地晶体库**：`mp_library_info`、`mp_search`、`mp_import_cif`
- **流程图**：`present_workflow`
- 完整注册表见 `app/agent/tools.py`、`specialist_tools.py`、`modeling_tools.py`（共 55 个工具）。

---

## 离线命令示例

```
结构信息
列出原子 1-10
打开 workspace/examples/Cu_bulk.cif
切 (111) 面，厚度 8，真空 18，4x4 超胞，固定底部 2 层
枚举 (1 1 1) 终端
扩胞 2x2x1
固定底部 2 层
固定 z<7
取消固定全部
列出 fcc 位点
在 fcc 第 1 个位点加 CO，高度 1.8
添加 H 原子在 1,1,15
删除 H 原子
把第 3 个原子改成 N
选择 z>12 的原子
清除选择
沿 z 平移 0.5
绕 z 轴旋转 15 度
折回晶胞
移除吸附物
切分固定原子
按层切分 2 份
生成分子 苯
构建水盒子 12x12x12 密度 1.0
晶格匹配 workspace/examples/graphene.vasp workspace/examples/hBN.vasp k=4 失配率 0.05 角度失配 3
用第 1 个匹配构建异质结
异质结 workspace/examples/Pt111_slab.vasp workspace/examples/Pt111_slab.vasp 间距 2.5 真空 15 应变 substrate 扭转 30
NEB 插点 4 张 写出
写出 NEB 图像到 NEB_images
修改晶格 a=3.7
翻转真空层
居中 真空 15
模型审查
slab 指标
成键分析
对称性
距离 1 2
键角 1 2 3
二面角 1 2 3 4
保存
撤销 / 重做
```

> 吸附体系约束：`add_adsorbate` 强制校验并拒绝不满足条件的放置：表面面内 **a、b ≥ 10 Å**（特殊情况 8–10 Å 可放行并提示，< 8 Å 不允许）、**c 方向真空 ≥ 15 Å**、**吸附物与周期镜像最近距离 > 5 Å**。`inspect_slab` 与 `find_adsorption_sites` 可提前核验；`audit_model` 在审查时再次检查。

---

## 核心算法说明与实现要点

- **切晶面**（`app/core/surface.py` + `app/core/cleave_surface/`，来自 Sci-Circle 内置 cleave-surface，MIT）：
  - Material Studio 表面网格（`mesh_info` / `select_mesh`）+ pymatgen `SlabGenerator` 切割 + 表面重定基到 MS 网格；Top 位置控制终端，厚度取整数个表面周期；可选 H 等加帽；自动枚举不同终端（连续区间中点避免切在原子层内部）。
  - **惯用胞处理**：fcc/bcc 等多格点惯用胞先用对称性约化为原胞并换算 Miller 指数（如 Cu 立方胞 `(100)` → 原胞 `(0 1 1)`），避免对惯用胞直接切 (111) 产生残缺层。
  - GUI 切出的 slab 自动旋转到标准取向并**放在晶胞底部**：`ops.place_slab_bottom(atoms, bottom_gap=2.0)` 使 slab 最低原子距晶胞底面约 2 Å，真空全部留在上方；默认 `vacuum=18 Å` 保证 c 方向真空 ≥ 15 Å。
  - 加帽与固定底层：`cap_surface` 使用带周期平移矢量的邻居列表判键并计算真实键方向，多缺失键按四面体角分配；`fix_layers` 在加帽前按基底 slab 判定，连到固定基底原子的帽子原子一并固定。
- **模型审查**（`app/core/audit.py: audit_structure`）：最小镜像距离矩阵，检查 ① 原子间距/重叠（<0.55×共价半径和为严重重叠，<0.75×为提示）；② 成键方式与键长统计（1.25×共价半径和判键，与 3D 查看器一致）、配位数与孤立原子；③ 吸附物识别（优先 `meta["adsorbates"]` 元数据；缺失时对「金属基底 + 少量非金属」结构按非金属连通片段推断）：内部成键与断裂检测、内部键角检查、锚定原子与表面最近距离、表面成键接触数、高对称位点核对；④ 吸附体系约束（a/b、真空、镜像距离）；⑤ slab 厚度、底部距晶胞底高度、顶部真空、面内 a/b 提示；⑥ 固定原子数量/z 范围与吸附物原子误固定提示；输出 `errors / warnings / verdict / info / markdown`。
- **Slab 指标**（`app/core/modeling.py: slab_metrics`）：基于 `adsorb.surface_metrics`、吸附物元数据/推断、`min_adsorbate_image_distance`、`validate_adsorption_result`、`structure.layer_groups`，返回面内 a/b/γ、c、厚度、底部间距、顶部真空、c 方向真空、分层统计（每层原子/固定数）、固定原子 z 范围、吸附物镜像距离与约束校验结果。
- **几何测量**（`measure_geometry`）：距离 `|r_j − r_i|`、键角 `∠(i–j–k)`（j 为顶点）、二面角 `φ(i,j,k,l)`，周期结构用 ASE 最小镜像矢量。
- **成键分析**（`bond_analysis`）：判键阈值 `1.25 × (共价半径_i + 共价半径_j)`，跳过 <0.35 Å 的重叠；统计键数量/元素对键长、配位数、孤立原子、重叠与过近接触。
- **对称性分析**（`symmetry_analysis`）：调用 spglib `get_symmetry_dataset`（兼容新旧版本返回 dict/对象），返回空间群、编号、点群、Hall、对称操作数、Wyckoff、等价原子、独立位点数与晶格系统。
- **结构对比**（`compare_structures`）：化学式/原子数/组成/元素顺序对比、晶格参数差、同序号原子位移（周期结构分数差先取整再转笛卡尔，即最小镜像位移）得到 RMSD、平均/最大位移与移动原子数。
- **计算路径构建**（`app/agent/path_agent.py`）：
  - `plan_calculation_paths(specs)` 确定性规划：`normalize_dir_name` 规范化结构名/吸附物种（去括号：`Cu(111)`→`Cu111`；去前导 `*` 并加 `ads_` 前缀）；`normalize_calc_types` 映射中英文计算类型并**始终补齐 `relax/`**，`optical`/`band` 展开为 `optical/scf`、`optical/opt`、`band/scf`、`band/opt`；`clean` 在存在吸附物时控制是否同时创建清洁表面目录（默认 false）；`root` 支持在子目录（如 `examples`）下创建 `task-files/`；`dry_run=true` 只规划不落盘。
  - `build_calculation_paths` 逐个调用 `create_directory`（mkdir -p 语义、已存在跳过、同名文件不覆盖、拒绝 `0.model`、旧 `1.job` 自动改写为 `task-files`、越界 `../` 与根目录外绝对路径拒绝、每级目录名仅允许字母/数字/`@`/`-`/`_`），随后对全部规划路径与新建上级目录用 `check_path_exists` 核验，返回 `created / existed / verified / missing / tree`。
  - 路径智能体弹窗：读取根目录 readme（UTF-8 BOM / UTF-16 / GB18030 / Big5 自动识别）或手填需求；流式 LLM 调用受限目录工具（`get_directory_tree` / `create_directory` / `create_directories` / `check_path_exists` / `build_calculation_paths`）；结束后确定性核验全部目录并兜底确保 `task-files/` 存在。
- **吸附体系约束**（`app/core/adsorb.py`）：`surface_metrics` / `surface_adsorption_checks` / `min_adsorbate_image_distance` / `validate_adsorption_result`；`add_adsorbate` 默认 `validate=True` 不满足则抛出 `ValueError`（工具捕获后返回可读错误）。
- **吸附位点**：顶层原子按层聚类；ontop 取顶层原子；bridge 取最近邻原子对中点（最小镜像）；空位用表面二维周期 Voronoi 顶点识别并按到最近顶层原子的距离排序、配位数分类（3 配位且第二层正下方有原子 → hcp，第三层正下方 → fcc，4 配位 → hollow4）；`orient='auto'` 按分子形状自动摆正（线性分子沿法向竖立、≥5 原子平面分子平躺、CO 以 C 端朝下、H2O 以 O 朝下、CH3OH 等以锚定原子朝下）。
- **UP/DN 晶格匹配**（`app/core/lattice_match.py`）：对 UP/DN 面内 a/b 矢量在 `range(-k, k)` 枚举整数线性组合并去重，再两两做窗口化失配配对（长度失配率 `|a1−a2|/(a1+a2)`、角度差 `< angle_tol`），按 `N(atom)=|det N_up|·N_up+|det N_dn|·N_dn` 升序返回；`build_from_match` 用二维 Procrustes 求旋转角并施加共格应变后堆叠。
- **NEB 插点**（`app/core/neb.py`）：同元素内用匈牙利算法按最小镜像位移匹配初末态原子顺序；线性插值走最小镜像位移；IDPP 调用 pymatgen `IDPPSolver`，失败回退线性；相邻帧保持周期连续，所有帧沿用初态固定标记。
- **固定原子 / 元素顺序**：内存使用 ASE `FixAtoms`，写出 POSCAR 时写 `Selective dynamics` 与 `F F F`/`T T T`；所有坐标变换显式 `apply_constraint=False` 并单独搬运固定掩码；任何增删改元素后按元素首次出现顺序稳定分组。
- **晶格修改取向修复**（`ops.modify_lattice`）：新晶胞通过 Kabsch 旋转对齐旧晶胞，修改 a/b/c/角度时保持旧晶胞笛卡尔取向；`keep_fracs=False` 时原子笛卡尔位置严格不变且不折回晶胞。

---

## 项目结构

```
buildmodel-only/
├── main.py                     # 启动入口（--check 自检；无 HTTP 服务）
├── run.bat / run_debug.bat     # Windows 启动脚本
├── requirements.txt
├── README.md / LICENSE (MIT)
├── config.ini                  # 本机配置（已 .gitignore，含 API Key 请勿提交/分享）
├── data/                       # 运行时数据（已 .gitignore）：sessions/、tmp/、screenshots/、分子缓存、
│                               #   mp_open_data/mp.db（可选离线晶体库，507 MB）
├── workspace/                  # 默认工作区（已 .gitignore）
├── app/
│   ├── paths.py, settings.py   # 路径常量、config.ini 读写、5 个智能体默认配置（AGENT_SPECS）
│   ├── sessions.py             # 会话持久化：新建/列表/全文搜索/读取/重命名/删除 + Markdown/JSON 导出
│   ├── core/                   # 无 GUI 依赖的建模与审查算法
│   │   ├── io.py               # POSCAR(VASP5+Selective dynamics)/CIF/XYZ 读写
│   │   ├── structure.py        # 晶格参数、原子层、原子选择器、结构摘要
│   │   ├── ops.py              # 超胞/矩阵变换/晶格/翻转/居中/底部放置/取向/平移/旋转/原子CRUD/固定/切分/wrap_atoms
│   │   ├── surface.py + cleave_surface/   # 切晶面（vendored cleave-surface）
│   │   ├── molecules.py, molecule_templates.py, molecule_poscar.py, molecule_llm.py  # 分子模板/LLM POSCAR（MK-MOLE 式）
│   │   ├── adsorb.py           # 吸附位点识别与放置 + 吸附体系约束校验
│   │   ├── audit.py            # 模型合理性审查（间距/成键/键角/位点/约束/固定原子）+ Markdown 报告
│   │   ├── modeling.py         # 建模辅助分析：几何测量、成键分析、对称性、结构对比、slab 指标
│   │   ├── water_box.py + water.py        # 显式水盒子
│   │   ├── lattice_match.py + hetero.py   # UP/DN 晶格匹配 + 异质结构建
│   │   ├── neb.py              # NEB 插点（IDPP / 线性）
│   │   ├── mp_cif.py + mp_cif_lib/        # 本地离线 MP 晶体库检索 / CIF 导出（mp_search/mp_formula/cif_tools/xrd_tools，MIT）
│   │   └── attachments.py      # 输入框附件引用：@路径解析、附件元数据、只读文本提取、多模态用户内容构造
│   ├── agent/
│   │   ├── llm.py              # OpenAI 兼容 chat/completions：流式 SSE（thinking / content / tool_calls）、参数降级重试、多模态图片
│   │   ├── tools.py            # 工具注册表 + 基础建模工具
│   │   ├── specialist_tools.py # present_workflow / 计算路径目录 / MP-CIF + 计划模式只读集合与执行层守卫
│   │   ├── modeling_tools.py   # inspect_slab / analyze_bonds / analyze_symmetry / measure_geometry / compare_structures / wrap_atoms / strip_adsorbates
│   │   ├── path_agent.py       # 路径智能体：受限目录工具、名称规范化与计算路径规划、build_calculation_paths、确定性核验
│   │   ├── workflow_progress.py# 流程图执行进度跟踪：工具→步骤匹配、失败重试、loop 自动跳过、会话事件重放
│   │   ├── prompts.py          # 建模助手系统提示词、PLAN_MODE_INSTRUCTION、CONFIRMED_PLAN_INSTRUCTION、AUTO_CONTINUE_INSTRUCTION、
│   │   │                       #   build_task_anchor（任务锚点/防示例污染）、build_progress_ledger（进度台账）、workflow_brief 与状态上下文
│   │   └── offline.py          # 离线命令解析器
│   └── gui/
│       ├── main_window.py      # 主窗口 + 顶部菜单 + 文档/会话管理 + 控制器操作（op_*）
│       ├── chat_panel.py       # 统一主控建模智能体：执行/计划模式、只读守卫、确认识别、历史裁剪、任务锚点、自动续跑、流式渲染、自动模型审查兜底、进度追踪
│       ├── chat_widgets.py     # 消息流组件：用户卡片/助手正文/可折叠思考与工具卡片（含截图缩略图）/通知/错误/回合总结/Markdown 渲染/欢迎页
│       ├── flowchart.py        # 泳道流程图 SVG（独立端口/通道轨道/底部走廊防重叠）、FlowchartCard、FlowchartDialog（缩放/拖拽/全屏）、FloatingFlowchart
│       ├── viewer.py + assets/ # QWebEngineView + 3Dmol 面板（viewer.html/viewer.js/3Dmol-min.js）
│       ├── dialogs.py          # 各构建对话框 + 晶格匹配对话框
│       ├── molecule_dialog.py  # 生成分子流式对话框
│       ├── path_agent_dialog.py# 构建路径结构弹窗（readme 编码识别/流式思考与工具卡片/核验摘要/最终目录树/实时刷新）
│       ├── settings_dialog.py  # iOS 双栏设置弹窗：模型服务 / 智能体 / 工作区与外观 / 关于
│       ├── file_panel.py, session_panel.py, image_viewer.py, image_utils.py
│       ├── frame.py, widgets.py, theme.py, icons.py
└── tests/test_core.py          # 48 项单元测试（核心算法、路径智能体/批量构建、计划模式守卫、多模态、模型审查分析工具、进度追踪、流程图走线、会话导出等）
```

---

## 参考项目与致谢

- **Sci-Circle** 的 cleave-surface 切面算法与源码、显式水盒子、晶格参数/重定义、异质结堆叠与失配核验、NEB IDPP、分子生成与翻转真空层思路，以及「智能体 → 创建路径结构」的目录规范、受限目录工具链与「规划 → 输出路径树 → 创建 → 逐一核验」流程（本项目改写为 PySide6 流式弹窗 + 共享目录工具，并补充批量 / 结构化路径构建与确定性核验）。
- **Binary-heterojunction**（MIT）：UP/DN 晶格矢量遍历、旋转矩阵、失配率与角度差过滤、按 N(atom) 排序的匹配算法。
- **sc 系列工具**：`fixatom`（固定原子 F/T 可视化）、`split-POSCAR`（T/F 差分片段 A/B/AB）、`idpp_win`（IDPP 插点）、`cleave-surface`、`mk-back`（翻转真空层）等交互与语义参考。
- **MK-MOLE**（MIT）：DeepSeek 流式思考生成 POSCAR 流程、系统提示词、关闭思考重试、POSCAR 提取/严格解析/居中/成键推断/导出（移植到 `molecule_llm.py`, `molecule_poscar.py`, `molecule_dialog.py`）。
- **Vasper**（MIT）：PySide6 + QWebEngineView + 本地 3Dmol 进程内桥接、3D 周期镜像与跨边界成键显示。
- **vasp-agent**：OpenAI 兼容 function calling 与界面信息架构参考；计划模式只读策略、`present_workflow` schema、流程图节点配色/布局与缩放查看器思路（本项目用 Python 生成 SVG + Qt 渲染，不引入 Web 服务）。
- **MP-cif-data**（MIT）：本地离线 Materials Project 晶体库（`mp_search.py` / `cif_tools.py` / `xrd_tools.py` / `mp_formula.py` 模块内置在 `app/core/mp_cif_lib/`），全程不访问在线 API。
- **3Dmol.js**：本地打包的 3D 分子/晶体渲染库（`app/assets/3Dmol-min.js`）。

---

## 注意事项

- `config.ini` 中 API Key 为明文保存且已 `.gitignore`，请勿提交或分享；会话文件在 `data/sessions/`（含对话内容与结构操作结果，已忽略）。
- 切晶面输入惯用胞会自动约化为原胞，因此 1×1 面内超胞对应原胞表面网格（例如 fcc(111) 为 1 原子/层的六方胞）；需要更大表面请设置 U×V 超胞或随后 `build_supercell`。
- 切面后的 slab 默认在晶胞底部（最低原子距底 2 Å，真空在上方）；如需上下对称真空可用「构建 → 居中 / 设置真空层」。
- 模型审查为几何/成键层面的基础合理性检查（共价半径判键、最小镜像距离、高对称位点偏差等），不替代后续专业计算与人工复核。
- 3D 视图默认最多补充 700 个周期镜像原子（原始原子 > 260 或关闭周期镜像时不做镜像扩展）；大结构可关闭「周期镜像」提升流畅度。
- 写出 CIF/XYZ 不保留 Selective dynamics 约束；需要固定原子请使用 POSCAR/.vasp 格式。
- 生成分子思考强度默认 `high`（可改为 low/max/none）；CAS 检索依赖 PubChem（`pubchem.ncbi.nlm.nih.gov`）网络，不可达时不影响 SMILES / 名称 / 分子式输入；未配置 LLM 时回退本地自建模板。
- 模型输出的思考过程来自服务端返回的 `reasoning_content`（DeepSeek / Kimi 等支持思考的模型）；不返回思考时仅显示工具调用与正文。
- 本助手仅负责建模与模型审查，不执行能量计算、频率、能垒、后处理绘图或报告撰写；用户提出此类需求时会说明当前版本范围。
