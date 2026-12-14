# ♠ BridgeFish V0.2 — 桥牌期望 IMP 分析引擎

**BridgeFish** 是一个面向高水平竞技桥牌牌手的开源赛后复盘与训练分析引擎（类似国际象棋的 Stockfish），基于当前节点庄家合法获得的**不完全信息状态**，通过按花色精确组合分解的条件蒙特卡洛采样、限制性选择贝叶斯修正（Restricted Choice）、双明手求解器（DDS）及一步信息集前瞻（One-Step InfoSet Lookahead）计算所有合法候选出牌的期望 IMP、期望 IMP 损失（EIL, Expected IMP Loss）、成约概率、统计置信区间及整副牌复盘报告。

> **重要声明**：
> 1. 本软件仅用于**赛后复盘与训练**。
> 2. V0.2 仅研究定约确定后的**做庄阶段**，暂不包含叫牌引擎与防守决策评分。
> 3. 默认模式为 **PIMC + DDS**（快速近似，存在 Strategy Fusion 偏差）；可在侧边栏切换为 **一步信息集前瞻（One-Step InfoSet）** 显著缓解两面飞牌等关键节点的 Strategy Fusion 偏差。

---

## 核心特性

- **严格的信息隔离**：真实暗手（东西家未公开牌）绝不进入 `PublicGameState` 或估值引擎；即使导入包含四家完整持牌的 PBN / LIN 文件，暗手也仅用于复盘推进与可选对照展示。
- **严谨的数学与计分标准**：
  - 完整实现 WBF 复式桥牌计分（含成局、小满贯、大满贯、有/无局、加倍与再加倍）及标准 25 档 IMP 换算表，并与 `endplay.types.Contract.score` 穷举交叉校验。
  - **先转 IMP，再求期望**：严格按照 $Q(I, a) = \mathbb{E}[\mathrm{IMP}(S - B) \mid I, a]$ 计算（东西家做庄时自动统一符号确保庄家最大化己方收益），绝不先平均分差再转 IMP。
  - **共样本配对统计检验**：所有候选出牌共享同一批蒙特卡洛样本以降低方差，输出每个动作的标准误（SE）、95% 置信区间以及相对最佳动作的配对差与 p 值；差异不显著时标注为“近似等价（差异不显著）”。
- **估值变化三元分解**：将每步估值变化拆解为 **决策损失（Decision Loss / EIL）**、**信息更新（Information Update）** 与 **模型重估（Model Revaluation）**，避免将运气或新信息误判为庄家失误。
- **贝叶斯信念与条件发牌**：
  - 自动根据未跟牌行为推断防守方缺门。
  - 支持用户配置东西家原始 13 张手牌的花色长度上下限、大牌点（HCP）范围、必持关键大牌、指定牌型（如 `5-3-3-2`、`4333`、`balanced`）及自定义过滤函数。
  - 预留 `DealWeighter` 加权接口（V0.1 默认均匀分布 `UniformWeighter`），便于未来接入叫牌/打牌似然模型。
  - 约束矛盾或采样效率过低时立即明确报错，绝不静默放宽约束。
- **两种另一桌基准模式**：
  - **手动基准分（默认）**：输入另一桌南北视角得分（明确标注为赛后比较基准，非比赛时已知信息）。
  - **研究模式（另一桌定约 DDS）**：输入另一桌定约，由 DDS 对同一批模拟样本逐副计算该定约的基准得分。
- **Stockfish / Lichess 风格前端界面**：
  - 左侧：黑白双色实时估值条（-16 至 +16 IMP，视觉截断并始终显示真实数值）。
  - 中央：交互式四家桥牌桌（庄家与明手可点击合法出牌，支持撤销与历史节点跳转）。
  - 右侧：候选动作评估表（最佳动作绿色高亮）+ 点击查看最终赢墩分布与 IMP 分布图。
  - 下方：整副牌期望 IMP 估值曲线（含 95% 置信带、关键失误标记、历史跳转滑块与变化分解表）。

---

## 目录结构

```text
.
├── app.py                     # Streamlit 前端主入口
├── engine/
│   ├── cards.py               # 桥牌基础数据结构（花色、牌张、手牌、定约、52张唯一性校验）
│   ├── scoring.py             # WBF 复式计分与标准 IMP 换算（含向量化实现）
│   ├── game_state.py          # 严格信息隔离的 PublicGameState 与复盘记录 FullDealRecord
│   ├── parsers.py             # PBN 与 BBO LIN 格式解析器
│   ├── belief.py              # 贝叶斯硬约束验证与 DealWeighter 权重接口
│   ├── sampler.py             # 条件蒙特卡洛发牌器（构造性缺门/关键牌分配 + 拒绝采样）
│   ├── dds_adapter.py         # endplay/DDS 200副批量求解适配器 + SingleDummySolver 抽象接口
│   ├── statistics.py          # 加权统计、配对检验、EIL 分级与估值变化分解
│   └── evaluator.py           # 核心 PIMC 估值引擎（LRU 缓存、中止控制、等价牌合并）
├── ui/
│   ├── styles.py              # 暗色金融/棋类终端样式
│   ├── eval_bar.py            # 左侧黑白估值条
│   ├── table_view.py          # 中央交互桥牌桌
│   ├── candidates_panel.py    # 右侧候选动作表与分布图
│   └── eval_curve.py          # 下方整副牌估值曲线与分解表
├── examples/
│   └── deals.py               # 6 副内置理论与经典测试牌局
├── tests/                     # Pytest 单元测试与理论牌例测试（24 项测试）
├── requirements.txt           # Python 依赖清单
├── pytest.ini                 # Pytest 配置
├── start_windows.bat          # Windows 11 一键安装与启动脚本
└── start.sh                   # Linux / macOS 一键启动脚本
```

---

## Windows 11 安装与一键启动教程

### 环境要求
- **操作系统**：Windows 11（64 位）
- **Python 版本**：推荐 **Python 3.10、3.11 或 3.12（64 位）**（`endplay` 官方提供 Windows 64 位预编译 wheel，内置 DDS C++ 动态库，无需手工编译 C++）。
  - 安装 Python 时请务必勾选 **"Add python.exe to PATH"**。

### 方式一：双击一键启动（推荐）
1. 下载或克隆本仓库到本地目录：
   ```powershell
   git clone https://github.com/yimingzhanggg-byte/hello.git
   cd hello
   ```
2. 双击运行根目录下的 **`start_windows.bat`**。
3. 脚本会自动：
   - 创建独立虚拟环境 `.venv`
   - 安装 `requirements.txt` 中的全部依赖（`endplay`, `streamlit`, `numpy`, `pandas`, `plotly`, `pytest`）
   - 启动本地服务并自动打开浏览器访问 `http://localhost:8501`

### 方式二：PowerShell 手动启动
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

### 运行单元测试
```powershell
.\.venv\Scripts\Activate.ps1
pytest -v
```

---

## 内置 7 副经典理论示例牌局

在左侧边栏「示例牌局」中可直接载入：
1. **标准飞牌（6♠ 黑桃飞牌）**：`AQ654` 对 `873`，对照另一桌 `4♠+2 (+680)`。
2. **安全打法（4♠ 九张将牌防 4-0）**：`AKJ95` 对 `T842`，允许输 1 墩将牌但须防单侧 4-0。
3. **牌型概率（7NT 九张缺 Q 砸 vs 飞）**：经典 *Eight Ever, Nine Never* 场景。
4. **短将吃（4♠ 清将前先在明手将吃）**：必须先在短将牌侧将吃第 3 轮方块，不可急于清三轮将。
5. **两面飞牌（6NT Strategy Fusion 偏差案例）**：`AJ43` 对 `KT92` 缺 `Q8765`，可对比 PIMC 与「一步信息集前瞻」对 Strategy Fusion 偏差的缓解效果。
6. **满贯成约率 vs 期望 IMP 严格排序分歧（6NTX 有局）**：对照他桌 `6NT-3 (-300)`，`♦A`（成约率仅 ~3%）期望 IMP `+3.42` 严格高于 `♦Q`（成约率 ~49%，期望 IMP `+1.11`）。
7. **限制性选择原理（4♠ Restricted Choice 飞牌 vs 砸牌）**：开启「限制性选择贝叶斯修正」后，西家掉下 `♠Q` 使 `♠T` 飞牌成约率与期望 IMP 显著反超 `♠A` 硬砸。

---

## 实测性能基准与测试结果

测试环境：Linux x86_64（Python 3.12.16，`endplay` 0.5.12 + 多线程 DDS `SolveAllBoardsBin` 200 副批处理）。

### 单元测试结果
```text
pytest -v
============================== 37 passed in 6.55s ==============================
```
覆盖原有全部 24 项核心规则测试与新增 13 项 V0.2 回归及理论测试（缓存 `request_id` 回归、配置签名防碰撞、示例 6 真实 `evaluate_node` 成约率 vs 期望 IMP 排序分歧、花色组合分解采样 100% 精确牌型接受率与无偏性校验、`RestrictedChoiceWeighter` 概率修正、`OneStepInfoSetSolver` 缓解 Strategy Fusion、多副牌含 Passout 的 PBN/LIN 解析及 Markdown 复盘报告导出）。

### V0.2 真实计算耗时（实测数据）

| 场景 | 配置 | 实测耗时 | 关键指标 |
| :--- | :--- | ---: | :--- |
| 精确牌型 `4-3-3-3` 条件采样 | 2,000 副 | **143.0 ms** | 接受率 **100.0%** (`2000/2000`) |
| 第 4 墩 PIMC + DDS（V0.2 优化后） | 500 副 | **336.4 ms** | 较 V0.1 (537.5 ms) 提速 **37%** |
| 第 4 墩一步信息集前瞻 (`OneStepInfoSetSolver`) | 500 副 (Top-4) | **1.69 秒** | 对样本数 $N$ 严格线性 |
| 整副牌 12 节点历史曲线 (`evaluate_history`) | 200 副/节点 | **1.89 秒** | 跨节点样本缓存命中 **50%** (6/12) |

> 注：实际耗时取决于当前剩余墩数与 CPU 核心数；已评估节点命中内存 LRU 缓存，切换历史节点瞬时响应。

---

## 已知技术限制

1. **Strategy Fusion（策略融合）偏差**：
   - V0.1 采用 PIMC + DDS：在每个蒙特卡洛样本中，DDS 均持有完全信息。对于类似“两面飞牌（`AJ43` 对 `KT92` 缺 `Q`）”的问题，DDS 在不同样本中可以分别选对方向，导致 PIMC 给出接近 100% 的成约率（而真实单明手最优仅约 50%）。
   - 同时，由于 DDS 也赋予防守方完全信息，因此 **PIMC 估值既不是真实单明手最优期望收益，也不能无条件视为真实做庄价值的严格上界**。
2. **均匀先验假设**：
   - V0.1 在满足硬性约束的牌局上采用均匀分布（`UniformWeighter`），尚未建立基于叫牌进程、首攻约定与防守信号（如 Smith、Lavinthal、长四/顶张）的贝叶斯似然更新模型。
3. **防守出牌不评分**：
   - V0.1 仅评估庄家与明手控制的出牌节点；防守方出牌引起的估值变动全部归类为“信息更新（Information Update）”，不对防守质量打分。
4. **复杂强约束下的拒绝采样效率**：
   - 当用户同时施加极窄的 HCP、精确牌型和多重花色长度限制时，拒绝采样接受率可能偏低；系统已设置上限并在不达标时明确报错，不会静默放宽约束。

---

## 下一版本（V0.2+）开发建议

1. **单明手策略求解器（缓解 Strategy Fusion）**：基于已预留的 `SingleDummySolver` 抽象接口，实现带信息集一致性的浅层决策树 / Alpha-Beta 或 ISMCTS（Information Set MCTS）搜索，并支持用户自定义做庄线路（Line of Play）对比。
2. **贝叶斯叫牌与信号似然模型**：基于已预留的 `DealWeighter` 接口，接入叫牌体系（自然制/精确制）和首攻/信号先验权重，实现真正的后验分布 $P(H \mid I)$。
3. **防守决策引擎与双桌机器人模拟**：扩展至防守方视角 EIL 评价，并接入开源叫牌/打牌模型（如 BEN）自动模拟另一桌基准得分。
4. **结构化条件发牌优化**：引入基于约束规划（CSP / 动态规划按花色分解采样）的发牌器，在极苛刻牌型+HCP 联合约束下仍保持毫秒级采样速度。
