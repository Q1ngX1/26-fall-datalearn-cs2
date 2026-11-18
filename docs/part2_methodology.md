# Part II · Tier 1 CS2 单地图胜率

## 摘要

研究估计已知地图与双方五人名单时，按固定规则排序的 Team 1 赢下一张地图的条件概率。开发期在未来季度比较数据跨度、特征块和七类模型，主要评价 log loss。新版完整实数开发研究尚未运行，现有交付包含研究设计、代码和复现入口。2026 年 7 月起的保留区间未用于调参或评价，项目此前已做过比分与标签的数据质量核对。

## 1 · 预测时点与分析人群

令 $Y_i=1$ 表示按 canonical team ID 排列的 Team 1 获胜，比分用于生成标签。目标是 $p_i=P(Y_i=1\mid\mathcal I_i)$，其中 $\mathcal I_i$ 包含已知地图、名单及此前已可用的历史。每张已进行地图一行，历史冻结在系列赛开始时。若历史系列在 $s_j$ 开始，要求 $s_j+24\mathrm h<t_i$，并排除当前整个系列。48 小时版本使用各自重建的历史和划分。

真实完成、数据公布、地图公告与名单确认的时间尚未完整核实。当前样本描述的是回顾性条件预测，包含不同赛事环境。BO3 系列结果和未开打决胜图的边际概率超出当前目标。当前图的比分、加时、选手表现与实际系列长度，以及事后角色标签，均排除在预测输入之外。

主样本沿用团队批准的 wanted。它保留同历期 Tier 1 地图的 **78.4%**，在已入选赛事内保留 **99.7%**。这表明主要变化来自赛事和参赛人群的选择。入选还依赖全期出场信息，所以结果描述的是该人群的赛前条件预测。向整个 Tier 1 推广需要按预测时点确定资格的队伍和赛事名单。 [数据选择审计](data_workflow.md)

## 2 · 特征、缺失与历史窗口

| 块 | 在前一块基础上加入的候选变量 |
| --- | --- |
| A · Player | 两队各四项 KD、APR、KAST、ADR，共八列 |
| B · Roster/form | 90 天内同五人共同比赛天数差、180 天组织胜率差 |
| C · Map | 90 天内当前地图的平滑胜率与经验差 |
| D · Context | 可观测开赛间隔、延迟后七天地图负荷、年龄和实际交流语言差 |

各块保留相同质量标记，用同一批验证图。选手历史按 player ID 跨队跟踪。距预测 $d$ 天的历史地图权重为 1 或 $2^{-d/h}$。KD 用加权击杀与死亡总量，APR 用助攻与回合总量，KAST 和 ADR 按有效回合加权。比赛前 365 天的汇总率提供 $r_0=100$ 个伪回合的先验。例如

$$\widetilde{KD}_p=\frac{\sum_j w_j K_{pj}+r_0 k_0}{\sum_j w_j D_{pj}+r_0 d_0}.$$

球队取当前五人估计的等权平均。开赛间隔和地图负荷是可得性代理。年龄与交流语言缺乏可靠证据时保持缺失，整列可能在训练折停用。国籍不用于填补语言。训练折拟合中位数、尺度、PCA 载荷与 spline 节点。双方同种选手指标共用尺度。

选手历史窗口是特征的信息范围。模型训练跨度是用于拟合分类器的目标行范围。七种选手配置为 30/60/90/180 天等权、90 天配 30/60 天半衰期、60 天配 30 天半衰期。六种训练跨度为滚动 6/12/18/24 个月与固定 2024+/2025+ 起点，共 42 个名义组合。

| 请求的训练跨度 | Fold A 训练图 | Fold B 训练图 |
| --- | ---: | ---: |
| 最近 6 个月 | 971 | 1,019 |
| 最近 12 个月 | 1,938 | 1,954 |
| 18 个月、24 个月、2024+ 或 2025+ | 1,938 | 2,396 |

每折分别使用相同的 458 和 550 张验证图。表中最后一行的策略在各折实际键集合完全相同，Fold A 的 12 个月也碰到同样的起始边界。早于 2025 年的 CS2 原始地图用于历史 warm-up，其中没有符合当前 wanted 决定的训练目标。检验 2024 年训练案例的增益需要补齐按同口径定义的目标人群。当前能回答的是 6 个月、12 个月与现有全部目标相比的近期预测表现。

名单历史给出一个可观察的时间尺度。以队伍、系列赛和五人名单为单位，在每个滞后区间取最近的可比旧名单。30–60 天区间有 2,249 组可比名单，五人完全相同的比例为 76.8%。90–120 天为 49.4%（2,170 组），180–210 天为 27.2%（2,266 组）。替补、档案空档和参赛频率都会影响这些比例。90 天等权是待检验的参考，可在名单稳定性与个体统计积累之间取舍。跨队保留选手历史，队伍历史再用 exact-five 与 four-overlap 对照。较早的目标案例仍可帮助估计相对稳定的回归关系，因为每行都在自己的开赛时间计算近期特征。

## 3 · 模型与有限搜索空间

设 $q_i=\sigma(\beta_0+x_i^\top\beta)$。Ridge logistic 在平均 Bernoulli log loss 加 $\lambda\|\beta\|_2^2/2$，lasso 加 $\lambda\|\beta\|_1$，截距免罚，代码按训练图数 $n$ 使用 $C=1/(n\lambda)$。无惩罚模型若产生收敛或分离风险，应查看训练诊断。

| 方法 | standard 搜索空间 |
| --- | --- |
| Unpenalized logistic | 1 |
| Ridge logistic | $\lambda\in\{10^{-4},10^{-3},10^{-2},10^{-1},1,10\}$ |
| Lasso logistic | 同 6 个 $\lambda$ |
| Shared-player PCA + ridge logistic | $K=1,2,3,4$ × 6 个 $\lambda$，共 24 |
| Cubic spline + ridge logistic | 3 或 5 个分位节点 × 6 个 $\lambda$，共 12 |
| Random forest | 500 棵树，深度 3/5/8，最小叶 10/25/50，特征比例 0.5/1.0，共 18 |
| Classic gradient boosting | 100/300 棵树，学习率 0.03/0.1，深度 1/2/3，最小叶 20/50，共 24 |

七类共 91 个名义候选，另有跨度筛选与块消融。Classic GB 使用 log loss，关闭随机早停。主要对照含常数 0.5、form-only logistic 和固定 ridge。训练先验胜率单独用于队伍方向的诊断。

**PCA。** 将训练折两队各自的 $n\times4$ 标准化选手矩阵纵向堆成 $U\in\mathbb R^{2n\times4}$。一套载荷 $V_K$ 供双方共用，每队的投影为 $(x-\bar U)V_K$。地图、名单、质量等上下文列绕过 PCA，直接接入 ridge logistic。$K=4$ 是全维旋转检查。Scree plot 和 loadings 描述方差和方向，预测价值由时间验证决定。传统 principal component regression（PCR）在主成分上拟合回归器，常见为线性回归。此处是二分类 PCA + logistic。单纯最大化方差可能丢失与胜负有关的低方差方向。 [scikit-learn 的 PCR 与 PLS 示例](https://scikit-learn.org/stable/auto_examples/cross_decomposition/plot_pcr_vs_pls.html)

**Spline。** Cubic B-spline 作用于选中变量块中可用的 form、当前地图胜率、可观测开赛间隔、延迟地图负荷。重复分位节点去重，边界使用线性外推。基底替换原变量，八个玩家变量及其余项保持线性。若选中的块缺少可弯曲的变量，该分支退化为 ridge，由拟合状态表记录。

**Team-swap symmetry。** 先交换原始两队列并让差值变号，得到 $Sx$，再使用同一拟合变换和模型。输出包含原始概率、交换概率和最终发布概率。

$$p(x)=\frac{q(x)+1-q(Sx)}{2},\qquad p(Sx)=1-p(x).$$

比较 $q$ 和 $p$ 的表现与 swap gap，logistic 系数直接解释原始 $q$。

## 4 · 时间验证、评价与稳健性

| 时间 | 用途 |
| --- | --- |
| 2026 Q1 和 Q2 | 开发外层 Fold A、B，整系列按时间划分 |
| 每个外层训练段末尾三个月 | 逐月内层调参，每月仅用此前已可用的地图结果拟合 |
| 2026-07-01 起 | 保留区间，待冻结配置后另行评价 |

先筛跨度，再作 A/B/C/D block ablation，最后比较模型。新版开发选择使用 $\Delta LL\le0.005$ 且 $\Delta\mathrm{Brier}\le0.005$ 的双容差，两个指标都足够接近时优先较简单方案。这是此次交接明确的开发规则，旧试跑未预注册该约定。外层季度参与开发选择，最低开发分数有选择乐观偏差。最终候选使用 7 月截点前的训练数据。

按图等权计算 $\ell_i=-Y_i\log p_i-(1-Y_i)\log(1-p_i)$ 和 $\mathrm{Brier}=\operatorname{mean}(Y_i-p_i)^2$。log loss 仅为数值稳定以 $10^{-15}$ 作概率裁剪。0.5 基线约为 0.693 和 0.25。AUC、0.5 阈值准确率和每系列总权重为 1 的结果用于辅助解释。

Reliability curve 分箱报告预测均值、实际胜率与样本量。Calibration intercept 与 slope 的理想值分别为 0 和 1。温度缩放 $\sigma(\operatorname{logit}(p)/T)$ 只在独立于基模型拟合的历史尾段拟合，再在未来时段比较。配对区间在同图 log-loss 差上做 2,000 次重采样，分别以整系列、连续 14 天和赛事为区块。区间基于当前开发预测，无法纳入整个搜索过程的不确定性。

稳健性研究考察 24/48 小时代理、$r_0=50,100,200$、充分历史下的未平滑估计、full warm-up、不同名单重叠规则、按月/地图/低历史/近期名单信息的分层，以及地图或系列等权。LAN 对全环境、严格语言定义、年龄和语言覆盖及正式 stage 比较受元数据限制。受阻时记录原因或观测分母，未知环境不算 LAN，近似赛段标签不足以支持正式比较。

## 5 · 对手与赛程

**路线 A · Schedule strength proxy。** 在历史图开赛前，以对手此前 180 天结果计算 $S=(W+5)/(N+10)$。按有效回合及时间权重汇总选手此前的赛程，记录对手回退到先验的份额。将赛程摘要加入原基线，在同一批图上检查增益。历史对手 form 自身仍受赛程影响。

**路线 B · Joint K/D。** 设 $a_p$ 为进攻效应，$b_p$ 为生存效应，$O_j$ 为对方五人，$R_j$ 为回合数，$F_j$ 为己方此前 form 减 0.5。使用 Poisson kills 与 Binomial deaths 的 working composite likelihood，含按地图区分的截距。

$$
\log \mu^K_{pj}=\log R_j+\alpha^K_m+a_p-\overline b_{O_j}+\gamma_K F_j,
\qquad
\operatorname{logit}\pi^D_{pj}=\alpha^D_m+\overline a_{O_j}-b_p+\gamma_D F_j.
$$

选手效应中心化并加 ridge 收缩。在中性对手、中性 form 和共同参考地图下，先算每张图的期望击杀/期望死亡，再求平均。每个 UTC 月初只用此前已可用的滚动历史估计，当月沿用这个快照。对照使用同一月初和历史范围的未作对手调整的平滑 KD，避免将刷新频率的改变解释为调整收益。比较仍包含似然、地图标准和收缩方式的变化，衡量的是整套调整方法的预测价值。检查收敛、对手图连通性、参考地图回退和未知选手。该指标代表标准环境下的条件表现，聚合统计无法识别实际对枪或分离队伍、角色和个人的因果贡献。 [对手调整推导与识别限制](Opponent_adjusted_KD.md)

## 6 · 复现交接

从完整项目副本的根目录运行以下命令。先核对设备信息和计划，再做完整开发研究。

    python -m pip install -r requirements-analysis.txt
    python scripts/run_part2.py --doctor
    python scripts/run_part2.py --plan-only --profile standard
    python scripts/run_part2.py --profile standard --device auto --workers 8

debug 用合成数据检查七种估计器。standard 执行完整核心预算并使用 CPU。extended 增加月度 joint adjusted KD 及八个可选 XGBoost 配置。Fold A 的主矩阵只有 1,938×18 个有效数值，原始 double 矩阵约 0.27 MiB。PCA 使用 3,876×4；单次图级拟合的输入规模很小，预算大部分用于多折重复拟合和重建历史。设备脚本按实际显卡、驱动和 XGBoost 构建选择可选分支。XGBoost 3.4 系列文档列出 CUDA ≥12.9，wheel 的实际驱动要求见安装说明。Windows 使用支持 CUDA 的 wheel 及所需 Visual C++ runtime。 [NVIDIA 5070 系列规格](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5070-family/) · [XGBoost GPU 支持](https://xgboost.readthedocs.io/en/stable/gpu/) · [XGBoost 安装说明](https://xgboost.readthedocs.io/en/stable/install.html)

    python -m pip install -r requirements-accelerated.txt
    python scripts/run_part2.py --profile extended --device auto --workers 8

相同参数重跑时复用校验通过的检查点。可用 `--run-dir` 指定独立目录，或用 `--studies reference,windows,models,robustness,opponent` 选择阶段。省略 windows 时沿用参考窗口。省略 models 时，固定 ridge D 用作下游对照，且不会写最终候选。完整结果位于 `reports/part2_runs/<profile>/`，替代特征放在 `data/processed/part2_variants/`。

| 输出 | 阅读重点 |
| --- | --- |
| plan.json、summary.json、selected_config.json | 已计划和已完成分支、选择依据、覆盖与未冻结状态 |
| window_study.csv、window_by_fold.csv、block_ablation.csv | 数据跨度、评估键重复与特征块贡献 |
| metrics.csv、predictions.csv.gz | 同图配对、折别、原始与对称概率 |
| paired_intervals.csv | log-loss 差与按不同区块重采样的区间 |
| calibration_bins.csv、calibration_diagnostics.csv | 箱内样本量、斜率与截距 |
| sensitivity_comparisons.csv、stratified_metrics.csv、robustness.csv | 匹配比较、分层覆盖与受阻原因 |
| fit_states.json、dimension_diagnostics.json | 预处理、参数、矩阵和训练折内 PCA 诊断 |
| candidate/model.joblib、candidate/references.joblib | 候选与同训练人群的固定基线 |

`reports/part2_model/` 对应较早的试跑。新版输出使用当前 profile、数据和方法。当前已验证合成开发流程、实际输入矩阵、48 小时特征版本与赛事历史隔离。完整实数搜索及队友机器的 CUDA 路径待执行。

## 7 · 冻结与最终评价

阅读开发表后，在同一运行目录冻结所选候选及基线。冻结写入源码、输入、划分和拟合对象的校验值。最终评价在 2026-07-01（含）至 2026-11-08（不含）保留地图上统一运行。固定模型可以使用在每张目标图开赛前已可用的历史结果，拟合参数保持冻结。

    python scripts/finalize_part2.py --freeze --run-dir reports/part2_runs/standard
    python scripts/finalize_part2.py --evaluate --run-dir reports/part2_runs/standard

结果与配对区间写到 `final_evaluation/`，评价入口对该运行目录记录首次执行。报告候选相对固定 ridge、form 与 0.5 的结果。再次开发需要新运行目录；如果已据最终表现调整模型，应为下一版使用更新的保留区间。
