"""Author the revised, CPU-safe-by-default Part II research notebook."""

from pathlib import Path
from textwrap import dedent
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def build_notebook(root=ROOT):
    def md(value):
        return nbf.v4.new_markdown_cell(dedent(value).strip())

    def code(value):
        return nbf.v4.new_code_cell(dedent(value).strip())

    cells = [
        md(r"""
    # Tier 1 CS2：从历史表现到单地图胜率
    ### Part II · Temporal prediction, regularization and opponent context
    Rain · Ellie · William · Bryan

    **Abstract.** 我们研究：已知对阵地图和双方五人名单后，赛前可获得的历史是否能解释下一张地图的胜负？我们将 player performance、近期队伍状态、地图经验与可用性标记整合，再比较七类概率估计器。研究使用严格按系列时间切分的开发期；最终保留区间另行评价。这里交付新版方法、可执行实验和实现检查。正式的完整开发搜索需要在队友电脑运行后读取结果，不能把合成调试或旧试跑当成新版模型的成绩。

    **阅读顺序：** 研究目标 → 数据与变量 → 训练矩阵 → 模型 → 时间验证 → 运行 → 结果 → 限制。
    完整数学与操作约定见 [Part II methodology](../docs/part2_methodology.md)。
    """),
        code("""
    from pathlib import Path
    import os, sys, json
    for candidate in [Path.cwd(), *Path.cwd().parents]:
        if (candidate / "data/prepared/feature_snapshots.csv").is_file():
            ROOT = candidate
            break
    else:
        raise FileNotFoundError("Open inside a complete project checkout.")
    if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
    import numpy as np
    import pandas as pd
    from IPython.display import display, Markdown, Image
    from src.part2_pipeline import run_part2, study_plan, debug_check
    from src.part2_plots import plot_dimensions, plot_model_comparison
    RUN_STUDIES = os.getenv("CS2_RUN_PART2", "0") == "1"
    PROFILE = os.getenv("CS2_PART2_PROFILE", "standard")
    WORKERS = int(os.getenv("CS2_PART2_WORKERS", "2"))
    DEVICE = os.getenv("CS2_PART2_DEVICE", "auto")
    RUN_DIR = ROOT / "reports/part2_runs" / PROFILE
    CHECK_DIR = ROOT / "reports/part2_protocol_check"
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    """),
        md(r"""
    ## 1 · Estimand 与信息边界

    令 $Y_i=1$ 为 canonical team ID 排序的 Team 1 获胜，目标为
    $$p_i=P(Y_i=1\mid \mathcal I_i).$$
    $\mathcal I_i$ 只包含当前系列开始前已可用的信息，历史系列必须满足 $s_j+24\mathrm h<t_i$，并排除当前整个系列。所有地图按同一系列开赛时间冻结。48 小时版本同时重建特征和划分。地图与名单在真实预测时点是否可知仍需外部时间戳确认，因此当前是**条件回顾性预测**。

    一个地图对应 binary outcome。我们不在这里拟合 multinomial outcome，也不把已打完的 BO3 图数作为赛前输入。当前地图比分、选手当局表现、加时和事后职责标签都不能进入特征。
    """),
        md(r"""
    ## 2 · 数据与候选变量

    | Block | 候选信息 |
    | --- | --- |
    | A · Player | 两队各 KD、APR、KAST、ADR；当前五人估计的等权平均 |
    | B · Roster/form | 同五人共同比赛天数差与 180 天组织胜率差 |
    | C · Map | 当前地图历史平滑胜率差与经验差 |
    | D · Context | 可观测开赛间隔、延迟后地图负荷、年龄、交流语言 |

    各块均保留质量控制列；训练折内拟合缺失填补和标准化。没有测量的年龄、实际交流语言保持缺失；国籍不能代替语言。全部缺失或常数列在该训练折停用。双方同一指标共用尺度。

    距预测 $d$ 天的历史采用 $w=1$ 或 $w=2^{-d/h}$。平滑 KD 是
    $$\widetilde{KD}_p=\frac{\sum_j w_jK_{pj}+r_0k_0}{\sum_jw_jD_{pj}+r_0d_0},\qquad r_0=100,$$
    其中先验率来自预测前 365 天。APR、KAST 和 ADR 使用各自有效回合，不能先按图平均比例后混用分母。Metric-specific 缺失与低历史保留为可审计信息。
    """),
        code("""
    plan = study_plan(ROOT, profile=PROFILE, workers=WORKERS, device=DEVICE)
    from src.research_data import save_json
    save_json(CHECK_DIR / "plan.json", plan)
    display(pd.DataFrame([{
        "Development maps": plan["development_maps"],
        "Fold A training maps": plan["dimensions"]["training_maps"],
        "Active predictors": plan["dimensions"]["active_predictors"],
        "Shared player matrix": str(plan["dimensions"]["shared_player_matrix_shape"]),
        "Core configurations": plan["core_grid_total"]
    }]))
    horizon = pd.DataFrame(plan["horizon_support"])
    display(horizon.pivot(index="horizon", columns="fold", values="training_maps").reindex(plan["requested_training_horizons"]))
    continuity = pd.DataFrame(plan["observed_lineup_overlap"])
    display(continuity[["lag_days", "comparable", "coverage", "exact_five_share", "at_least_four_share"]].round(3))
    display(Markdown("**历史覆盖。** 名单表以队伍、系列赛和实际五人名单为单位。"
        "对每个目标，匹配距离开赛 30–60、60–90、90–120 或 180–210 天的最近可比名单。"
        "重合比例只在可比较的名单中计算，并列出覆盖率。首发差异也可能来自替补或档案间隔。"))
    """),
        md(r"""
    ## 3 · 高维、共线性与 PCA

    先看实际训练矩阵。下图只使用 Fold A 训练前缀，不使用验证胜负。我们将两队标准化后的四项 player metrics 纵向堆叠成 $U\in\mathbb R^{2n\times4}$，估计共享投影 $V_K$。每一方使用同一个 $V_K$；context 与 quality 原列保留。

    这允许压缩相关指标，同时保留同一坐标含义。$K=1,2,3,4$ 在内层时间验证选择；$K=4$ 是完整旋转对照，不能称为降维。解释方差高，并不意味着对胜负有用；低方差方向也可能有预测信息。这里采用 **PCA + logistic**。通常的 PCR 是 PCA + linear regression，不适合作为我们默认的 Bernoulli 概率模型。
    """),
        code("""
    figure_path = plot_dimensions(plan["dimensions"], CHECK_DIR / "figures")
    display(Image(filename=str(figure_path)))
    ratio = plan["dimensions"]["shared_player_explained_variance_ratio"]
    display(Markdown(
        f"训练前缀中，PC1 解释 **{ratio[0]:.1%}** 的四项指标方差，"
        f"前两个解释 **{sum(ratio[:2]):.1%}**。这描述输入结构，尚未证明预测收益。"
    ))
    """),
        md(r"""
    ## 4 · 估计器、正则化与对称性

    Ridge logistic 最小化平均 Bernoulli log loss 加 $\lambda\|\beta\|_2^2/2$；lasso 使用 $\lambda\|\beta\|_1$。截距免罚，代码取 $C=1/(n\lambda)$。候选如下。

    | Estimator | Standard configurations |
    | --- | --- |
    | Unpenalized logistic | 1 |
    | Ridge / lasso | 各 6 个 $\lambda$：$10^{-4},10^{-3},10^{-2},10^{-1},1,10$ |
    | Shared-player PCA + ridge logistic | 4 个 $K$ × 6 个 $\lambda$ = 24 |
    | Cubic spline + ridge logistic | 3/5 个分位节点 × 6 个 $\lambda$ = 12 |
    | Random forest | 500 棵树；深度 3/5/8、叶 10/25/50、特征比例 .5/1，共 18 |
    | Classic gradient boosting | 树数 100/300、学习率 .03/.1、深度 1/2/3、叶 20/50，共 24 |

    总共 91 个核心候选。Spline 仅作用于 form、map win rate、rest proxy 和 load proxy，四项 player metrics 保持线性。重复分位节点合并并记录。RF 与 GB 关闭会破坏时间验证含义的替代验证或随机 early stopping。

    令 $Sx$ 交换双方，所有拟合模型公布
    $$p(x)=\tfrac12\{q(x)+1-q(Sx)\},\qquad p(Sx)=1-p(x).$$
    原始 $q$、交换后的 $q$、对称概率 $p$ 均保存。Coefficient 是原始拟合模型的系数，不能直接称为最终对称概率的 log-odds 效应。0.5 与 form-only 是主要基线；训练先验胜率单独报告为队伍排序诊断。
    """),
        md(r"""
    ## 5 · 时间验证、数据跨度与对手

    - **Fold A/B：** 2026 Q1/Q2；每个训练前缀最后三个月逐月内层调参，整系列不可跨边界。
    - **历史窗口：** 30/60/90/180 天等权、90 天配 30/60 天半衰期、60 天配 30 天半衰期。
    - **训练跨度：** 6/12/18/24 个月及 2024+/2025+，42 个名义组合用固定 ridge 先筛。Wanted 目标从 2025 年起，多个长跨度实际训练键相同；这些结果无法证明真正 24 月最优。
    - **选择规则：** 相对于最低开发 log loss 候选，LL 差不超过 .005 且 Brier 差不超过 .005，优先参考窗口、简单块和稳定模型。这是新版明确的开发规则，不追称为旧试跑的预注册。
    - **不确定性：** 同图、配对系列/14 天/赛事区块 bootstrap；同时报告图等权与系列等权、reliability 与 calibration slope/intercept。区间不能消除反复开发选择的乐观偏差。
    - **对手：** Standard 比较历史赛程强度；extended 增加按月初可用历史估计的联合 Poisson-kills/Binomial-deaths 模型。调整后 KD 与同窗口、同月初更新的原始平滑 KD 比较。聚合资料仍不能识别纯粹个人能力或实际对枪。

    最终 2026-07-01 至数据截止的地图仅在冻结后另行评价。项目曾检查原始比分和标签质量，因此准确说法是“未用于新版调参或模型评价”，而非从未接触任何测试标签。
    """),
        md("""
    ## 6 · 本机检查与队友训练

    默认 Run All 只读取计划、绘制训练输入结构，并对合成数据运行七类估计器。没有正式模型成绩。完整核心搜索：

    ```bash
    python scripts/run_part2.py --doctor
    python scripts/run_part2.py --plan-only --profile standard
    python scripts/run_part2.py --profile standard --device auto --workers 8
    ```

    或在 notebook 中将 `RUN_STUDIES=True` 后运行下一格。`extended` 加入可选 XGBoost 与 joint KD；先安装 `requirements-accelerated.txt`。设备检查读取实际 GPU 型号，CUDA 仅用于可选 XGBoost。PCA、logistic、RF 与 classic GB 使用 CPU。重复运行复用与数据、代码、版本匹配的校验检查点。
    """),
        code("""
    if RUN_STUDIES:
        outcome = run_part2(ROOT, profile=PROFILE, device=DEVICE, workers=WORKERS, run_dir=RUN_DIR)
    else:
        outcome = debug_check(CHECK_DIR / "debug", workers=WORKERS)
    display(pd.DataFrame([outcome]).drop(columns=["selected", "run_dir"], errors="ignore"))
    if outcome.get("synthetic_only"):
        display(Markdown("**实现检查通过；合成样本不提供本项目的预测结果。**"))
    """),
        md("""
    ## 7 · 结果与主要发现

    输入结构的数值与图见第 3 节。完整正式研究运行后，下格从对应运行目录读取模型比较与稳健性结果。旧版 `reports/part2_model/` 保留原试跑证据，其 PCA、spline 和 GB 实现采用了另一套设计。
    """),
        code("""
    summary_path = RUN_DIR / "summary.json"
    if summary_path.exists() and (RUN_DIR / "plan.json").exists():
        completed = json.loads(summary_path.read_text())
        study_inputs = json.loads((RUN_DIR / "plan.json").read_text()).get("research_input_sha256")
    else:
        completed = {}
        study_inputs = None
    if (completed.get("protocol") == plan["protocol"] and completed.get("dataset_result")
            and completed.get("run_status") == "complete" and "models" in completed.get("completed_studies", [])
            and study_inputs == plan["research_input_sha256"]):
        comparison = pd.read_csv(RUN_DIR / "model_comparison.csv")
        display(comparison.sort_values("log_loss"))
        display(Image(filename=str(plot_model_comparison(RUN_DIR))))
        selected = comparison.loc[comparison.selected].iloc[0]
        best = comparison.sort_values("log_loss").iloc[0]
        display(Markdown(
            f"开发最低点估计为 **{best['method']}**；按预定简化规则选择 **{selected['method']}**。"
            "请联合查看配对区间、折间稳定性与校准，不能将开发最优分数当作最终泛化表现。"
        ))
        for name in ["paired_intervals.csv", "sensitivity_comparisons.csv", "robustness.csv",
                     "window_study.csv", "block_ablation.csv"]:
            if (RUN_DIR / name).is_file() and (RUN_DIR / name).stat().st_size > 1:
                display(Markdown(f"**{name}**"))
                display(pd.read_csv(RUN_DIR / name))
    else:
        display(Markdown("**新版正式开发结果待运行。** 当前已完成训练输入结构分析和实现检查，未声称任何模型优于基线。"))
    """),
        md(r"""
    ## 8 · Discussion、测量限制与下一步

    几千张目标图、几十个变量不构成很大的高维计算任务。反复构造严格历史和执行多折搜索才是主要预算。更大的 GPU 不会增加比赛信息，也不会自动减少偏差。使用足够的训练历史，应在现实目标覆盖、转会/名单稳定性与近期预测表现之间比较；当前没有可识别的完整 2022–2026 目标窗口。

    Wanted 使用全时期出场筛选。我们保留该人群的决定不变，并将结论限定于该人群；时间验证不能修复回顾性资格选择。地图已进行本身也是条件选择。未测年龄、语言、正式赛段和逐图职责不作事实填补。24/48 小时只是可用性代理，rest/load 也不是实际比赛结束时间。

    完整训练后先检查 `summary.json` 的完成阶段与失败记录、窗口实际键、配对对照和校准，再 review candidate。`scripts/finalize_part2.py --freeze --run-dir ...` 另行冻结，`--evaluate` 才会触及最终评价。Notebook 与训练脚本均不自动执行它。

    ## References

    [完整方法与执行交接](../docs/part2_methodology.md) ·
    [scikit-learn：PCR / PLS](https://scikit-learn.org/stable/auto_examples/cross_decomposition/plot_pcr_vs_pls.html) ·
    [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) ·
    [XGBoost GPU](https://xgboost.readthedocs.io/en/stable/gpu/) ·
    [NVIDIA 5070 family](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5070-family/).
    """),
    ]
    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata = dict(
        kernelspec=dict(
            display_name="CS2 Analysis (Python 3.12)", language="python", name="cs2-analysis"
        ),
        language_info=dict(name="python", version="3.12"),
        authors=[dict(name="Rain, Ellie, William, Bryan")],
        part2_protocol="part2-roadmap-v2",
        formal_study_executed=False,
    )
    for index, cell in enumerate(notebook.cells):
        cell.id = f"02v2-{index:03d}"
    nbf.validate(notebook)
    return notebook


def write_notebook(root=ROOT):
    path = Path(root) / "notebooks/02_model_training.ipynb"
    nbf.write(build_notebook(root), path)
    print(path)
    return path


if __name__ == "__main__":
    write_notebook()
