# KD 的相对性与 opponent adjustment

结论：担心成立。相同的历史 KD，可能来自完全不同的对手强度、队友支持、角色与经济环境。KD 仍是可解释的观测表现，但不能直接当作脱离比赛环境的实力。当前方案保留 raw/smoothed KD 基线，并为调整方案保留数据；本轮没有拟合新的 rating model。

## 为什么不能直接用对手 KD 除一下

在没有自杀、队伤或计分误差的简化情形，队伍 A 的总 kills 等于 B 的总 deaths，反之亦然。因此同图的 pooled team KD 近似互为倒数。这不等于“五名选手各自 KD 的平均”互为倒数，也不意味着两名具体选手的 KD 互为倒数。

同图中用对手最终 KD 修正自己的 KD，会重复使用同一结果，并泄露预测目标。把各人的历史 KD 无限制互相递归，也没有自动确定基准、收敛或唯一尺度。对手历史 KD 本身也受他的赛程影响。

真正需要的是统一的统计模型：同时估计选手效果与对手环境，并设置中心约束、收缩和时间边界。数值算法可以迭代求解，但不是随意写一个 KD 的反复相乘公式。

## 已有研究说明什么

- [HLTV: Why fixture difficulty is the key to understanding ratings](https://www.hltv.org/news/44188/why-fixture-difficulty-is-the-key-to-understanding-ratings)：直接研究 CS 对手质量、自身队伍与 rating 的关系，并展示调整后的 rating。它支持需要考虑赛程，不提供本项目的 adjusted-KD 公式。
- [Xu & Moka, 2024, Rating Players of CS:GO Based on Plus/Minus](https://arxiv.org/abs/2409.05052)：研究 regularized linear、logistic 与 Bayesian 的选手参与/团队分差模型。目标是贡献评分，不是本项目的 KD 修正式。
- [Minka et al., 2018, TrueSkill 2](https://www.microsoft.com/en-us/research/wp-content/uploads/2018/03/trueskill2.pdf)：将个人击杀、死亡等统计纳入潜在实力推断。其实验游戏与本项目不同，论文表现不能直接当作 CS2 项目的收益保证。

以下两条路线是根据数据结构提出的设计，不声称是以上来源的原公式。

## 路线 A：先控制过去的 schedule strength

历史地图 j 开始前，对其对手组织 O(j) 定义：

$$S_{O(j)}(t_j^-)=\frac{W_{O(j),180}(t_j^-)+5}{N_{O(j),180}(t_j^-)+10}.$$

W、N 只来自 j 之前且统计已可得的 Tier 1 地图；排除当前整个 series。它是经过平滑的赛程强度 proxy，不等于已校正的纯实力；新队伍没有资料时回到 0.5，并标记 prior-only。

选手 p 在当前时刻 i 的过去 90 天赛程强度：

$$SOS_p(i)=\frac{\sum_{j\in H_p(i)}\omega_jR_jS_{O(j)}(t_j^-)}{\sum_{j\in H_p(i)}\omega_jR_j}.$$

与 KD 使用同一有效历史集合。空历史保持 NA；同时记录自己当时组织的 form、有效回合和对手 prior-only 比例。注意对手强度在历史地图 j 开打前计算，不能用他在当前 i 或全数据末尾的排名回填。

本轮已输出 `historical_opponent_context.csv` 和 `player_schedule_snapshots.csv`。它们不进入主特征矩阵。下一步可预先登记“原 16 项”与“原 16 项 + 双方历史 schedule summaries”在同一验证集的比较。这是对赛程信息增量的检验，不会自动产出 adjusted KD，也不能宣称彻底消除混杂。

## 路线 B：联合估计进攻与生存，再标准化对手

若确实要一个可解释为 KD 的调整量，建议分别建模 K 和 D，保留回合暴露量。对历史地图 j、选手 p、其对方五人集合 O_j(p)，设 a_p 是进攻效果、b_p 是生存效果；m、e 为地图与预定义时代：

$$\log\mu^K_{pj}=\log R_j+\alpha^K_{m,e}+a_p-\frac15\sum_{q\in O_j(p)}b_q+\gamma_K^TZ_{pj},$$

$$\operatorname{logit}\pi^D_{pj}=\alpha^D_{m,e}+\frac15\sum_{q\in O_j(p)}a_q-b_p+\gamma_D^TZ_{pj}.$$

K 使用 Poisson working mean（若有明显 overdispersion，再比较 negative binomial）；D 用 Binomial(R, pi)，符合满图参赛时每回合最多死亡一次。Z 仅放可识别、可信的环境项，例如当时自己队伍 form；没有证据的角色、经济、side、参与回合不补造。部分出场时 R 必须换成真实参与回合，当前源 CSV 尚不能完整核实。

对所有选手联合拟合带 ridge 的 composite objective：

$$\min_{a,b,\alpha,\gamma}\sum_{p,j}\omega_j\left\{\ell_{Pois}(K_{pj};\mu^K_{pj})+\ell_{Bin}(D_{pj};R_j,\pi^D_{pj})\right\}+\lambda\sum_p(a_p^2+b_p^2),$$

$$\sum_pa_p=0,\qquad\sum_pb_p=0.$$

正号/负号含义：对手更能生存时，预期击杀更少；对手进攻更强时，预期死亡更多。因此在同样观测表现下，困难赛程会得到不同的选手效果估计。收缩可降低低样本极端排名，不能创造没有数据的识别信息。

K 与 D 以及同图十人的统计互相依赖，以上写法是 working/composite likelihood，不能把十个人的 K、D 当作相互独立的真实联合生成过程。精确比赛生成模型还需要 kill-event/round 数据与死亡来源，现有汇总 CSV 不足以支持。区间至少按 series/event 或连续时间块重采样，不采用独立 Poisson 标准误作最终结论。

把对手设为同一平均参考 a=b=0，并固定相同地图、时代和 Z=Z0，定义：

$$KD^{std}_{p,m,e}(i)=\frac{\exp(\alpha^K_{m,e}+a_p+\gamma_K^TZ_0)}{\operatorname{logit}^{-1}(\alpha^D_{m,e}-b_p+\gamma_D^TZ_0)}.$$

这是“相同参考环境下，预期 kills / 预期 deaths”，不是 E[K/D]，也不是 raw KD。平均参考因人群与时间窗而变，应明确报告；跨时期比较需固定参考群体。没有绝对、永远不变的个人实力标尺。

## 用当前数据能做到与不能识别的部分

- 有 player IDs、双方五人、地图 K/D 与推算 rounds，可搭建上述简化模型和 schedule baseline。数据处理已保留这些信息。
- 没有“p 杀了 q”的 kill log，不能推断具体对位的交战胜率，也不能把同角色对位当作实际交火。
- 队友长期一起出场，个人、队伍体系、职责与对手效果可能难以分离；比赛网络不连通时，不同组只能靠先验联系。ridge 稳定数值，不证明识别充分。
- 保存、残局、经济、CT/T 分配、替补和选手实际参与 rounds 都会影响 KD。调整对手之后仍只是条件表现估计。
- weighted/pooled KD 不按地图数再除一次；当前 KD 平滑只缓解低样本，不负责修正对手强弱。

## 建议的实施顺序与验收

1. 保留原主计划基线。先检查 schedule coverage、对手网络连通性和阵容共线程度。
2. 优先验证路线 A 的小幅扩展。当前双方 KD 能描述“现在的对手”，但不能自动校正“该选手过去遇到的对手”；两者有不同作用。
3. 路线 B 作为独立 challenger，预先只比较 90/180 天和有限 lambda 网格；不要全时期拟合一次 rating，再回填早期训练行。每个历史预测点 i 的 rating 只能使用 i 之前已可得统计。
4. 在时间验证中比较 raw/smoothed KD、+schedule、standardized KD。默认比较时只替换双方两列 KD，其余特征、样本、预处理、指标、symmetry layer 一致；另登记 added-feature 对照，避免维度改变混淆结论。
5. 只有在相同 Fold A/B 的 log loss、Brier、校准与稳定性支持时才升级主模型。最终测试期间可以用已公开的更早记录更新状态，但不能据测试分数重选 rating 模型、窗口或 lambda。

本轮状态：基础数据与路线 A 所需资料已生成；路线 B 已推导，尚未训练或验证，不能声称调整后一定提高预测能力。
