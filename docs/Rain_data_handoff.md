# Rain 数据处理交接 V2

2026-11-15。数据源基准为 d6bf3aa7def949f017722d326e4c82497d3e2215。以 Final csv 的五张 aligned 表为主输入，以 11.13 William 的原始 Tier 1 文件补历史。Player Roles - William 与 Final csv 五表值一致，不能拼接成双份数据。

## 直接使用与重建

GitHub 中可直接使用 data/prepared/；dataset_manifest.json 记录每个交付文件的 SHA-256。CSV.GZ 用 pandas.read_csv 直接读取。原始 CSV 与 notebook 保留不改。

已有 uv 环境：

~~~bash
uv sync --group dev
uv run python scripts/prepare_rain_data.py
uv run python -m unittest discover -s tests -v
uv run python scripts/validate_rain_outputs.py
~~~

重现本次验证环境可使用 Python 3.12 和 requirements-preprocessing.txt：

~~~bash
python -m pip install -r requirements-preprocessing.txt
python scripts/prepare_rain_data.py
python -m unittest discover -s tests -v
python scripts/validate_rain_outputs.py
~~~

完整重建产物位于 data/processed/rain_v2/，报告位于 reports/rain_data_v2/。完整历史成员注册表和默认 18m 的原始/交换标准化矩阵可本地重建；用于交接的表和全部预处理状态会复制到 data/prepared/。

敏感性生成用不同目录并保留主交付：

~~~bash
python scripts/prepare_rain_data.py --delay-hours 48 --output data/processed/rain_48h --reports reports/rain_48h --no-publish
python scripts/prepare_rain_data.py --player-days 60 --half-life 30 --output data/processed/rain_w60_h30 --reports reports/rain_w60_h30 --no-publish
~~~

非默认配置不会自动覆盖 data/prepared；需要另行交付时显式给 --publish 一个独立目录。支持主计划的七种 player window/decay 组合，尚未用模型成绩选窗口。

## 本轮整合与数据契约

- 3,569 张 target map，1,652 个有地图的 series，35,690 条 player-map；与上一版 wanted 的地图键完全相同。
- 上游补齐七个地图名、六对比分，修正八个 bestOf；54 个地图/系列赛 context 单元格变化记录在 alignment_repairs.csv。
- 所有 player ID、时间、赛事与六项 performance 均逐项核对原档案；不接受 median 填入的表现，不把系列赛 totals 回填地图。
- 76 个 supplied canonical team IDs 用于目标与对应历史。BetBoom 大小写共享键，Eternal Fire 与 Aurora 分开。其他历史队伍仅用规范化名称的临时键，仍需外部组织 crosswalk。
- 来源胜负字段不是可靠的地图标签。对所有地图统一从修复后的比分重建 Y，保留 original flag、source Y、canonical Y 和 flip；本轮 203 个 target 原 flag 与当前比分结果不一致。
- 方位按 canonical ID 固定排序，与赛果无关。两个版本的 Y 不能脱离其 X/manifest 混用。
- map_result_adjudicated 进入人工复核隔离；正常 13:0 保留，0:1 等不按完整正常地图处理。比分可行不等于外部完赛状态已核实。
- 日期截止源数据 2026-11-07，不能把运行日当作数据截止日。

模型输入只用 features_X_raw.csv 的 allowlist。targets_y.csv 单独按 map_key 连接。feature_snapshots.csv 含 Y 和审计 metadata，不能把整表直接传给模型。

## 历史与公式

所有同 series 地图使用 series start 前冻结的历史；不以第一图结果更新第二图。历史窗口：

$$H_w(i)=\{j:t_i-w\le t_j,\ t_j+\delta<t_i,\ g_j\ne g_i,\ Tier_j=1\},\quad \delta=24h.$$

24h 是可得性代理，不是真实统计发布时间；48h 分支可重建。历史池不被 training horizon L 再截断。test 中已经公开的更早结果可供更晚特征使用，但不能重选模型、窗口和预处理。

每位 player 的历史按指标分别维护有效分子、分母、回合数。默认均匀权重，r0=100；总体 prior 只使用当时过去 365 天的 Tier 1：

$$\widetilde{KD}_p=\frac{\sum\omega K+r_0k_0}{\sum\omega D+r_0d_0},\qquad
\widetilde{APR}_p=\frac{\sum\omega A+r_0a_0}{\sum\omega R+r_0},$$

$$\widetilde{KAST}_p=\frac{\sum\omega R(KAST/100)+r_0c_0}{\sum\omega R+r_0},\qquad
\widetilde{ADR}_p=\frac{\sum\omega R\,ADR+r_0v_0}{\sum\omega R+r_0}.$$

KD 的 prior KPR/DPR 使用同一有效集合；其他指标各用自己的有效历史。KAST/ADR 是源四舍五入值的加权近似。选手历史随 player ID 跨队；团队四项是当前五人等权平均，不是五人 counts 合并后的 pooled ratio。

其余八项按主计划：90 天同五人共同参赛 UTC 日差；180 天 Beta(5,5) map form 差；当前地图 90 天 Beta(2.5,2.5) WR 差；同图 map 数差；observed start-gap 差；delayed observed 7-day map load 差；五人平均年龄差；verified native-communication 差。

无 end time 时 observed gap/load 不宣称等于真实休息/总负担。DOB 和真实沟通语言不在新表中，X15/X16 保留 NA；全缺失训练列明确 inactive。国籍不推算语言，已知三四人的平均不冒充五人平均。可选补证据接口见 data/annotations/README.md。

## 四块模型输入与训练边界

A = 八项 player；B = A + roster/form；C = B + map WR/experience；D = C + rest/load/age/language。全部共享相同质量列、目标地图和 split。

Outer A 验证 2026 Q1；B 验证 Q2；final 训练截止 2026-07-01，reserved test 到 2026-11-08 exclusive。6/12/18/24m、2024+、2025+ 全部有 manifest。wanted 从 2025 年开始，部分 18/24m 没有完整训练跨度，标记保留。

每个 outer training prefix 内，尾端三个完整日历月份依次作 inner validation；只包括当时标签可得的案例，不接触 outer evaluation。Inner 实际 prefix 月数另存，不能把缩短的 inner prefix 称作完整 24m。

72 个 outer + 216 个 inner，共 288 个训练内预处理状态，按 level/fold/horizon/month/block 存放。median/mean/std 仅拟合该训练集合，训练键集合 digest 可核验。两队同指标共享 pooled 参数；std 使用 ddof=0；常数/全缺失列停用。TrainOnlyPreprocessor.from_dict 可加载状态，transform(..., standardize=False) 可供树模型使用同一 imputation。

交换在原始特征上进行，再用同一个已拟合 transform。features_X_swapped_raw.csv 与原 X 同 map_key；差值取负，共同质量 flags 不变。它用于之后计算 q(Sx)，不表示把原 Y 当作交换后训练标签。主模型仍需实现计划中的 p=(q(x)+1-q(Sx))/2；本轮没有训练胜率模型。

PCA projection、spline knots 和超参数选择属于后续模型 pipeline，必须在对应训练折拟合；不能在全期 X 上先做一次再切分。

## Part I 已准备的单位与分母

| 表 | 已准备内容 |
| --- | --- |
| eda_maps | round margin、regulation-only margin、OT rate indicator、OT blocks/rounds、日历 half、event 键；无真实分钟数/veto/实际 pool 时保留 unknown |
| eda_series | 原 1,703 个 wanted series；保留 51 个无 aligned 地图的 summary；BO3 sweep/full 从合法系列赛比分定义 |
| eda_player_map | 原单位 KD/KDA/KPR/APR/KAST/ADR、按指标有效性、角色/国籍/来源、raw counts；不做 median 填补 |
| eda_player_sample_counts | 全期与 snapshot recent90 的有效 maps/series/events/rounds；20 maps + 400 rounds 的 radar 展示门槛 |
| eda_role_window_counts | player × calendar half × 五角色/unknown 的计数，供后续 diversity 与 coverage 分析 |

KD=(K/D)，KDA=(K+A)/D；D=0 时 ratio 未定义。Survival 以 full-map participation 为假设并明确命名。约计 damage=ADR×rounds；ADR/kills 本身不是 damage per kill。本轮没有选“最好/最差”选手、拟合 P90 radar reference、进行 hypothesis tests 或 bootstrap CI。

角色是 retrospective period scouting estimates。全部 target player-map 唯一匹配，但约 35.5% 无法归入五个具体职责，保留 unknown。上游人为限制部分同队职责唯一的规则会影响 role diversity 的解释。队伍语言标签仍是 country/roster proxy，只保存在审计表，不进入 X16。

## 对手调整、筛选与待补事实

historical_opponent_context 和 player_schedule_snapshots 分开交付；只计算历史地图开打前的 form。它们不是已训练的 adjusted KD，也没有悄悄加入主 16 列。方法推导见 Opponent_adjusted_KD.md。

全期出场量筛选使用未来参与信息；保留 wanted 是当前项目的范围选择，不是普适未来队伍的准入规则。47 赛事内额外删 16 series / 15 maps 的量较小，仍不能证明 prediction bias 为零。此次未根据测试成绩改筛选条件。

LAN、stage、TO 实际 map pool/patch、veto、真实结束/公布时点、DOB、实际沟通语言仍缺证据；metadata_requirements.csv 与 plan_completion.csv 明列。当前正式 prospective/LAN primary eligibility 为零，retrospective prototype 可继续。不得用文件夹名 Final 替代这些证据。

先读 reports/rain_data_v2/integration_report.md 和 final_validation.json。下一阶段由 Rain 跑通 logistic/ridge，Bryan 独立复现；之后接 Ellie/William 的 challenger。原始 notebooks 不修改，避免覆盖他人的分析。
