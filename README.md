# 网约车匹配与 DQN 演示

这是依据论文结构重新编写的核心实现，可实际训练 Q 网络、保存模型，再加载模型做独立评估。重点是可运行演示，不承诺复现论文表中的原数值。没有预设成功率、目标函数或训练曲线。

## 快速开始

建议使用 Python 3.11 或 3.12。在项目根目录执行：

```bash
python -m venv .venv
# macOS 或 Linux
source .venv/bin/activate
# Windows 使用 .venv\Scripts\activate
python -m pip install -r requirements.txt
python run.py --config config/demo.json
```

首次运行会生成 `models/demo/seed_42/best.npz` 和 `results/demo/seed_42/`。为避免误覆盖，已有模型时训练会停止；如需重训，请修改配置中的 `name` 或先自行备份并移走该实验目录。

压缩包中附有本次小规模演示实际生成的模型、测试数据和图片。因此下载后可直接查看 `results/demo/seed_42/figures/`，也可以运行以下命令重新评估已有模型：

```bash
python run.py --config config/demo.json --stage evaluate
python run.py --config config/demo.json --stage plot
```

## 文件夹

- `codes/`：环境、真实匹配算法、Q 网络、经验回放、训练和耐心回归。
- `config/`：45份配置，含快速演示、常规、拼车、特征、消融和真实数据设置。
- `models/`：训练生成的模型。演示模型为本次实际训练所得。
- `results/`：新脚本运行后的日志、逐窗口结果、汇总、动作记录和图片。
- `evaluate/`：独立测试与绘图程序。
- `dataset/`：可运行数据入口，已附滴滴CSV和NYC原始Parquet。
- `results_thesis/`：原压缩包中当前论文各实验的CSV、原始数据、参数和说明，原样保留。
- `figures/`：原压缩包中当前论文各实验的PNG/PDF图，按原目录存放。与新运行生成的图分开。
- `archive.json`：归档源路径、目标路径和SHA-256校验值。

原材料的 `iconip第一版废弃实验` 未纳入当前论文归档。其余实验目录内的数据相关材料和图完整保留；旧脚本没有混入新 `codes/`。`results_thesis/` 中可能有多个原始数据副本，这是为了保留来源关系。

## 运行其他实验

```bash
python run.py --config config/regular/regular_3.json
python run.py --config config/pool/pool_5.json
python run.py --config config/features/pool_F1.json
python run.py --config config/ablation/pool_5_no_warm.json
python run.py --config config/patience.json
python run.py --config config/real/nyc.json
python run.py --suite config/regular
```

单独训练和评估：

```bash
python -m codes.train --config config/regular/regular_5.json
python -m evaluate.run --config config/regular/regular_5.json
python -m evaluate.plot --config config/regular/regular_5.json
```

默认正式配置为10000训练更新步，拼车前2500步用训练窗口的Oracle标签进行交叉熵预训练，随后进行经验回放Q学习。训练窗口预先实际执行三种算法并计时，作为可重复抽样的离线反馈库；Q学习每次仅用所选动作的反馈更新，不是在线持续车辆调度。演示配置缩小了窗口数量、节点数和训练步数。

## 模型如何学习

论文第4章设置折扣因子为0，目标是单窗口即时收益。本实现按此设置回归所选动作的奖励，使用两层ReLU网络、Adam、梯度裁剪、经验回放和ε-greedy。γ=0时目标网络不影响目标值，因此没有加入无效的目标网络更新。训练输入不含Oracle标签、候选算法收益或隐藏的个体耐心。

验证集只用于选择模型；测试时先根据状态完成前向推理并固定动作，再执行三个基准以计算比较结果和Oracle。测试Oracle不反馈给模型。模型选择不保证超过固定算法，曲线也不保证单调。

## 与论文的对应和明确假设

1. 常规匹配实现司机顺序最近邻、最小总距离指派、乘客提议距离偏好匹配。拼车按论文构造所有乘客对，比较两种接驾顺序；实现相似度顺序贪心、乘客对—司机最大权指派后冲突过滤、带乘客占用检查的延迟接受。后两者不保证三元匹配全局最优或经典稳定性。
2. 采用独立窗口；不模拟被拒乘客进入后续窗口、车辆行程占用和长期再定位。已知耐心时将计划延迟提前到耐心阈值并排除接驾不可行边。未知耐心不将个体真实耐心用于候选选择，仅在评价时判断接驾是否成功。
3. 地图、速度、耐心分布和奖励系数来自论文。窗口长度10秒、节点上限150、相似度方向系数1、网络结构和学习率属于为运行补充的配置假设，均可修改。正态分布按原包方式裁剪，非严格拒绝采样的截断分布。
4. 目标值为论文公式的窗口总收益减运行时间惩罚，没有强行缩放成论文表的数值。`reward_scale`只影响训练数值尺度。运行时间为实际测量，不增加人为固定开销；硬件不同会影响奖励和Oracle。
5. `success_rate`为完成数/分配数，`completion_rate`为完成数/请求数。等待时间主列统计成功订单；另列已分配订单等待。无分配窗口成功率记0，汇总同时提供合并计数口径，避免混淆。
6. 三种算法运行时间在窗口内归一化，这要求离线基准执行全部算法。选择器推理及状态构建时间另列 `decision_ms`，总时间另列 `total_runtime_ms`；用于论文式Oracle比较的目标值仅计匹配算法开销，不能直接解释成在线端到端加速收益。
7. 消融去除运行惩罚时只改训练奖励，评估仍使用完整目标，保证可比较。F1—F4确实改变网络输入特征，不是人为调整准确率。
8. 第3章原标签和生成公式缺失。`patience.json`使用公开写在代码中的新增合成规则，报告两种耐心目标各自的R²、MAE、RMSE，不把论文三个得分写入模型输出。模型使用验证集选深度，测试集只评估。
9. 滴滴有供需格网，没有逐订单终点和完整耐心标定表。严格配置 `config/real/didi_*.json` 要求提供 `dataset/cancel_curve.csv`，缺失时明确停止；不会偷偷生成标定数据。可运行的 `config/proxy/didi_*_proxy.json` 明确改用论文正态耐心先验，目的地由需求格网采样，仅作为代理演示。字段为 `wait_s,cancel_probability`，时间严格递增、概率非递减且覆盖0至1。其分布参数应只用训练数据估计。
10. 滴滴时间窗口按前70%训练开发、后30%测试；训练开发段尾20%作验证。论文未完整给出该数据的独立划分，本实现补充此约定。空间采样保留需求权重，司机供给按0.04缩放，节点上限可能改变供需规模，不能当成论文完整大规模复现。
11. NYC按5分钟窗口、上一窗口下车点作司机，抽取240个时间窗口；前70%为训练开发，后30%测试。距离仅用训练截止前已完成订单的OD中位距离估计，缺边用有向最短路径，不连通边不可匹配。区域内距离取0，属于近似。没有将区域编号当坐标，也没有用测试期订单估计距离。
12. `results_thesis/`只作为历史记录，不被训练程序读取。旧数据中规则选择和公式模拟的问题仍然存在，归档不意味着认可其为真实DQN测量结果。

## 实验映射

- 第3章表3.2：`config/patience.json`，新的合成耐心回归演示。
- 第4章表4.5—4.8：`config/regular/`；表4.10—4.11：`config/ablation/regular_*`。
- 第5章表5.4—5.8：`config/pool/`；表5.9：`config/features/`；表5.10：`config/ablation/pool_*`。
- 第6章滴滴与NYC：`config/real/`；数据不足时的明确代理演示在`config/proxy/`。

当前提供核心训练、独立评估与通用图表，不包含自动排版整篇论文的全部合图。所有正式配置未进行耗时的全量训练；请先演示，再选择实验运行。多随机种子可复制配置并修改 `seed`，结果目录会自动区分。
