# 李宏毅 ML2022 HW1 复现：COVID-19 阳性率回归

> 仓库：<https://github.com/fyh20070930/covid-regression>
> **提交入口（必交材料一览）：[SUBMISSION.md](SUBMISSION.md)**

> 课程：李宏毅 Machine Learning 2022 Spring（[B 站合集](https://www.bilibili.com/video/BV1J94y1f7u5/)）
> 作业：HW1 Regression · [作业说明](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2022-course-data/HW01.pdf) · [Kaggle](https://www.kaggle.com/competitions/ml2022spring-hw1)
> 做法：从零用 numpy 写数据校验、标准化、岭回归、梯度下降与 MLP（手写反向传播 + Adam），不依赖 PyTorch / scikit-learn

| 指标（5 折 CV，seed=0） | RMSE |
| --- | ---: |
| 常数均值基线 | 6.4305 |
| 复制昨日值基线 | 1.1003 |
| 线性回归（对照） | 1.0534 |
| **MLP（最终提交模型）** | **1.0249 ± 0.0364** |

- 提交文件：`submission.csv`，1078 行 × `id,value`，经 `verify` 校验通过；
- 测试：**89 个 unittest** 全过，另含数据完整性、基线、提交格式三类验收；
- 全流程可一键复跑：`python run_all_tests.py --full`。

## 一、先说清楚一件事：这不是 PM2.5 作业

网上不少资料把李宏毅 HW1 写成「PM2.5 预测」。那是 **2020 版** 的数据；本仓库复现的是
**2022 版**，任务是预测美国各州第 5 天的 COVID-19 阳性检测率 `tested_positive.4`。

目标列不是靠博客定的，而是靠文件结构推出来的：测试集恰好比训练集少 `tested_positive.4`
这一列，且训练集最后一列就是它。完整证据链见 [docs/02_data_analysis.md](docs/02_data_analysis.md) 第 2 节，
并且已经写成断言 `covid.data.check_layout`——换一份布局不同的数据会直接报错，而不是静默算错。

## 二、快速开始

```bash
python -m pip install -r requirements.txt

set PYTHONPATH=src                      # macOS/Linux: export PYTHONPATH=src

python -m covid.cli eda                 # 数据规模、目标分布、两条基线
python -m covid.cli train --model mlp --alpha 0.001 --k 5   # 训练并写 submission.csv
python -m covid.cli verify              # 校验提交格式
python run_all_tests.py                 # 89 个测试 + 验收，自动生成测试报告
```

约 1 分钟能跑完快速版；`--full` 会额外重训 MLP 的 5 折，约 3–5 分钟。

## 三、结果怎么来的

1. **校验布局**：2699 × 116 / 1078 × 116，列名顺序逐列比对；
2. **强基线**：常数均值 6.4305、复制昨日值 1.1003，后者是真正的门槛；
3. **线性**：正规方程解岭回归，α 与特征数网格搜索，最优 1.0534，已接近线性天花板；
4. **网络**：116→256→128→1 的 MLP，Adam + 早停，5 折平均 1.0249；
5. **证伪的尝试**：日环比差分、交互项、log 目标都试过——差分/交互无收益，log 目标反而升到 2.72，全部放弃并记录在案。

实验表格与失败记录都在 [docs/03_design.md](docs/03_design.md)，没有只挑好看的结果写。

## 四、目录

```text
covid-regression/
├── README.md
├── run_all_tests.py          # 一键测试 + 生成 docs/05_test_report.md
├── submission.csv            # 最终提交（1078 行）
├── data/
│   ├── raw/*.csv             # 课程原始数据（含 SHA256 校验说明）
│   └── README.md
├── docs/
│   ├── 01_assignment.md      # 作业原文、选题说明、验收标准
│   ├── 02_data_analysis.md   # 数据核对与目标列证据
│   ├── 03_design.md          # 方案设计、实验表格、风险
│   ├── 04_prompt_log.md      # 与 Coding Agent 的交互记录（提示词 + AI 输出）
│   ├── 05_test_report.md     # 自动生成的测试报告
│   ├── 06_reproduce.md       # 复现步骤
│   └── submission_handout.pdf # 提交说明（DOCX/PDF 两份，可直接上传）
├── reports/model_card.json   # 最终模型配置与 CV 指标
├── scripts/                  # probe / experiments / tune_mlp
├── src/covid/                # data, features, model, nn, metrics, evaluate, cli
└── tests/                    # 89 个 unittest
```

## 五、和作业纪律的关系

课程主页写明：独立完成、不得手改预测文件、不得共享代码、不得用额外数据或预训练模型。

- 预测文件由 `python -m covid.cli train` 直接生成，`verify` 只校验不修改；
- 没有使用额外数据，没有使用预训练模型，没有引入任何他人题解代码；
- 数据只取了公开竞赛 CSV，来源与哈希写在 [data/README.md](data/README.md)。

## 六、AI 参与方式（对应考核要求）

考核要求「借助 Coding Agent 复现，但严禁把项目材料直接交给 AI 读取并生成代码」。
本仓库的做法是：**人定约束与验收，AI 按约束实现，全过程留痕**。

- 人的决策：选题、确认无 GPU 的可行范围、纠正目标列、定下三条验收红线、否决无收益的特征工程；
- AI 的工作：按约束写实现与测试、跑实验、暴露失败（例如梯度检查第一次是红的）、生成表格与文档草稿；
- 留痕：每轮提示词、AI 输出原文、人工判断都记录在 [docs/04_prompt_log.md](docs/04_prompt_log.md)，配合 Git 提交顺序可核对。

本地会话地址（`127.0.0.1:65294`）无法外网访问，因此以仓库内文档作为对话链接提交；
如果需要网页版对话链接，可额外把该文档的 GitHub 地址作为链接。

## 七、License

代码 [MIT](LICENSE)。数据版权归李宏毅课程与 Kaggle 竞赛所有，仅用于课程作业复现。
