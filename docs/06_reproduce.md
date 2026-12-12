# 06 · 复现步骤

## 一、环境

本仓库只用 Python 标准库之外的 **numpy** 与 **pandas**，不需要 GPU，不需要装 PyTorch。

```text
Python 3.11.9
numpy   2.4.6
pandas  3.1.0
```

安装依赖：

```bash
python -m pip install -r requirements.txt
```

## 二、数据

原始数据已随仓库提交在 `data/raw/`，无需联网即可复跑：

```text
data/raw/covid.train_new.csv   2,493,030 字节
data/raw/covid.test_un.csv       993,442 字节
```

如需重新获取（Kaggle 竞赛 `ml2022spring-hw1` 的公开镜像）：

```bash
# 任选其一
curl -L -o data/raw/covid.train_new.csv \
  https://cdn.jsdelivr.net/gh/Tzu-Kuang/ml2022spring_hw1@main/covid.train_new.csv
curl -L -o data/raw/covid.test_un.csv \
  https://cdn.jsdelivr.net/gh/Tzu-Kuang/ml2022spring_hw1@main/covid.test_un.csv
```

下载后可用 SHA256 校验，值见 [02_data_analysis.md](02_data_analysis.md) 第 1 节。

## 三、一键复现

```bash
# 1) 训练最终模型，写出 submission.csv 与 reports/model_card.json
set PYTHONPATH=src
python -m covid.cli train --model mlp --alpha 0.001 --k 5

# 2) 校验提交文件格式
python -m covid.cli verify

# 3) 跑全部测试并重新生成 docs/05_test_report.md
python run_all_tests.py            # 快速版，约 1 分钟
python run_all_tests.py --full     # 额外重训 MLP 5 折，约 3–5 分钟
```

macOS / Linux 下把 `set PYTHONPATH=src` 换成 `export PYTHONPATH=src`。

## 四、预期输出

`python -m covid.cli train --model mlp --alpha 0.001 --k 5` 大致输出：

```text
file       : .../submission.csv
rows       : 1078
cv RMSE    : 1.0249 +/- 0.0364 (k=5)
train RMSE : 0.9xxx
pred range : [x.xxx, xx.xxx]
model card : .../reports/model_card.json
```

`python run_all_tests.py` 成功时最后一行是：

```text
RESULT: PASS
```

## 五、分步实验（可选）

```bash
python -m covid.cli eda                        # 数据规模、目标分布、基线 RMSE
python -m covid.cli sweep --k 5                # 线性模型 α × top_k 网格
python scripts/experiments.py                  # 特征/目标变换消融
python scripts/tune_mlp.py                     # MLP 结构网格
python -m covid.cli train --model closed_form --alpha 1 --k 5   # 线性对照模型
```

## 六、目录结构

```text
covid-regression/
├── README.md
├── run_all_tests.py            # 一键测试 + 生成测试报告
├── requirements.txt
├── submission.csv              # 最终提交文件（1078 行）
├── data/
│   ├── raw/*.csv               # 课程原始数据
│   └── README.md               # 数据来源与许可说明
├── docs/
│   ├── 01_assignment.md        # 作业原文、选题说明、验收标准
│   ├── 02_data_analysis.md     # 数据核对：目标列、规模、基线
│   ├── 03_design.md            # 方案设计、实验表格、风险
│   ├── 04_prompt_log.md        # 与 Coding Agent 的交互记录
│   ├── 05_test_report.md       # 自动生成的测试报告
│   └── 06_reproduce.md         # 本文件
├── reports/model_card.json     # 最终模型配置与 CV 指标
├── scripts/
│   ├── probe.py                # 列布局与基线探针
│   ├── experiments.py          # 特征/目标变换实验
│   └── tune_mlp.py             # MLP 超参网格
└── src/covid/
    ├── data.py                 # 读取 + 布局校验
    ├── features.py             # StandardScaler、CorrelationSelector
    ├── model.py                # 闭式解岭回归、梯度下降
    ├── nn.py                   # numpy MLP（手写反向传播 + Adam）
    ├── metrics.py              # RMSE / MAE / R²
    ├── evaluate.py             # 切分与 K 折交叉验证
    └── cli.py                  # eda / sweep / train / verify
```

## 七、常见问题

**`ModuleNotFoundError: No module named 'covid'`**
没有设置 `PYTHONPATH=src`。所有命令都应在仓库根目录、且 `src` 在 `PYTHONPATH` 中执行。

**`FileNotFoundError: data file not found`**
`data/raw/` 下缺少 CSV，按第 2 节重新下载。

**`DatasetError: feature columns do not match the documented HW1 layout`**
数据不是 2022 版（例如误用了 2020 版 PM2.5 数据或 2021 版 94 列数据）。本仓库只接受
`37 州 + 5 天 × 16 特征 − 1 个标签列 = 116` 的布局。

**Windows 控制台中文乱码**
测试报告是 UTF-8 的 Markdown，用编辑器打开即可；CLI 输出本身是英文，避免代码页问题。
