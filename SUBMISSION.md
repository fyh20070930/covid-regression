# 提交入口 · 入门课程项目复现

> 课程作业：从入门课程中选一个项目，借助 Coding Agent 复现，并在个人 GitHub 仓库归档对话记录与测试结果。
> 本项目复现的是**李宏毅 ML2022 Spring HW1（Regression）**，纯 numpy 从零实现，全部内容在本仓库内可核查、可复跑。

## 一、必交材料（直接点）

| 材料 | 链接 | 说明 |
| --- | --- | --- |
| 与 AI 的交互对话 | [docs/04_prompt_log.md](docs/04_prompt_log.md) | 逐轮提示词、AI 输出原文摘录、人工判断、产出文件 |
| 测试结果 | [docs/05_test_report.md](docs/05_test_report.md) | 由 `run_all_tests.py` 自动生成，含 89 个 unittest 明细 |
| 测试报告（可视化） | [docs/submission_handout.pdf](docs/submission_handout.pdf) · [docx](docs/submission_handout.docx) | 两页提交说明，可直接打印/上传 |
| 提交文件 | [submission.csv](submission.csv) | 1078 行 `id,value`，脚本生成，未经手工修改 |
| 复现步骤 | [docs/06_reproduce.md](docs/06_reproduce.md) | 环境、命令、预期输出 |
| 选题与作业原文 | [docs/01_assignment.md](docs/01_assignment.md) | 含「为什么不是 PM2.5」的证据链 |

## 二、结果摘要

| 指标（5 折 CV，seed=0） | RMSE |
| --- | ---: |
| 常数均值基线 | 6.4305 |
| 复制昨日值基线（强基线） | 1.1003 |
| 线性回归（对照） | 1.0534 |
| **MLP（最终提交）** | **1.0249 ± 0.0364** |

- 89 个 unittest 全过；GitHub Actions 每次推送自动复跑；
- 数据：2699×116 训练 / 1078×116 测试，无缺失值，原始 CSV 已入库并附 SHA256。

## 三、一键复跑

```bash
python -m pip install -r requirements.txt
set PYTHONPATH=src
python -m covid.cli train --model mlp --alpha 0.001 --k 5
python run_all_tests.py --full
```

## 四、AI 使用边界

- 未把课程 starter notebook、他人题解代码交给 AI，也未使用额外数据或预训练模型；
- 人的职责：选题、口径判断（目标列 `tested_positive.4`）、验收标准、批评与取舍；
- AI 的职责：按约束实现、写测试、跑实验、生成文档草稿，失败过程（梯度检查首次报错）如实保留。

详细分工见 [docs/04_prompt_log.md](docs/04_prompt_log.md) 第 3 节「如果没有 AI，我会怎么做」。
