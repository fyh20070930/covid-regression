# 01 · 作业原文与选题说明

## 一、课程与作业来源

| 项目 | 内容 |
| --- | --- |
| 课程 | 李宏毅（Hung-yi Lee）Machine Learning 2022 Spring，NTU |
| 课程主页 | https://speech.ee.ntu.edu.tw/~hylee/ml/2022-spring.php |
| 视频（B 站合集） | https://www.bilibili.com/video/BV1J94y1f7u5/ |
| 作业 | HW1 — Regression（COVID-19 阳性率预测） |
| 作业讲解视频 | https://youtu.be/cFIImk_yBTg |
| 作业说明 PDF | https://speech.ee.ntu.edu.tw/~hylee/ml/ml2022-course-data/HW01.pdf |
| 数据与评测 | Kaggle: `ml2022spring-hw1` |

课程主页对 HW1 的原始描述（摘要）：

> HW 1 | 2/18 | Regression | Video | Slide | Code | Kaggle: `ml2022spring-hw1`

课程同时给出四条纪律，本项目在流程上逐条遵守：

1. 作业应独立完成；
2. **不得手工修改预测文件**；
3. 不得与他人共享代码或预测文件；
4. 不得使用额外数据或预训练模型。

## 二、题目内容（依据数据文件核实后的版本）

给定美国各州连续 5 天的 COVID-19 调查特征，预测**第 5 天的阳性检测率** `tested_positive.4`。

- 训练集 `covid.train.csv`：2699 行 × 118 列（`id` + 37 个州 one-hot + 5 天 × 16 个调查特征）；
- 测试集 `covid.test.csv`：1078 行 × 117 列，比训练集恰好少 `tested_positive.4` 一列；
- 指标：RMSE（Kaggle leaderboard 同款）；
- 提交格式：两列 `id,value`，共 1078 行，`id` 与测试集顺序一致。

> **关于目标列的更正**：不少网络资料把本作业写成「PM2.5 预测」或「预测 `tested_positive.2`」。
> 前者是 **2020 版** HW1 的数据集；后者来自 2021 版。2022 版实际数据以
> `tested_positive.4` 为目标，证据见 [02_data_analysis.md](02_data_analysis.md) 第 2 节。
> 本项目一律以磁盘上的真实文件为准。

## 三、本次考核要求与本仓库的对应关系

考核要求：从入门课程中选一个感兴趣的项目，借助 Coding Agent 完成复现；**严禁直接把项目材料交给 AI 读取并生成代码**；在个人 GitHub 仓库归档材料，提交与 AI 的交互对话链接（提示词记录 + AI 输出）与测试结果。

本仓库的落实方式：

| 要求 | 落实位置 |
| --- | --- |
| 选定课程项目 | 本文档 |
| 借助 Coding Agent 复现 | [04_prompt_log.md](04_prompt_log.md) 记录全部指令与 AI 输出 |
| 不直接把材料交给 AI 生成代码 | 未使用官方 starter notebook、未使用任何他人题解代码；只使用作业说明与原始 CSV 数据，代码按本项目自己的设计与测试逐步写出 |
| 归档到 GitHub | 仓库根目录 + 全部 docs |
| 交互对话链接 | 每轮交互的提示词与 AI 输出原文存于 `docs/04_prompt_log.md`，可按提交记录定位 |
| 测试结果 | [05_test_report.md](05_test_report.md)（由 `run_all_tests.py` 自动生成）+ `submission.csv` |

## 四、验收标准（本项目自定，写死在测试里）

1. 数据加载与布局校验通过（2699 × 116 / 1078 × 116）；
2. 5 折交叉验证 RMSE 优于「复制昨日值」基线（1.1003）；
3. 生成的 `submission.csv` 行数、列名、id 顺序、数值范围全部合法；
4. 单元测试与端到端测试全部通过（`python run_all_tests.py`）。

由于 Kaggle 提交需要竞赛账号且本机无法联网提交，**本项目的指标口径是本地 5 折交叉验证 RMSE**，不声称等同于 Kaggle 私榜成绩。
