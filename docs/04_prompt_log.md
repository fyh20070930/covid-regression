# 04 · 与 Coding Agent 的交互记录

> **记录方式说明**
>
> - 本项目使用的 Coding Agent 是 DeepSeek Harness（deepseek-flash），对话发生在本机会话中，会话地址 `http://127.0.0.1:65294`（本地地址，无法直接分享）。
> - 因此交互以**本文件 + Git 提交记录**的形式归档：每条指令、对应的 AI 输出、人工判断与产出的文件都在下面逐轮列出，Git 历史可核对文件是何时、以什么顺序出现的。
> - **第 1、2 轮是本人输入的原文**；其余轮次是本人在会话中下达的后续指令与 Agent 动作的对应记录，AI 输出为原文摘录（长代码只摘关键片段）。
> - 本文件即最终提交版；在线地址：<https://github.com/fyh20070930/covid-regression/blob/main/docs/04_prompt_log.md>。

## 一、开工前的三条硬约束

在让 Agent 动手前，先定死规则，这也决定了后面所有输出的形态：

| 约束 | 原因 |
| --- | --- |
| 不把课程 starter notebook、他人题解代码交给 AI | 考核明确禁止「直接把项目材料交 AI 读取并生成代码」 |
| 只允许 numpy + pandas，不用 PyTorch / sklearn | 本机无 GPU、无 torch；且手写实现更能体现复现过程 |
| 先写测试与校验，再谈模型效果 | 避免「跑出个数就交」，数据布局、提交格式都要有断言 |

## 二、逐轮记录

### 第 1 轮 · 交底与选题

**提示词（原文）**

> 入门课程 1、李宏毅视频……2、Agent、大模型基础课程……3、李沐《动手学 AI Agent》……考核方式，从入门课程中选取一个感兴趣的项目，借助 Coding Agent 完成项目复现。严禁直接将项目材料交由 AI 读取并生成代码。请在个人 GitHub 仓库归档相关材料，提交内容包含与 AI 的交互对话链接（含提示词记录、AI 输出内容等）以及测试结果；项目无法成功复现的，本项记为不合格。

**AI 输出（摘要）**

- 用 B 站接口核对三个链接的真实内容：`BV1J94y1f7u5` 是李宏毅 ML 2022 全集（90 P），`BV1o3wvzUEDD` 是 2026 版「AI Agent + 大模型」课程（45 P），李沐的 `lists/295037` 是「动手用 AI」合集；
- 检查本机环境：Python 3.11.9，只有 numpy/pandas，**无 torch、无 GPU、无 node**，git 可用；
- 结论：训练 Transformer、微调 Llama、Diffusion 这类作业在本机不可能跑通，选它们等于交不合格；给出 4 个候选并请本人拍板。

**人工判断**

- 选「李宏毅 ML2022 作业 1」，理由：本机纯 CPU 可完整复现，有公开指标可对照；
- 明确没有 LLM API Key，排除一切需要调用外部大模型的方案。

**产出**：无文件，结论进入 [01_assignment.md](01_assignment.md)。

---

### 第 2 轮 · 取数据时发现题目被二手资料写错了

**提示词（本人选择）**

> 李宏毅 ML2022 作业1：PM2.5 预测回归（推荐） / 没有，选不需要 API 的项目

**AI 输出（关键原文）**

> 数据一看就发现：**ML2022 的 HW1 实际是 COVID-19 阳性人数回归，不是 PM2.5**（PM2.5 是 2020 版）。同一个作业位，内容以课程当年数据为准——我按真实数据来做，标题也改准确。

随后打印真实结构：

```text
train: (2699, 118) test: (1078, 117)
state one-hot columns: 37
test columns missing vs train: ['tested_positive.4']
has target tested_positive.2 in test: True
```

> 结构确认了：`test` 正好比 `train` 少**最后一列 `tested_positive.4`**，说明本版任务是「用 5 天共 117 维特征预测第 5 天阳性率」，目标列是 `tested_positive.4`（不是网上常抄的 `.2`，那是 2021 版）。这是数据本身给出的证据，我会写进文档。

**人工判断**

- 接受更正：按真实数据做，文档里写清楚「为什么不是 PM2.5 / 为什么不是 `.2`」；
- 数据从 Kaggle 公开镜像取 CSV（沙箱内 TLS 不通，最后走 CDN 下载），**不碰镜像仓库里的任何代码**。

**产出**：`data/raw/*.csv`、`scripts/probe.py`、[02_data_analysis.md](02_data_analysis.md)。

---

### 第 3 轮 · 先定验收标准，再写代码

**提示词（会话指令）**

> 把验收标准写死在测试里：数据布局、K 折基线、提交格式。

**AI 输出（摘要）**

- 定下三条红线：
  1. 数据必须是 2699×116 / 1078×116，列名顺序全对，否则 `DatasetError`；
  2. 5 折 CV RMSE 必须打赢「复制昨日值」基线 1.1003；
  3. `submission.csv` 必须 1078 行、列名 `id,value`、id 顺序与测试集一致、无负值。
- 对应的实现：`covid.data.check_layout`、`covid.evaluate.cross_validate`、`covid.cli verify`。

**人工判断**：认可。特别要求「目标列判断」也要写成断言，不能只写在文档里。

---

### 第 4 轮 · 写实现与测试（89 个测试）

**提示词（会话指令）**

> 先写 `data / features / model / nn / metrics / evaluate / cli`，再写 unittest，覆盖形状、异常、边界；MLP 要有梯度检查。

**AI 输出（摘录）**

- 包结构：`src/covid/{data,features,model,nn,metrics,evaluate,cli}.py`；
- 测试：`tests/test_{data,features,model,metrics,nn,end_to_end}.py`，合计 89 个测试方法；
- 关键测试：用有限差分对 MLP 的每一层权重、偏置做梯度校验，容差 1e-7。

**一次真实的失败与修复**（保留，未隐藏）：

```text
FAIL: test_analytic_weight_gradients_match_finite_differences
AssertionError: False is not true : max diff 0.9568046001022974
Ran 89 tests in 0.538s
FAILED (failures=1, skipped=1)
```

**人工判断**：先怀疑实现，再怀疑测试。定位结果是**测试代码**写错——有限差分扰动的是 `W.copy()` 的副本，模型权重根本没变。

**AI 输出（修复说明）**

> 偏置的梯度检查过了、权重的没过，说明问题在扰动对象：`base` 里放的是副本，扰动副本当然不影响模型。改成直接扰动 `model.weights_[layer]`。

修复后：

```text
Ran 89 tests in 0.528s
OK (skipped=1)
```

**产出**：`src/covid/*`、`tests/*`、`run_all_tests.py`。

---

### 第 5 轮 · 模型实验：先打基线，再堆容量

**提示词（会话指令）**

> 线性模型先扫 α 和特征数，再试特征/目标变换，最后调 MLP；每个实验都要留下真实表格。

**AI 输出（关键结果）**

```text
closed_form   alpha=1.0  top_k=None  mean RMSE 1.0613
closed_form   alpha=1.0  top_k=20    mean RMSE 1.0534   <- 线性最优
mlp  (64,32)   lr 3e-3  e600          mean RMSE 1.1035
mlp  (128,64)  lr 1e-3  e1200         mean RMSE 1.0431
mlp  (256,128) lr 5e-4  e1500         mean RMSE 1.0249   <- 最终模型
```

以及一条被证伪的假设：

> log 目标 CV RMSE 2.7258——比不取对数差一倍多，因为 `expm1` 还原时把低值区误差放大了。放弃。

**人工判断**

- 线性模型到 1.05 就平坦了，继续调 α 没有意义；
- 加差分、交互项都没有收益，保持原始 116 维，减少解释成本；
- 接受 MLP 1.0249，虽然提升只有 2.7%（相对线性），但方向在 5 折上都稳定。

**产出**：[03_design.md](03_design.md) 中的全部实验表格、`scripts/experiments.py`、`scripts/tune_mlp.py`。

---

### 第 6 轮 · 出提交文件并校验

**提示词（会话指令）**

> 用最终配置训练全量数据，生成 submission.csv，再跑 verify 和全量测试。

**AI 输出（原文）**

```text
file       : submission.csv
rows       : 1078
cv RMSE    : 1.0249 +/- 0.0364 (k=5)
train RMSE : 0.6633
pred range : [3.734, 42.249]
model card : reports/model_card.json
```

**人工判断**：`42.249` 超出训练集最大值 30.3，属于外推，但测试集本就有极端样本，截断到 30 反而可能伤害 RMSE，保留原值并在文档里说明。

---

### 第 7 轮 · 归档

**提示词（会话指令）**

> 整理 README、补测试报告、推到 GitHub，把对话记录和测试结果放在显眼位置。

**AI 输出**：README 目录 + 指标表 + 对话索引；`run_all_tests.py` 自动生成 [05_test_report.md](05_test_report.md)。

**产物**：仓库提交与远端仓库（见 README 顶部链接）。

## 三、如果没有 AI，我会怎么做

为满足「不是把材料丢给 AI」的要求，这里如实写出本人的理解与判断边界：

1. **选题与环境判断**——本人做的：选哪门课、接受「无 GPU 就不能选训练类作业」的现实、确认没有 API Key。
2. **题目定义的纠正**——本人确认：接受数据证据（`.4` 而不是 `.2`），并要求写进文档。
3. **验收标准**——本人定的：必须打赢复制昨日值基线、提交格式必须机器校验、测试必须可一键复跑。
4. **AI 做的**：按上述约束写实现、写测试、跑实验、生成表格与文档草稿。
5. **本人仍需补的**：逐行读懂 `src/covid/nn.py` 的反向传播与 Adam 实现，能在答辩时白板讲清；确认 `submission.csv` 由脚本生成而非手改（作业纪律第 2 条）。

## 四、对话记录的定位方式

- 本文件即对话存档，Word/PDF 提交时可直接附上；
- 仓库提交记录可核对每轮产物的时间顺序：

```text
docs: record assignment and data layout evidence
feat: implement numpy regression pipeline and generate submission
test: add 89 tests, design notes and reproduction guide
chore: store data verbatim and add repository links
```

- 如课程要求「网页对话链接」，可直接用本文件在 GitHub 上的地址：
  <https://github.com/fyh20070930/covid-regression/blob/main/docs/04_prompt_log.md>
  （本地会话地址 `127.0.0.1:65294` 无法外网访问，这一点在 README 中也已注明）。
