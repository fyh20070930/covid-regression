# 数据来源与说明

## 文件

| 文件 | 行 × 列 | 用途 |
| --- | --- | --- |
| `raw/covid.train_new.csv` | 2699 × 118 | 训练（含标签 `tested_positive.4`） |
| `raw/covid.test_un.csv` | 1078 × 117 | 提交用测试集（无标签） |

## 来源

- 竞赛：Kaggle `ml2022spring-hw1`（李宏毅 ML2022 Spring HW1）
- 实际获取：公开镜像 `Tzu-Kuang/ml2022spring_hw1` 中的两个 CSV 文件，经 jsDelivr CDN 下载
- 只取数据文件，未使用镜像仓库中的任何代码

## 完整性校验

```text
covid.train_new.csv  E812BDE2705D52F97BABD166CFE09DBED7E157FD1F92D3EA529DAA69A542E5A1  2,493,030 字节
covid.test_un.csv    79B53506B5A7145EC58CEF47B51985601EAE9CE6EEE1F6A34F2E380B5D9F7E0A    993,442 字节
```

Windows 下校验：

```powershell
Get-FileHash data/raw/*.csv -Algorithm SHA256
```

## 列布局

```text
id | 37 个州 one-hot (AL..WA) | 16 特征 × 5 天 (cli..tested_positive，后缀 "" .1 .2 .3 .4)
```

- 训练集 116 个特征列 + 1 个标签列 `tested_positive.4`；
- 测试集 116 个特征列，缺的正是 `tested_positive.4`；
- `covid.data.check_layout` 会逐列核对名字与顺序，不符就抛 `DatasetError`。

## 许可

数据版权归李宏毅课程与 Kaggle 竞赛所有，此处仅用于课程作业复现，不再分发为其他用途。若课程要求不随代码公开数据，可删除 `raw/` 并按 `docs/06_reproduce.md` 第 2 节重新下载。
