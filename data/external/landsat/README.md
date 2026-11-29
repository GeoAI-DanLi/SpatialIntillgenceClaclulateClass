# Statlog (Landsat Satellite) — 整理后的 CSV 数据

## 文件清单

| 文件 | 行数（不含表头） | 说明 |
| --- | --- | --- |
| `landsat_satellite.csv` | 6435 | **合并版，推荐直接使用**：4435 行训练集在前，2000 行测试集紧随其后，顺序与原始 `sat.trn` / `sat.tst` 完全一致 |
| `landsat_satellite_train.csv` | 4435 | 官方训练集（对应 `sat.trn`） |
| `landsat_satellite_test.csv` | 2000 | 官方测试集（对应 `sat.tst`） |

三个文件列结构相同：37 列 = 36 个特征（`x1`…`x36`）+ 1 个标签（`class`），
全部为整数，无表头外的多余行、无缺失值、无引号包裹。编码 `UTF-8 with BOM`，
Excel 双击打开不会乱码；pandas 读取时用 `encoding="utf-8-sig"` 或直接 `pd.read_csv` 均可。

## 数据内容

每行描述卫星图像中一个 3×3 像素邻域，标签是**中心像素**的地物类别。
Landsat MSS 一幅影像有 4 个光谱波段，每个像素 8 bit（0=黑，255=白），
空间分辨率约 80 m。

36 个特征 = 9 个像素 × 4 个波段，按「从左到右、从上到下」顺序排列：

| 像素位置 | 波段 1 | 波段 2 | 波段 3 | 波段 4 |
| --- | --- | --- | --- | --- |
| 左上 | x1 | x2 | x3 | x4 |
| 上中 | x5 | x6 | x7 | x8 |
| 右上 | x9 | x10 | x11 | x12 |
| 左中 | x13 | x14 | x15 | x16 |
| **中心** | **x17** | **x18** | **x19** | **x20** |
| 右中 | x21 | x22 | x23 | x24 |
| 左下 | x25 | x26 | x27 | x28 |
| 下中 | x29 | x30 | x31 | x32 |
| 右下 | x33 | x34 | x35 | x36 |

波段 1、2 大致对应可见光的绿、红光，波段 3、4 为近红外。
只关心中心像素时可只用 `x17`…`x20` 四个特征——这样能避开“邻域跨越地块边界”的干扰。

## 类别编码

| 编码 | 类别 | 合并集样本数 | 占比 |
| --- | --- | --- | --- |
| 1 | red soil（红壤） | 1533 | 23.82% |
| 2 | cotton crop（棉花） | 703 | 10.92% |
| 3 | grey soil（灰壤） | 1358 | 21.10% |
| 4 | damp grey soil（湿灰壤） | 626 | 9.73% |
| 5 | soil with vegetation stubble（作物残茬土） | 707 | 10.99% |
| 7 | very damp grey soil（极湿灰壤） | 1508 | 23.43% |

**注意**：原数据集类别编号是 1–7，但**没有类别 6**（原始说明指出该类因有效性存疑被全部剔除），
所以标签实际只有 6 个取值 `{1,2,3,4,5,7}`，数值不连续。做多分类时无需在意编号跳跃；
若希望连续编号，可映射为 `{1:0, 2:1, 3:2, 4:3, 5:4, 7:5}`。

## 使用方式

```python
import pandas as pd

df = pd.read_csv("data/external/landsat/landsat_satellite.csv")
X = df.drop(columns=["class"])
y = df["class"]

# 或者严格使用官方划分：
train = pd.read_csv("data/external/landsat/landsat_satellite_train.csv")
test = pd.read_csv("data/external/landsat/landsat_satellite_test.csv")
```

本教学平台（MLPackage）可直接把 CSV 拖入上传：目标列名 `class` 会在内置提示词中自动识别为标签，
36 个特征均为数值型，无需编码转换。数据量 6435 行 × 37 列，在上限（5 万行 / 200 列）之内。

## 评测协议（重要）

原始数据集随附说明明确写着：

> !!! NB. DO NOT USE CROSS-VALIDATION WITH THIS DATASET !!!
> Just train and test only once with the above training and test sets.

即**不要做交叉验证**，只用给定的 4435 行训练、2000 行测试各跑一次；
随机打乱划分会破坏原始的空间/时间结构，得到偏乐观的结果。
因此本目录同时保留了 train / test 两个独立文件；合并文件仅用于探索性分析或自行划分的对照实验。

## 数据质量

- 数值范围 0–255，符合 8 bit 灰度定义；无越界、无缺失。
- 合并后**无完全重复行**（原始数据已随机排序并删去部分行，无法重建原图像）。
- 类别比例约 24:11:21:10:11:23，属于轻度不平衡；类别 4 最少（9.73%）。
- 已逐行比对原始 `sat.trn` / `sat.tst`，三个 CSV 的数值与原始文本**完全一致**。

## 来源与引用

- 数据集主页：<https://archive.ics.uci.edu/dataset/146/statlog+landsat+satellite>
- 原始文件：`statlog+landsat+satellite.zip`（`sat.trn`、`sat.tst`、`sat.doc`、`Index`）
- 许可：CC BY 4.0
- 引用：Srinivasan, A. (1993). Statlog (Landsat Satellite) [Dataset].
  UCI Machine Learning Repository. <https://doi.org/10.24432/C55887>

原始数据由 Ashwin Srinivasan（University of Strathclyde）整理，
源自澳大利亚新南威尔士大学遥感中心（Centre for Remote Sensing, UNSW）的 Landsat MSS 样本。

## 重新生成

```bash
python scripts/prepare_landsat.py
```

脚本会读取 zip（或已解压目录），校验字段数、取值范围后写出上述三个 CSV。
可用 `--zip` / `--out` 指定其它输入与输出路径。
