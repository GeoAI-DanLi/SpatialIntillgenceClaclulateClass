# 北京多站点空气质量数据（Beijing Multi-Site Air Quality / PRSA）

2013-03-01 ~ 2017-02-28，北京 12 个国控监测站的**逐小时**空气质量 + 气象数据。
原始数据共 420768 行（12 站 × 35064 小时），6 种污染物 + 6 个气象量。

## 一、该用哪个文件？

| 文件 | 行 × 列 | 适合练什么 | 能不能直接传到本平台 |
| --- | --- | --- | --- |
| `beijing_air_aotizhongxin_model.csv` | 34139 × 16 | **回归**：预测 PM2.5 浓度（首选，最像“标准练习”） | ✅ 3.4 万行，在上限内 |
| `beijing_air_aqi_from_weather.csv` | 34139 × 11 | **分类**：6 档空气质量等级，只有气象特征，故意做得难 | ✅ 同上 |
| `beijing_air_hourly_all.csv` | 420768 × 18 | 全量数据：时间序列、多站点对比、自己造特征 | ❌ 超过 5 万行上限，只能在 pandas 里用（可先抽样） |

一句话建议：

- **第一次做监督学习** → 用 `beijing_air_aotizhongxin_model.csv`，目标列 `PM2.5`，任务类型“回归”。
- **想练分类、类别不平衡、混淆矩阵** → 用 `beijing_air_aqi_from_weather.csv`，目标列 `aqi_level`（1=优 … 6=严重污染）。
- **想做时间序列 / 多站点 / 自己写特征工程** → 用 `beijing_air_hourly_all.csv`，先 `df.groupby('station')` 或按时间切片取子集。

## 二、原始数据结构

```
beijing+multi+site+air+quality+data.zip
├── PRSA2017_Data_20130301-20170228.zip      ← 真正的数据在这层
│   └── PRSA_Data_<站点>_20130301-20170228.csv  × 12 个站
├── data.csv        ← 股票日线数据（Open/High/Low/Close/Volume），与空气质量无关
└── test.csv        ← 同上，另一只股票
```

（另有一张 JPG，是一张无关照片。`data.csv` / `test.csv` / JPG 是 UCI 页面上随包附带的文件，
不是空气质量数据，练习时**不要用**。）

每个站点文件 35064 行 × 18 列，列含义：

| 列 | 含义 | 单位 | 缺失比例 |
| --- | --- | --- | --- |
| No | 行号 | — | 0 |
| year / month / day / hour | 时间戳（无 datetime 列，需自己拼） | — | 0 |
| PM2.5 | 细颗粒物浓度 | µg/m³ | 2.1% |
| PM10 | 可吸入颗粒物浓度 | µg/m³ | 1.5% |
| SO2 | 二氧化硫 | µg/m³ | 2.1% |
| NO2 | 二氧化氮 | µg/m³ | 2.9% |
| CO | 一氧化碳 | µg/m³ | 4.9% |
| O3 | 臭氧 | µg/m³ | 3.2% |
| TEMP | 气温 | °C | 0.09% |
| PRES | 气压 | hPa | 0.09% |
| DEWP | 露点温度 | °C | 0.10% |
| RAIN | 降水量 | mm | 0.09% |
| wd | 风向（16 方位，如 NNW、SE） | — | 0.43% |
| WSPM | 风速 | m/s | 0.08% |
| station | 站点名（12 个） | — | 0 |

12 个站点：Aotizhongxin（奥体中心）、Changping（昌平）、Dingling（定陵）、Dongsi（东四）、
Guanyuan（官园）、Gucheng（古城）、Huairou（怀柔）、Nongzhanguan（农展馆）、Shunyi（顺义）、
Tiantan（天坛）、Wanliu（万柳）、Wanshouxigong（万寿西宫）。

城区站年均 PM2.5 约 83–86 µg/m³，郊区/背景站较低（定陵 66、怀柔 70、昌平 71）。

## 三、三个整理后文件的内容

### 1. `beijing_air_aotizhongxin_model.csv` —— 回归练习

- 站点：Aotizhongxin（城区，样本完整）；时间：2013-03-01 ~ 2017-02-28，逐小时。
- 已去掉 PM2.5 缺失的 925 行（目标列必须完整），其余特征缺失**保留**（11 列共 3011 个缺失单元格，约 0.8%），正好用来讲中位数插补。
- 列：`PM2.5`（目标，放在第一列，平台默认会猜它）、PM10、SO2、NO2、CO、O3、TEMP、PRES、DEWP、RAIN、wd、WSPM、month、day、hour、dayofweek。

参考分数（训练 2013-03~2016-02，测试最后 1 年，按时间切分）：

| 模型 | R² | RMSE | MAE |
| --- | --- | --- | --- |
| 线性回归 | 0.893 | 27.4 | 18.8 |
| 随机森林 | 0.916 | 24.3 | 14.3 |
| 梯度提升 | **0.925** | 23.0 | 14.5 |
| 只给气象+时间（去掉全部污染物） | 0.493 | 59.7 | — |

> 解读：R² 0.9 看着漂亮，是因为 PM10/CO/NO2 与 PM2.5 **同时刻同源**（都是同一团污染），
> 模型更像“用别的传感器推这个传感器”。真要看“天气预报污染”的能力，参考最后一行的 0.49。

### 2. `beijing_air_aqi_from_weather.csv` —— 分类练习

- 目标 `aqi_level`：按国标 HJ 633-2012 把 PM2.5 浓度换算成 6 档
  （1 优 ≤35、2 良 ≤75、3 轻度 ≤115、4 中度 ≤150、5 重度 ≤250、6 严重 >250 µg/m³）。
- 特征**只有气象 + 时间**（TEMP、PRES、DEWP、RAIN、wd、WSPM、month、day、hour、dayofweek），
  **刻意不含任何污染物浓度**：因为等级是从 PM2.5 算出来的，带上 PM2.5 就是标签泄漏，准确率会假高到 95%+。

类别分布（不平衡，正好练 macro-F1 与混淆矩阵）：

| 等级 | 1 优 | 2 良 | 3 轻度 | 4 中度 | 5 重度 | 6 严重 |
| --- | --- | --- | --- | --- | --- | --- |
| 小时数 | 12141 | 8103 | 5481 | 2888 | 3876 | 1650 |
| 占比 | 35.6% | 23.7% | 16.1% | 8.5% | 11.4% | 4.8% |

参考分数（按时间 7:3 切分）：

| 模型 | 准确率 | macro-F1 |
| --- | --- | --- |
| 全猜“优”（多数类基线） | 0.335 | — |
| 逻辑回归 | 0.476 | 0.292 |
| 随机森林 | 0.488 | 0.330 |
| 梯度提升 | **0.503** | **0.347** |

> 只靠天气能到 50%、macro-F1 0.35，说明天气解释了相当一部分污染变化，但远不足以准确预警。
> 这个任务的教学价值在于：**别只看准确率**，要看各类的召回率和宏平均。

### 3. `beijing_air_hourly_all.csv` —— 全量数据

- 420768 行 × 18 列，12 站堆叠，按 `datetime` + `station` 排序，额外提供了现成的 `datetime` 列。
- 文件约 43 MB，超过本平台 5 万行上限。用法示例：

```python
import pandas as pd
df = pd.read_csv("data/external/air_quality/beijing_air_hourly_all.csv", parse_dates=["datetime"])

one = df[df["station"] == "Tiantan"]                 # 取单站
df2016 = df[df["datetime"].dt.year == 2016]          # 取某一年（约 10.5 万行）
sub = df.sample(30000, random_state=0)               # 抽样后上传平台
df.groupby("station")["PM2.5"].mean()                # 站点对比
df.set_index("datetime")["PM2.5"].resample("D").mean()  # 日序列
```

## 四、做练习时的四个坑

1. **不要随机划分，要按时间切分**。数据是时间序列，随机抽样会让模型“偷看未来”，R² 虚高。
   本平台默认随机划分，练习时请手动用 `beijing_air_hourly_all.csv` 切出训练/测试集，
   或者只把分数当作“拟合能力”参考、不当作预测能力。
2. **PM2.5 与 PM10 高度相关（r≈0.88）**。用 PM10 预测 PM2.5 是合法的（不同粒径的监测值），
   但要在报告里说清“这是同时刻推断，不是预测未来”。
3. **CO 的量纲是 µg/m³（100~10000），比其他特征大 2~3 个数量级**，线性模型必须标准化，
   否则系数完全没法解释。
4. **缺失值不要直接删行**。CO 缺 4.9%、O3 缺 3.2%，删掉会丢掉约 1/7 的样本且偏向特定时段；
   用中位数/前后值插补，或让树模型自己处理。

## 五、想练“真正的预测”怎么做

在 `beijing_air_hourly_all.csv` 上把特征错开一小时（用 t 时刻的观测预测 t+1 时刻的 PM2.5）：

| 做法 | R² | RMSE |
| --- | --- | --- |
| 持久化基线（直接把当前值当预测） | — | 19.2 |
| 线性回归（t 时刻全部特征） | 0.950 | 18.8 |
| 梯度提升 | 0.952 | 18.5 |

> 注意：t+1 预测里“当前 PM2.5”本身就是极强特征，比持久化基线只好一点点——这才是时间序列的真实难度。
> 想更有挑战，可以预测 t+6 小时或 t+24 小时，R² 会明显下降。

## 六、来源与引用

- 数据集主页：<https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data>
- 原始文件：`beijing+multi+site+air+quality+data.zip`（内含 `PRSA2017_Data_20130301-20170228.zip`）
- 许可：CC BY 4.0
- 数据来源：北京市环境监测中心（空气质量）+ 中国气象局（气象）
- 论文：Zhang, S., Guo, B., Dong, A., He, J., Xu, Z., Chen, S. X. (2017).
  Cautionary tales on air-quality improvement in Beijing. *Proceedings of the Royal Society A*, 473(2205).
- 引用：Chen, S. (2017). Beijing Multi-Site Air Quality [Dataset].
  UCI Machine Learning Repository. <https://doi.org/10.24432/C5RK5G>

## 七、重新生成

```bash
python scripts/prepare_air_quality.py
```

脚本会逐层解开 zip、拼出 `datetime`、去掉目标缺失行、生成 AQI 等级，并写出上述三个 CSV。
可用 `--zip` / `--out` 指定其它输入与输出路径。
