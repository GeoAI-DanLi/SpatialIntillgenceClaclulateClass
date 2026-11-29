# ML Studio · 机器学习教学实验平台

面向课堂的机器学习实验平台：**选数据 → 选算法 → 看结果 → 读解释**。
不追求把模型跑起来，而是让学生看懂「这个分数从哪来、能不能信、下一步改什么」。

- 18 个 sklearn 算法 + 31 张知识卡（18 算法 + 13 概念），参数表单由后端注册表自动生成；含决策树、随机森林、BP 神经网络（分类/回归）
- 5 种数据入口：内置示例 / 模拟数据 / CSV·Excel 上传 / 粘贴 / 页面表格编辑
- 每次实验 4–16 张图、2–9 张表：混淆矩阵、ROC/PR、校准曲线、Lift、阈值分析、PDP、验证曲线、树结构、支持向量、簇画像、载荷图……
- 每个结果都带：指标卡、图表（含"怎么看"）、逐条指标解读、诊断规则、改进建议
- 教学闭环：先猜后验（POE）、实验任务单、认知冲突数据、诊断建议一键重跑
- 对照实验：两次实验并排比指标、参数、错误样本与关键图表
- 只读分享：`#/share/<token>`，跨浏览器可看，不含原始数据
- 训练后可对新样本预测（单条表单 / CSV 批量）；数据集库与配置复用
- 练习页：单选题判分、错题本、按算法的掌握度；结果页可看等价 sklearn 代码
- 优化实验室：蚁群算法解 TSP，支持模拟城市、TSPLIB Berlin 52（已知最优 7542）与自定义坐标；逐代回放、信息素可视化、收敛曲线、最近邻基线对比；AI 助教可结合本次搜索讲解与答疑
- 智能助手：可配置任意 OpenAI 兼容模型，注入实验上下文与知识卡；支持系统讲解、出题、对比、苏格拉底提问，以及“改参重跑”动作
- 未配置模型时全部离线可用；历史、报告导出、免安装包

详细设计见 [docs/design.md](docs/design.md)，逐项输出清单见 [docs/outputs.md](docs/outputs.md)，
P0/P1 教学闭环（先猜后验、对照、分享、预测、练习、L3/L4）见 [docs/p0-p1.md](docs/p0-p1.md)，
教师模式与教师版/学生版发布见 [docs/teacher-mode.md](docs/teacher-mode.md)，
蚁群算法优化实验室见 [docs/aco.md](docs/aco.md)，
图文使用说明书见 [docs/MLStudio-使用说明书.html](docs/MLStudio-使用说明书.html)（单文件，图片已内嵌，可直接发给学生）。

## 界面预览

| 实验工作台 | 结果与解读 |
| --- | --- |
| ![工作台](docs/assets/workbench.png) | ![结果页](docs/assets/result.png) |

| 算法图谱 | 实验历史 |
| --- | --- |
| ![算法图谱](docs/assets/knowledge.png) | ![历史](docs/assets/history.png) |

| 对照实验 | 练习与错题本 |
| --- | --- |
| ![对照实验](docs/assets/compare.png) | ![练习](docs/assets/practice.png) |

| 只读分享 | 助手改参重跑 |
| --- | --- |
| ![分享](docs/assets/share.png) | ![L3](docs/assets/l3.png) |

| 教师模式（提纲 + 工具条） | 演示布局 |
| --- | --- |
| ![教师模式](docs/assets/teacher-workbench.png) | ![演示](docs/assets/teacher-present.png) |


---

## 快速开始

### 1. 安装 Python 依赖

```bash
pip install -r backend/requirements.txt
```

要求 Python 3.11+（已在 3.13 上验证），依赖：fastapi、uvicorn、scikit-learn、pandas、numpy、jinja2、python-docx、matplotlib、openpyxl。

### 2. 构建前端（只需一次）

```bash
cd frontend
npm install
npm run build
cd ..
```

产物在 `frontend/dist`，后端会直接托管，无需单独起前端服务。

### 3. 启动

双击 `start.bat`（通用版），或：

```bash
python run.py
```

需要固定发布形态时：`start_teacher.bat`（教师版，锁定教师模式）、`start_student.bat`（学生版，隐藏教师开关）、`start_lan.bat`（局域网通用版）。

浏览器会自动打开 <http://127.0.0.1:8000>。

> 前端未构建时，后端会显示一个提示页，API 文档在 `/docs`。

## 学生怎么用

| 方式 | 学生要装什么 | 适合 |
| --- | --- | --- |
| **教师机局域网**：`start_lan.bat`，学生浏览器打开教师给的地址 | 什么都不用装 | 课堂随堂练、设备杂 |
| **免安装包**：`dist_portable/MLStudio-portable.zip` 解压双击 | 什么都不用装 | 课后作业、机房拷贝 |
| **装 Python**：拷项目目录 + `pip install -r backend/requirements.txt` | Python 3.11+ | 机房统一镜像 |

每个浏览器有独立会话，局域网模式下学生之间看不到彼此的历史记录。完整步骤、防火墙、性能建议、常见问题见 **[docs/deploy.md](docs/deploy.md)**。

免安装包可自行重建（需联网，约 3–6 分钟）：

```bash
python scripts/build_portable.py
```

## 配置大模型（可选）

1. 打开「智能助手」→ 右上角「模型设置」；
2. 填接口地址（到 `/v1` 为止）、模型名、API Key；
3. 点「保存并测试连接」，状态变成绿色即成功。

```
DeepSeek   https://api.deepseek.com/v1                    deepseek-chat
通义千问   https://dashscope.aliyuncs.com/compatible-mode/v1  qwen-plus
Kimi       https://api.moonshot.cn/v1                     moonshot-v1-8k
Ollama     http://127.0.0.1:11434/v1                      qwen2.5:7b
```

没配置也能用（离线知识库）。局域网部署时所有学生共用教师机的 Key，课堂建议讲完再配或课间清除。完整说明与排查见 **[docs/llm.md](docs/llm.md)**。

> Key 保存到项目根目录的 `data/settings.json`，刷新页面或重启服务会自动读取。输入框留空、旁边显示绿色「已保存到本机 `sk-****1234`」是正常的安全设计；不要删除 `data/settings.json`。


---

## 使用流程

1. **数据**：选一份数据 → 确认识别出的目标列与特征 → 按需调整标准化、缺失值、测试集比例、交叉验证折数。
2. **算法**：选算法 → 调 1–2 个关键参数（每个参数都写清"调大/调小会怎样"）。
3. **结果**：先读结论横幅与指标卡，再看图（每张图都有"怎么看"），最后读诊断与建议。

右上角「教师模式」不是单纯放大：会收起学生脚手架、进入演示布局、按 → 逐步揭示、提供讲解提纲与课堂快捷键（F 演示 / D 诊断 / C 对照），并切换成高对比投影主题。详见 [docs/teacher-mode.md](docs/teacher-mode.md)。

> **目标列必须与任务类型匹配。** 分类要求离散标签（0/1、是/否、品种名）；连续数值（如糖尿病进展 25–346）不能直接做分类。回归要求连续数值；类别列不能做回归。选错时页面会提示原因并禁用训练，可一键「改用回归 / 改用分类」；接口会返回 400 与具体说明，而不是底层异常。

### 课堂用的小设计

- **内置陷阱数据**：模拟数据里的「类别不平衡」（准确率 95% 但什么都没学到）、「带泄漏特征」（模型靠作弊列拿高分）、「双月牙 / 同心圆」（线性模型失效）。
- **决策边界图**：只用前两个特征重新训练，专门解释"边界形状 = 模型复杂度"。
- **学习曲线**：看"再加数据还有没有用"。
- **诊断带证据**：每条结论都引用本次实验的真实数字，不是套话。

---

## 目录结构

```
MLPackage/
├─ run.py                 一键启动（本机 / --lan 局域网）
├─ start.bat              本机双击启动
├─ start_teacher.bat      教师版（锁定教师模式）
├─ start_student.bat      学生版（隐藏教师开关）
├─ start_lan.bat          局域网启动（学生浏览器访问）
├─ scripts/
│  ├─ build_portable.py   构建学生免安装包
│  └─ test_portable.py    免安装包冒烟测试
├─ dist_portable/         免安装包产物（构建后生成）
├─ docs/
│  ├─ design.md           设计文档（架构、解释引擎、二期智能体设计）
│  ├─ outputs.md          输出清单与覆盖率
│  ├─ llm.md              大模型配置与能力说明
│  └─ deploy.md           学生分发方案与课堂部署指南
├─ backend/
│  ├─ app/
│  │  ├─ main.py          FastAPI 入口、静态资源托管、会话中间件
│  │  ├─ routes.py        REST API
│  │  ├─ session.py       浏览器会话隔离（每人独立数据）
│  │  ├─ registry.py      算法注册表（参数元数据 + 估计器工厂）
│  │  ├─ data.py          解析 / 画像 / 内置数据 / 合成数据
│  │  ├─ prep.py          预处理管线（缺失、编码、标准化）
│  │  ├─ runner.py        训练编排
│  │  ├─ metrics.py       指标
│  │  ├─ charts.py        图表数据 + 决策边界渲染
│  │  ├─ explain.py       解释引擎（规则库）
│  │  ├─ knowledge.py     18 张算法知识卡
│  │  ├─ report.py        HTML / Word 报告
│  │  ├─ agent.py         智能体（在线模型 + 离线兜底 + 上下文装配）
│  │  ├─ settings.py      大模型配置存储（Key 脱敏）
│  │  └─ storage.py       SQLite + 文件存储
│  └─ tests/
│     ├─ smoke.py         端到端冒烟测试
│     └─ seed_demo.py     生成演示数据模板
├─ frontend/
│  └─ src/                React + TypeScript + ECharts
└─ data/                  运行时生成
   ├─ demo_template/      演示数据模板（新学生首次访问复制一份）
   └─ sessions/<sid>/     每个学生的数据集、实验记录、SQLite
```

---

## 开发模式

后端：

```bash
cd backend
uvicorn app.main:app --reload --port 8000
```

前端（Vite，自动把 `/api` 代理到 8000）：

```bash
cd frontend
npm run dev
```

类型检查与构建：

```bash
cd frontend
npx tsc --noEmit
npm run build
```

测试：

```bash
cd backend
python tests/smoke.py
```

---

## 扩展一个算法

1. 在 `backend/app/registry.py` 里加一个 `AlgorithmSpec`（或复用已有 builder）：

```python
_register(AlgorithmSpec(
    id="my_model", name="我的模型", task="classification", group="实验",
    summary="一句话说明它怎么工作。",
    builder=lambda p: MyEstimator(alpha=p["alpha"]),
    params=(
        ParamSpec("alpha", "平滑系数", "float", 1.0, min=0.01, max=10, step=0.01,
                  help="一句话解释。", effect="调大/调小分别会怎样。"),
    ),
    proba=True, boundary=True, knowledge_id="my_model",
))
```

2. 在 `backend/app/knowledge.py` 加一张知识卡（可选，但推荐）。
3. 前端无需改动：算法卡片、参数表单、结果页会自动出现。

---

## 智能助手（二期）

当前是**离线知识库模式**：基于 18 张知识卡与规则回答，不会编造数字。

要切换成对话模型，设置环境变量后重启：

```bash
set OPENAI_API_KEY=sk-xxx
set OPENAI_BASE_URL=https://api.deepseek.com/v1
set OPENAI_MODEL=deepseek-chat
```

接口：`POST /api/agent/chat`，请求体 `{message, run_id, history}`；`run_id` 用于注入本次实验的真实指标。
调用失败会自动回退到离线知识库。

二期路线（L1 知识问答 → L2 上下文问答 → L3 改参重跑 → L4 苏格拉底式反问）见设计文档第 13 节。

---

## 已知限制

- 单机、单用户，无登录与权限；面向课堂演示与个人实验。
- 单次实验同步执行，默认上限 **5 万行**（加州房价约 2.06 万行可直接用）；可用环境变量 `MLSTUDIO_MAX_ROWS` 调整。2 万行以上时交叉验证会在每折重复训练，随机森林 / SVM 会明显变慢，建议先用线性回归或决策树建基线。
- 决策边界图只用前两个数值特征重新训练，用于解释形状，不代表最终模型。
- t-SNE 只适合看局部结构，簇间距离不可解读（结果页也会提示）。
- 报告导出使用 matplotlib 重新绘图，样式与网页端不完全一致。

---

## 许可

课程内部使用。
