# Kronos US Market

使用 Kronos 预训练模型预测 SPY 和美股未来 15 个交易日的走势。支持按日期回看、54 周滚动回测、参数搜索与模型对比。预测仅用于研究。

[US Market Prediction](US%20Market%20Prediction/) 集中了预测入口、研究代码、参数配置、测试和实验结果。根目录的 model 保留上游模型实现。

## 快速开始

在项目根目录打开 PowerShell。推荐使用 Python 3.12 或更新的兼容版本，并安装含 Tk 的 Python 发行版。需要 NVIDIA 加速时先按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/) 安装对应的 CUDA 版 torch。程序自动选用可用的 GPU，也可添加 `--device cpu`。

```powershell
python -m venv .venv
$py = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $py -m pip install -r requirements.txt
Set-Location "US Market Prediction"
& $py prediction_spy.py
& $py prediction_equity.py
```

在 PyCharm 中选择新环境的解释器后直接运行上述两个文件。个股入口先询问代码，两个入口都会询问美东日期。可输入 12/16/2026 或 2026-12-16。输入日期不得晚于美东当天。默认也执行周回测。只生成预测可使用以下命令。

```powershell
& $py prediction_spy.py --forecast-only --no-show
& $py prediction_equity.py NVDA --as-of 2026-12-16 --forecast-only --no-show
```

首次使用需要联网获取 Yahoo Finance 日线和 Hugging Face 的固定版本权重。CSV 与图表保存到 output 下的股票和参数目录。预测从指定日期后的首个 NYSE 交易日开始。盘中或最新收盘价缺失时会从最后有效收盘日开始推算，跨过中间交易日，只展示目标区间。价格为按起点报价换算的总回报等价价格。复权使用当日分红，历史数据可能因供应商修订而改变。

## 参数与实验证据

| 用途 | 模型 | 回看 | 温度 | Top-k | 采样 |
|---|---|---:|---:|---:|---:|
| SPY | Mini | 64 | 1.2 | 50 | 20 |
| 其他股票 | Mini | 64 | 1.0 | 50 | 20 |

默认参数来自 configs 下的 YAML。正数 top-k 会跳过 top-p。保留原程序的默认配置。后续 150 次独立参数比较的优胜配置另存于 [研究结果](US%20Market%20Prediction/research/checkpoint_comparison/summary.csv)。三个候选模型在 2026 年 4 月至 12 月探索性回放中的归一化损失都高于零收益基准 1。模型优势尚未得到前瞻验证。

![三种模型的比较](US%20Market%20Prediction/research/checkpoint_comparison/comparison.png)

[早期研究](US%20Market%20Prediction/research/383f03552b36/)包括验证、历史留出、模型对比和参数记录。保留的表格来自原实验。权重、原始行情和本地缓存不随仓库分发。用新版行情重跑可能得到不同结果。

## 研究命令

准备数据会下载全部检查点和 16 个标的。研究使用固定历史区间，默认比较脚本需要 CUDA。各阶段可单独运行。已有研究结果保存在 research，新运行写入 optimization_results。不要根据历史留出分数重新调整参数。

```powershell
& $py prepare_research.py
& $py -m pytest -q
& $py run_kronos_optimization.py --mode audit
& $py run_kronos_optimization.py --mode sensitivity --resume
& $py run_kronos_optimization.py --mode optimize --trials 30 --resume
& $py run_kronos_optimization.py --mode holdout
& $py run_kronos_optimization.py --mode predict
& $py run_kronos_optimization.py --mode visualize
& $py verify_optimization.py
& $py compare_checkpoints.py
& $py verify_checkpoints.py
```

checkpoint_forward.py 用于在开盘前保存对比研究的前瞻记录，需要独立更新本地日线。不会自动定时执行。

## 来源

模型代码来自 [ShiYu 的 Kronos](https://github.com/shiyu-coder/Kronos/tree/67b630e67f6a18c9e9be918d9b4337c960db1e9a)，保留原 [MIT 许可证](LICENSE)。预训练权重来自 NeoQuasar，具体版本见 kronos_optimization/engine.py。使用权重和行情时请遵循相应提供方的条款。