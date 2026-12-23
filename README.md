# Kronos US Market

[English](#english) · [中文版](#chinese)

<a id="english"></a>

## English

Forecast SPY or another US equity for the next 15 NYSE sessions with pretrained Kronos models. The project includes a 54-week backtest, per-ticker parameter optimization, and comparisons of Mini, Small and Base. Forecasts are for research only.

| Goal | Open in PyCharm |
|---|---|
| Forecast SPY | [prediction_spy.py](US%20Market%20Prediction/prediction_spy.py) |
| Forecast a stock or ETF | [prediction_equity.py](US%20Market%20Prediction/prediction_equity.py) |
| Forecast with LightGBM | [prediction_lightgbm.py](US%20Market%20Prediction/prediction_lightgbm.py) |
| Optimize one ticker and evaluate it on later dates | [parameter_optimization.py](US%20Market%20Prediction/parameter_optimization.py) |

### Quick start

Open PowerShell in the repository root. Use Python 3.12 or a later compatible version with Tk installed. For NVIDIA acceleration, install a compatible CUDA build of PyTorch in the virtual environment before installing the remaining dependencies. See the [PyTorch installer](https://pytorch.org/get-started/locally/). The prediction apps detect the GPU automatically. Use `--device cpu` to run on CPU.

```powershell
python -m venv .venv
$py = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $py -m pip install -r requirements.txt
Set-Location "US Market Prediction"
& $py prediction_spy.py
& $py prediction_equity.py
```

In PyCharm, select the virtual environment's Python interpreter. The equity app asks for a ticker first. Both apps accept a New York date in MM/DD/YYYY or YYYY-MM-DD format, up to today. They use the saved settings immediately and run the weekly backtest by default. To generate only the forecast, run either example in the same PowerShell session.

```powershell
& $py prediction_spy.py --forecast-only --no-show
& $py prediction_equity.py NVDA --as-of 2026-12-16 --forecast-only --no-show
```

The first online run downloads daily bars from Yahoo Finance and pinned weights from Hugging Face. The forecast begins on the first trading session after the requested date. If the market is open or the latest close is missing, the model projects intervening sessions from the last valid close and displays the requested 15 sessions. Prices are total-return equivalents anchored to the last observed quote. Historical data can change with vendor revisions.

### Project structure

The upstream model lives in `model/`. All application scripts and research tools live in [US Market Prediction](US%20Market%20Prediction/).

```text
Kronos-US-Market/
├── model/                         # Upstream Kronos implementation
│   ├── __init__.py                # Export the model classes and resolve names
│   ├── kronos.py                  # Tokenizer, prediction model, sampling and batch inference
│   └── module.py                  # Quantization, time embeddings, attention and Transformer layers
├── US Market Prediction/          # US market applications and research
│   ├── parameter_optimization.py   # Per-ticker optimization form and CLI
│   ├── prediction_spy.py          # SPY entry point, shared forecasts, weekly backtests and plotting
│   ├── prediction_lightgbm.py     # LightGBM forecasts, backtests and evaluation
│   ├── lightgbm_model.py          # LightGBM features, matured labels and refitting
│   ├── prediction_equity.py       # Ticker prompt and shared equity forecast workflow
│   ├── configs/                    # Inference profiles and research settings
│   │   ├── kronos_spy_optimized.yaml  # Built-in SPY parameters
│   │   ├── kronos_us_general.yaml     # Built-in parameters for other tickers
│   │   ├── lightgbm.yaml              # Fixed LightGBM settings
│   │   └── kronos_optimization.yaml   # Search grid, date splits, seeds, assets and budgets
│   ├── kronos_optimization/       # Optimization and evaluation package
│   │   ├── __init__.py            # Python package marker
│   │   ├── data.py                # Trading calendar, daily bars, distributions and volume
│   │   ├── engine.py              # Weights, context windows, inference and caching
│   │   ├── ticker.py              # Per-ticker search, rolling windows, backtesting and profiles
│   │   ├── stages.py              # Metrics and six sensitivity studies
│   │   ├── study.py               # Optuna, cross-asset validation and frozen parameters
│   │   ├── evaluation.py          # Benchmarks, market regimes, holdout and forward forecasts
│   │   └── visualization.py       # Generate 13 study charts
│   ├── research/                  # Archived experiment summaries
│   │   ├── 383f03552b36/          # Initial trials, parameters and evaluation metrics
│   │   └── checkpoint_comparison/ # 150 trials, finalist scores, frozen parameters and figure
│   ├── prepare_research.py        # Fetch pinned weights and missing historical data
│   ├── run_kronos_optimization.py # Run individual research stages with --mode
│   ├── compare_checkpoints.py     # Test 50 settings each for Mini, Small and Base
│   ├── checkpoint_report.py       # Replay frozen choices and generate comparison reports
│   ├── checkpoint_forward.py      # Archive before market open and score mature forecasts
│   ├── verify_optimization.py     # Verify study outputs and holdout results
│   ├── verify_checkpoints.py      # Recompute screening, finalist and replay scores
│   ├── test_ticker_optimization.py # Test rolling dates, model coverage, profile isolation and leakage
│   ├── test_lightgbm.py           # Test LightGBM causality, label maturity and scoring
│   ├── test_optimization.py       # Test label boundaries, data leakage, metrics and sampling
│   └── test_prediction_history.py # Test date input, exchange holidays and missing bars
├── README.md                      # Project documentation and commands
├── requirements.txt               # Python dependencies
├── .gitignore                     # Exclude local environments, data, weights, caches and outputs
└── LICENSE                        # Upstream MIT license
```

### Optimize a ticker

Launch `parameter_optimization.py` without arguments for the English form. Enter a ticker, model, optimization and backtest dates, sampling interval, trial count and device. Use completed sessions. Offline data must cover the last trading session through the backtest end date.

1. **Choose a budget.** Choose Mini, Small or Base for 1–100 trials. Auto distributes at least three trials across all three models. A fixed random seed samples distinct settings for lookback (16, 32, 64 or 128), temperature and either top-k or top-p. Each setting uses 20 paths and two seeds.
2. **Set the window.** Use a fixed period or a rolling window of 3, 6, 12 or 36 months. Windows step back monthly from the optimization end date. For example, January through June with a three-month window gives January–March, February–April, March–May and April–June. The lowest mean loss across windows wins. Overlapping windows share observations. Each run is manual.
3. **Reserve later dates.** The backtest must begin after optimization ends. Each period reserves its last 15 sessions for labels. Provide 128 bars of history before the first forecast and at least two eligible forecast dates per window. The program locks the winner before comparing it with the built-in profile and a zero-return baseline. Lower loss is better. The baseline scores 1. Repeatedly inspecting the same dates makes the comparison exploratory.
4. **Review the results.** Open `optimization_results/tickers/<ticker>/<run>/`. The files `windows.csv`, `window_winners.csv` and `trials.csv` document selection. The winning parameters are in `best.yaml`. Read `backtest.csv` and `scores.json` for the later evaluation.
5. **Decide whether to activate.** The Apply checkbox is selected by default. A successful run replaces `configs/optimized/<ticker>.yaml` even if the winner trails the default in backtesting. Clear the checkbox or use `--no-apply` to keep the current profile. Restore an earlier run by copying its `best.yaml` to the ticker profile path. Move the ticker file aside to restore the built-in default.

The prediction apps use a ticker profile only when the last observed date is on or after its optimization end date. If the weekly comparison starts earlier, the built-in profile applies throughout that comparison. Ticker-specific forecasts go to `output/<ticker>/optimized/<run>/`. Profiles and run folders stay local.

This example evaluates NVDA without changing its active settings.

```powershell
& $py parameter_optimization.py --ticker NVDA --model Kronos-mini --start 2024-01-01 --end 2024-06-30 --test-start 2024-07-01 --test-end 2024-09-30 --months 3 --stride 5 --trials 10 --no-apply
```

### LightGBM

`prediction_lightgbm.py` forecasts the next 15 closes for any ticker, including SPY. It shares the Kronos data checks, dates, 54-week backtest and loss. It trains on the ticker's own bars since 2015 and needs no GPU or pretrained weights.

```powershell
& $py prediction_lightgbm.py SPY --forecast-only --no-show
& $py prediction_lightgbm.py NVDA --backtest --no-show
& $py prediction_lightgbm.py SPY --evaluate 2026-04-01 2026-12-11 --compare-kronos
```

- **Model.** One regression covers all horizons. Inputs are returns, volatility, range, moving-average gaps, volume ratios and the horizon. The target is the log return scaled by recent volatility. The output is close only.
- **No lookahead.** The model refits at every forecast date using only labels that had matured by then. It needs 636 consecutive bars before the first forecast. Settings in `configs/lightgbm.yaml` were fixed in advance and have not been tuned.
- **Evaluation.** `--evaluate START END` scores 15-session forecasts lying wholly inside the period. The dates match the `parameter_optimization.py` backtest for the same period and `--stride`. The table includes zero return (loss 1) and drift, the ticker's average past return. Beating zero but not drift means the model adds nothing beyond the long-run trend.
- **Kronos comparison.** `--compare-kronos` adds the built-in Kronos profile on the same dates. That profile was selected on data through September 2025, so use later dates.

Results go to `output/<ticker>/lightgbm/`.

### Script guide

**Daily forecasts.** `prediction_spy.py` validates consecutive bars, selects the profile, loads the checkpoint and tokenizer, and produces CSV and PNG files. `prediction_equity.py` reuses that workflow and selects the SPY profile when the ticker is SPY. Built-in outputs go to `output/SPY/spy_optimized/` or `output/<ticker>/us_general/`. Dated runs add `as_of/YYYY-MM-DD/`. In the CSV, `requested_date` is your input and `last_observed` identifies the closing price used.

| Flag | Effect |
|---|---|
| `--forecast-only` | Skip the weekly backtest. |
| `--backtest` | Run only the 54-week backtest. |
| `--offline` | Use cached bars and weights only. |
| `--no-show` | Save files without opening windows. Supply the ticker for equities. |
| `--as-of` | Set the date explicitly, including for noninteractive forecasts. |

**Research workflow.** The general study and three-model comparison are separate from the ticker optimizer.

| Script | When to use it and what it produces |
|---|---|
| `prepare_research.py` | Downloads three checkpoints and two tokenizers. Adds missing Parquet files for SPY through December 11, 2026 and 15 other assets through September 30, 2025. Existing files are skipped. |
| `run_kronos_optimization.py` | Select a stage with `--mode`. Audit checks devices and weights. Smoke-test runs two forecasts. Sensitivity screens parameters. Optimize selects and freezes profiles. Holdout evaluates them. Predict and visualize produce the forecast and figures. |
| `compare_checkpoints.py` | Screens each model on 12 dates with two seeds, then retests its top three settings on 24 dates with five seeds. Writes `trials.csv`, `confirmation.csv` and `frozen.json`. |
| `checkpoint_report.py` | Called by the comparison script. Replays the frozen models, the built-in SPY configuration and zero return on matched dates. Writes `exploratory.csv`, `summary.csv` and `comparison.png`. |
| `checkpoint_forward.py` | Archives predictions before the next session opens. With `--score`, scores only forecasts with all 15 outcomes. Missed openings cannot be backfilled. |

**How the modules work together.** In `kronos_optimization/`, `data.py` aligns completed sessions and reinvests distributions on ex-dates. `engine.py` pairs historical windows with future timestamps, matches tokenizers and caches predictions by data, code, settings and seed. `ticker.py` handles manual per-symbol searches. The general study uses `stages.py` to screen sample count, lookback, temperature, top-p, checkpoint and top-k. It averages normalized squared losses at 1, 3, 5, 10 and 15 sessions.

`study.py` persists Optuna trials in SQLite. It selects the SPY candidate on SPY and the general candidate on mean loss across 15 auxiliary assets. Study outputs stay separate from the active YAML profiles. `evaluation.py` compares historical mean, momentum, zero return and model forecasts on overlapping and disjoint intervals. `visualization.py` writes charts for parameter sensitivity, cost, horizons and regimes.

**Checks and files.** Run the three test modules with pytest. Two data-dependent checks skip when the SPY snapshot is missing. Run `verify_optimization.py` after generating the study forecasts and charts to recompute losses and check selections, holdout locks, dates and caches. Run `verify_checkpoints.py` after model comparison to verify all 150 screening trials, nine finalists, timestamps, the freeze and replay scores.

| Directory under `US Market Prediction/` | Contents |
|---|---|
| `output/` | Daily app forecasts and weekly backtests |
| `optimization_data/` | Local historical snapshots |
| `optimization_cache/` | Prediction arrays and inference manifests |
| `optimization_results/<study>/` | Search database, metrics, frozen settings and figures |
| `optimization_results/checkpoint_comparison/` | Comparison outputs and dated archives under `forward/` |
| `research/` | Selected reports distributed with this repository |

### Defaults and evidence

| Profile | Model | Lookback | Temperature | Top-k | Paths |
|---|---|---:|---:|---:|---:|
| SPY | Mini | 64 | 1.2 | 50 | 20 |
| Other equities | Mini | 64 | 1.0 | 50 | 20 |

Positive top-k bypasses top-p. The [150-trial study](US%20Market%20Prediction/research/checkpoint_comparison/summary.csv) preserved its winners separately. All three scored worse than zero return in the April–December 2026 exploratory replay. Prospective performance remains unverified.

![Comparison of three checkpoints](US%20Market%20Prediction/research/checkpoint_comparison/comparison.png)

The [earlier study](US%20Market%20Prediction/research/383f03552b36/) includes validation, holdout, model comparison and trial summaries. Weights, raw quotes and caches are excluded. Reproduction requires local runs, and updated data may produce different results.

### Research commands

Continue in the same PowerShell session and directory. Skip this section for daily forecasts. Prepare the inputs once, then run the general study in order. Keep holdout results separate from parameter selection.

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
```

The three-model comparison requires CUDA and can run separately after data preparation.

```powershell
& $py compare_checkpoints.py
& $py verify_checkpoints.py
```

Refresh the local SPY snapshot before archiving. Both commands are manual.

```powershell
& $py checkpoint_forward.py
& $py checkpoint_forward.py --score
```

### Attribution

The model code comes from [ShiYu's Kronos](https://github.com/shiyu-coder/Kronos/tree/67b630e67f6a18c9e9be918d9b4337c960db1e9a) under the original [MIT license](LICENSE). NeoQuasar checkpoint revisions are pinned in `kronos_optimization/engine.py`. Observe the terms of the weight and market data providers.

---

<a id="chinese"></a>

## 中文版

[返回英文版](#english)

使用 Kronos 预训练模型预测 SPY 和美股未来 15 个交易日的走势。支持按日期回看、54 周滚动回测、参数搜索与模型对比。预测仅用于研究。

[US Market Prediction](US%20Market%20Prediction/) 集中了预测入口、研究代码、参数配置、测试和实验结果。根目录的 model 保留上游模型实现。

## 项目结构

日常使用只需运行 [prediction_spy.py](US%20Market%20Prediction/prediction_spy.py) 或 [prediction_equity.py](US%20Market%20Prediction/prediction_equity.py)。两个入口都能直接读取已保存的参数，无需先跑参数搜索。

```text
Kronos-US-Market/
├── model/                         # Kronos 原始模型
│   ├── __init__.py                # 导出模型类，按名称查找模型
│   ├── kronos.py                  # 分词器、预测模型、采样和批量推理接口
│   └── module.py                  # 量化、时间编码、注意力和 Transformer 网络层
├── US Market Prediction/          # 我们开发的部分
│   ├── parameter_optimization.py   # 专属参数优化弹窗及命令行入口
│   ├── prediction_spy.py          # SPY 预测入口及两个程序共用的日线预测、周回测和绘图逻辑
│   ├── prediction_lightgbm.py     # LightGBM 预测、周回测和评估入口
│   ├── lightgbm_model.py          # LightGBM 特征、已到期标签和逐点重训
│   ├── prediction_equity.py       # 个股预测入口，接收股票代码并调用共用逻辑
│   ├── configs/                    # 优化参数与研究设置
│   │   ├── kronos_spy_optimized.yaml  # SPY 专用推理参数
│   │   ├── kronos_us_general.yaml     # 其他美股通用推理参数
│   │   ├── lightgbm.yaml              # LightGBM 固定参数
│   │   └── kronos_optimization.yaml   # 搜索范围、日期划分、随机种子、验证标的和预算
│   ├── kronos_optimization/       # 参数优化与评估模块
│   │   ├── __init__.py            # 标识 Python 包
│   │   ├── data.py                # 交易日历、日线清洗、分红和成交量处理
│   │   ├── engine.py              # 加载权重、构造历史窗口、执行推理并缓存结果
│   │   ├── ticker.py              # 股票参数搜索、滚动窗口、独立回测与配置保存
│   │   ├── stages.py              # 计算预测误差，执行六阶段参数敏感性实验
│   │   ├── study.py               # 管理 Optuna 搜索、跨标的验证和参数冻结
│   │   ├── evaluation.py          # 基准比较、市场状态分析、留出评估和未来预测
│   │   └── visualization.py       # 从实验结果生成 13 张分析图
│   ├── research/                  # 已归档的实验成果
│   │   ├── 383f03552b36/          # 早期优化的参数、试验记录、验证和留出指标
│   │   └── checkpoint_comparison/ # 三种模型的 150 次试验、复评、冻结参数和对比图
│   ├── prepare_research.py        # 下载固定版本的权重并补齐研究行情
│   ├── run_kronos_optimization.py # 参数优化主入口，通过 --mode 选择研究阶段
│   ├── compare_checkpoints.py     # Mini、Small、Base 各测试 50 组参数并分别选优
│   ├── checkpoint_report.py       # 对冻结配置进行历史回放，生成对比表和图
│   ├── checkpoint_forward.py      # 开盘前归档预测，待真实行情齐全后评分
│   ├── verify_optimization.py     # 复核参数优化与留出评估的产物
│   ├── verify_checkpoints.py      # 复算三种模型的筛选、复评和回放分数
│   ├── test_ticker_optimization.py # 窗口边界、模型覆盖、参数隔离和未来数据检查
│   ├── test_lightgbm.py           # 检查 LightGBM 因果性、标签到期和评分
│   ├── test_optimization.py       # 检查时间对齐、未来数据泄漏、指标和采样逻辑
│   └── test_prediction_history.py # 检查日期输入、节假日和缺失行情处理
├── README.md                      # 项目说明与运行指南
├── requirements.txt               # Python 依赖
├── .gitignore                     # 排除环境、权重、原始行情、缓存和本地输出
└── LICENSE                        # 上游 Kronos 的 MIT 许可证
```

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

界面和提示统一使用英文。在 PyCharm 中选择新环境的解释器后直接运行上述两个文件。个股入口先询问代码，两个入口都会询问美东日期。可输入 12/16/2026 或 2026-12-16。输入日期不得晚于美东当天。默认也执行周回测。只生成预测可使用以下命令。

```powershell
& $py prediction_spy.py --forecast-only --no-show
& $py prediction_equity.py NVDA --as-of 2026-12-16 --forecast-only --no-show
```

首次使用需要联网获取 Yahoo Finance 日线和 Hugging Face 的固定版本权重。CSV 与图表保存到 output 下的股票和参数目录。预测从指定日期后的首个 NYSE 交易日开始。盘中或最新收盘价缺失时会从最后有效收盘日开始推算，跨过中间交易日，只展示目标区间。价格为按起点报价换算的总回报等价价格。复权使用当日分红，历史数据可能因供应商修订而改变。

## 按股票优化参数

在 PyCharm 直接运行 [parameter_optimization.py](US%20Market%20Prediction/parameter_optimization.py) 打开英文弹窗。选择股票、模型、优化和回测日期、取样间隔、优化次数、计算设备。可选本地离线行情。联网模式按股票请求日线。离线快照必须覆盖回测截止时最近一个交易日。日期按美东计算，建议选已收盘且数据完整的日期。

- **模型和预算**。固定 Mini、Small 或 Base 时可设 1–100 次。Auto 将至少 3 次的总预算轮流分给三个模型。使用固定随机种子无放回抽取回看长度（16、32、64、128）、温度和 top-k 或 top-p 组合。每组使用 20 条路径、两个种子。较长区间或 Base 模型可能需要较长时间。
- **滚动优化**。可用固定区间，或选择 3、6、12、36 个月窗口。以优化结束日为锚点逐月回移。例如 1–6 月的 3 个月窗口覆盖 1–3、2–4、3–5 和 4–6 月。各窗口单独计分，按平均损失最低选出一组固定参数。重叠窗口共享日期，不能当成独立样本。每次手动运行重新计算，不会自动定时重训。
- **独立回测**。回测开始日必须晚于优化结束日。每段末尾保留 15 个交易日用于验证真实结果。每个窗口至少需要两个有效预测点，优化前需要 128 根日线作为共同历史。先冻结参数，再比较新参数、内置默认和零收益基准（损失 1，越低越好）。对已查看的历史时期重复实验仍属于探索性评估。
- **保存与启用**。每次实验都保存到 `optimization_results/tickers/<代码>/<运行编号>/`。查看 `windows.csv`、`window_winners.csv` 和 `trials.csv` 对照窗口与试验，`best.yaml` 保存当次最佳参数，`backtest.csv` 和 `scores.json` 保存回测。默认勾选启用后，成功结束即更新本机 `configs/optimized/<代码>.yaml`，即使独立回测不如默认也会启用。取消勾选只留档。可用旧实验的 best.yaml 恢复该股票配置，移走专属 YAML 则恢复内置默认。
- **自动读取**。两个预测入口共用参数读取逻辑。专属配置仅在实际数据截止日不早于优化结束日时生效。54 周回测若从更早日期开始，则整段采用内置配置。专属预测保存在 `output/<代码>/optimized/<运行编号>/`。专属参数和运行目录仅在本地保存。

以下示例在快速开始的 PowerShell 环境执行，移除 `--no-apply` 即可启用新参数。

```powershell
& $py parameter_optimization.py --ticker NVDA --model Kronos-mini --start 2024-01-01 --end 2024-06-30 --test-start 2024-07-01 --test-end 2024-09-30 --months 3 --stride 5 --trials 10 --no-apply
```

## LightGBM 预测

`prediction_lightgbm.py` 可预测包括 SPY 在内任意股票未来 15 个交易日的收盘价。行情校验、日期、54 周回测和损失函数均与 Kronos 共用。模型只用该股票 2015 年以来的日线训练，无需 GPU 或预训练权重。

```powershell
& $py prediction_lightgbm.py SPY --forecast-only --no-show
& $py prediction_lightgbm.py NVDA --backtest --no-show
& $py prediction_lightgbm.py SPY --evaluate 2026-04-01 2026-12-11 --compare-kronos
```

- **模型**。一个回归模型覆盖全部预测期限。输入为收益率、波动率、振幅、均线偏离、成交量比率和预测期限，目标为按近期波动率缩放的对数收益，仅输出收盘价。
- **避免未来数据**。每个预测日重新训练，只使用当时已到期的标签。首次预测前需要 636 根连续日线。`configs/lightgbm.yaml` 中的参数为预先固定，未经调优。
- **评估**。`--evaluate 开始 结束` 只计入 15 日结果完全落在区间内的预测。区间和 `--stride` 相同时，日期与 `parameter_optimization.py` 的回测一致。对照包括零收益（损失为 1）和 drift（该股票过去的平均收益）。若只优于零收益而不优于 drift，说明模型没有提供长期趋势以外的信息。
- **与 Kronos 比较**。`--compare-kronos` 在相同日期加入内置 Kronos 配置。该配置使用截至 2025 年 9 月的数据选出，应选择更晚的日期比较。

结果保存在 `output/<股票代码>/lightgbm/`。

## 脚本使用指南

### 日常预测

| 入口 | 输入与处理 | 结果 |
|---|---|---|
| `prediction_spy.py` | 固定标的为 SPY。读取美东日期，校验连续日线，加载 SPY 参数，按 NYSE 日历推算未来交易日。 | 在 `output/SPY/spy_optimized/` 下保存预测和周回测的 CSV、PNG。 |
| `prediction_equity.py` | 接受股票代码或弹窗输入，例如 NVDA。调用 SPY 脚本的共用函数。输入 SPY 时自动切换到 SPY 专用参数。 | 普通股票的结果位于 `output/<股票代码>/us_general/`。 |

指定日期后，结果按 `as_of/YYYY-MM-DD/` 分目录保存。CSV 中的 `requested_date` 是用户指定的日期，`last_observed` 是实际使用的最后收盘日。盘中运行时两个日期可能不同。使用 `--offline` 时仅读取本地行情和权重。使用 `--backtest` 只运行 54 周回测。使用 `--no-show` 时不会弹窗，个股入口需传股票代码。

### 参数优化与模型比较

| 脚本 | 何时使用 | 关键行为与输出 |
|---|---|---|
| `prepare_research.py` | 首次在本机复现实验 | 下载三个模型和两个分词器，补齐 SPY 和 15 个验证标的的 Parquet 文件。已有文件会跳过。SPY 快照截至 2026-12-11，其他标的截至 2025-09-30。 |
| `run_kronos_optimization.py` | 按下方命令分阶段执行 | `audit` 检查模型和设备，`smoke-test` 试跑两条历史预测，`sensitivity` 筛选参数，`optimize` 搜索并冻结配置，`holdout` 评估留出期，`predict` 生成预测，`visualize` 绘图。 |
| `compare_checkpoints.py` | 比较不同规模的模型 | 每种模型先用 12 个日期和两个种子筛选，再用 24 个日期和五个种子复评前三名。保存 `trials.csv`、`confirmation.csv` 和 `frozen.json`。 |
| `checkpoint_report.py` | 由模型比较脚本自动调用 | 将三个冻结候选与现用 SPY 配置、零收益基准放在相同日期回放，生成 `exploratory.csv`、`summary.csv` 和 `comparison.png`。 |
| `checkpoint_forward.py` | 模型比较完成后，使用更新过的 SPY 日线 | 默认在下个交易日开盘前归档预测。加 `--score` 只对已获得全部 15 个交易日真实结果的记录评分。已错过的开盘时间无法补录。 |

### 内部模块如何配合

1. `kronos_optimization/data.py` 确定已经收盘的交易日，统一日期和列名，按除息日构造总回报序列。`engine.py` 将每个预测日期之前的历史窗口与未来日期配对，按模型匹配分词器，并按输入数据、版本、参数和种子缓存预测。
2. `stages.py` 依次比较采样次数、回看长度、温度、Top-p、模型规模和 Top-k。默认比较第 1、3、5、10、15 个交易日相对零收益基准的平方误差，取等权平均，越低越好。
3. `study.py` 根据筛选结果缩小搜索范围，用 SQLite 保存 Optuna 试验。SPY 专用参数按 SPY 验证损失选择，通用参数按 15 个辅助标的的平均损失选择。冻结结果与日常程序读取的 `configs/` 分开保存。
4. `evaluation.py` 对比零收益、历史均值、动量及各组模型参数，分别统计重叠和不重叠区间的误差。`visualization.py` 读取生成的表格，将参数敏感性、模型成本、预测期限及市场状态等图表写入 `charts/`。

### 测试与结果复核

- `test_prediction_history.py` 测试两种日期格式、周末与节假日、末尾缺失收盘价，以及历史窗口中断时的处理。
- `test_optimization.py` 检查预测标签是否跨越分期边界、修改未来价格是否影响历史输入，以及提前收盘、分红、损失函数和 Top-k 过滤。缺少本地 SPY 数据时会跳过两项数据测试。
- `verify_optimization.py` 在优化、留出、预测和绘图完成后运行。从本地预测数组复算损失，并检查参数选择、留出锁、缓存、预测日期及图表数量。
- `verify_checkpoints.py` 在三模型比较完成后运行。从缓存复算 150 次筛选和 9 次复评，检查冻结参数、时间戳和历史回放结果。

### 在哪里找文件

以下路径均相对于 `US Market Prediction/`。只有 `research/` 中的精选结果随 Git 仓库提供。完整复核需要本地运行生成的预测数组和缓存。

| 目录 | 用途 |
|---|---|
| `output/` | 日常 SPY 与个股预测、周回测的表格及图表 |
| `optimization_data/` | 本地原始日线快照 |
| `optimization_cache/` | 各次推理的预测数组及对应的参数记录 |
| `optimization_results/<实验编号>/` | 参数搜索数据库、试验记录、冻结配置、指标和图表 |
| `optimization_results/checkpoint_comparison/` | 三模型对比结果及 `forward/` 下按日期归档的前瞻预测 |
| `research/` | 已整理的历史实验摘要，供直接查阅 |

## 参数与实验证据

| 用途 | 模型 | 回看 | 温度 | Top-k | 采样 |
|---|---|---:|---:|---:|---:|
| SPY | Mini | 64 | 1.2 | 50 | 20 |
| 其他股票 | Mini | 64 | 1.0 | 50 | 20 |

默认参数来自 configs 下的 YAML。正数 top-k 会跳过 top-p。保留原程序的默认配置。后续 150 次独立参数比较的优胜配置另存于 [研究结果](US%20Market%20Prediction/research/checkpoint_comparison/summary.csv)。三个候选模型在 2026 年 4 月至 12 月探索性回放中的归一化损失都高于零收益基准 1。模型优势尚未得到前瞻验证。

![三种模型的比较](US%20Market%20Prediction/research/checkpoint_comparison/comparison.png)

[早期研究](US%20Market%20Prediction/research/383f03552b36/)包括验证、历史留出、模型对比和参数记录。保留的表格来自原实验。权重、原始行情和本地缓存不随仓库分发。用新版行情重跑可能得到不同结果。

## 研究命令

以下命令沿用快速开始中的 `$py`，在 `US Market Prediction/` 下执行。只做日常预测可跳过本节。研究使用固定历史区间，默认比较脚本需要 CUDA。各阶段可单独运行。已有研究结果保存在 research，新运行写入 optimization_results。不要根据历史留出分数重新调整参数。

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
```

三模型比较可在准备好研究数据后单独运行。

```powershell
& $py compare_checkpoints.py
& $py verify_checkpoints.py
```

以下两条命令按需手动执行，不会创建定时任务。归档前请确保本地 SPY 日线已更新。

```powershell
& $py checkpoint_forward.py
& $py checkpoint_forward.py --score
```

## 来源

模型代码来自 [ShiYu 的 Kronos](https://github.com/shiyu-coder/Kronos/tree/67b630e67f6a18c9e9be918d9b4337c960db1e9a)，保留原 [MIT 许可证](LICENSE)。预训练权重来自 NeoQuasar，具体版本见 kronos_optimization/engine.py。使用权重和行情时请遵循相应提供方的条款。
