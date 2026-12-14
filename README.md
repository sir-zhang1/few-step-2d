# DDIM 与流匹配的少步采样

相同网络、相同更新预算，减少采样调用会损失什么？本仓库给出两个二维任务的配对实验，以及一个不额外调用网络的逐步径向补偿实验。所有数据在本地按分布生成。复查已保存的结果无需 GPU、外部数据集或预训练模型。

![相同初始噪声的 8 步轨迹对照](results/figures/trajectories.png)

圆圈表示高斯起点，三角形表示终点。每个方向扇区取一个起点，四个面板使用同一组起点。灰点是真实分布的样本。

## 三个可直接复核的结果

| 实验 | 双月 | 棋盘格 |
|---|---:|---:|
| 4 次调用，DDIM 的 M | 16.27 | 9.33 |
| 4 次调用，FM 欧拉法的 M | 18.18 | 17.63 |
| 4 次调用，FM 逐步补偿后的 M | 2.034 | 1.341 |
| 8 次调用，FM 逐步补偿后的 M | 0.647 | 0.667 |
| 8 次调用，FM 中点法的 M | 0.912 | 0.666 |

M 是多尺度高斯核的有偏 MMD² 乘以 1000，值越低表示两批样本的核均值越近。表中是 8 个训练种子的平均值。完整数值和标准差见 [summary.csv](results/summary.csv)。

- **速度**　单线程 Apple M5 CPU 每批生成 4096 点。双月任务从 64 次网络调用降到 8 次，DDIM 耗时从 93.99 降到 11.79 毫秒，FM 欧拉法从 93.63 降到 11.74 毫秒。具体数值随硬件和负载变化。
- **补偿**　4 次调用下，FM 逐步补偿相对原欧拉法的平均 M 分别下降 88.8% 和 92.4%。在理想的标准高斯目标上，该补偿恰好恢复尺度，在非高斯分布上可能过量。
- **边界**　棋盘格上，8 次调用的 FM 逐步补偿和中点法的平均 M 很接近，但无效点比例为 9.56% 和 4.13%。用每个种子 65,536 个新起点复查，比例为 9.50% 和 3.99%。中点法在同预算下只走 4 个区间。

![误差、调用数与单批耗时](results/figures/tradeoff.png)

前两图显示 M，水平虚线是两批独立真实样本的参考值。右图显示双月每批耗时。误差线表示种子间样本标准差。上述结论限定于本仓库的二维数据和超参数。

## 运行

使用 Python 3.12。原始运行环境为 Python 3.12.16、PyTorch 2.8.0、macOS arm64、FP32、CPU 单线程。下列命令均在仓库根目录运行。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py verify
```

Windows 的 PowerShell 可用 `py -3.12 -m venv .venv`，然后把示例中的 `python` 换为 `.\.venv\Scripts\python.exe`。Linux 若只需要 CPU，可先从 PyTorch 的 CPU wheel 索引安装 `torch==2.8.0`，再安装其余依赖。安装好 Python 包后，所有实验均可离线运行。

| 命令 | 作用 |
|---|---|
| `python run.py verify` | 核对已发布文件的 SHA-256、日志、参数量、配对关系、统计汇总、实际计时条数及诊断量，并从权重重算 8 个条件的指标 |
| `python run.py render` | 从已发布权重和汇总数据重画 5 张图、生成 6 份 LaTeX 表格行，默认输出到 `rebuilt/` |
| `python run.py smoke` | 用 1 个种子、50 步、128 个评估点检查流程，写入 `smoke/`，只验证程序能跑通 |
| `python run.py full` | 从头训练 32 个模型并完成指标、条件均值诊断、计时、独立复验、图表与核验，输出到 `run/` |
| `python -m fewstep.scale_control` | 使用已保存权重，独立复算下述统一尺度对照，默认写入 `rebuilt/scale/` |

`smoke` 和 `full` 要求输出目录为空。重新运行时可加 `--root run2`。原始结果保存在 `results/`，这些命令不会覆盖它。计时前请尽量避免同时运行大型计算任务。原始训练累计约 339 秒，完整流程另需评估、计时与绘图。跨平台重训可能有浮点差异，耗时和序列化文件哈希无需相等。

在同一台机器上用相同种子重新训练后，32 个模型保存的 EMA 张量逐项相同，1,216 条评估记录也完全一致。以双月数据的 DDIM 为例，首次运行的 64 次与 8 次调用分别耗时 93.99 和 11.79 毫秒，复验时为 91.66 和 11.50 毫秒。仓库保留首次运行记录。两轮使用相同种子，统计时仍按 8 个种子计算。

若训练意外中断，可运行 `python -m fewstep.train --root run --resume`，核对配置后跳过已经训练好的模型。然后按 [run.py](run.py) 中的顺序执行余下阶段。所有阶段均支持 `python -m fewstep.模块名 --help`。

## 把两组终点调到相同尺度

末端除以高斯收缩因子 Pₖ 可能会放大过度。为单独检查最终尺度的作用，对每个数据集、模型、预算和种子重用原来的 4,096 个起点。欧拉法和逐步补偿法各自生成一批点，再用各自的 R 除每个坐标。R 是该批所有坐标的均方根，每批只使用一个缩放系数。缩放系数完全由生成点计算，真实样本只用于评分。

| 8 次网络调用，缩放后均有 R = 1 | 欧拉法的 M | 逐步补偿的 M | 逐步补偿减欧拉法的均差与 95% 配对区间 |
|---|---:|---:|---:|
| 双月 | 3.537 | 0.791 | −2.747 [−2.940, −2.553] |
| 棋盘格 | 1.627 | 0.624 | −1.003 [−1.148, −0.858] |

双月和棋盘格的各 8 对比较中，逐步补偿的 M 都更低。这说明末端整体缩放无法解释全部差异。此处使用已知的目标尺度，属于事后诊断。它和表中通过理论因子放大的末端补偿是两种不同的操作。该结果没有并入原有计时。

[诊断程序](fewstep/scale_control.py) 对 DDIM、FM 及其逐步补偿版本各测 4、8 次调用。共计 [128 行逐种子结果](supplement/scale/scale.csv)、[16 组汇总](supplement/scale/scale_summary.csv) 和 [24 项配对比较](supplement/scale/scale_paired.csv)。表中的 M 和区间为相应 CSV 内 `mmd2` 数值乘以 1,000 后舍入。复验时可以在 `python run.py full` 后另行执行下列命令，并使用新的空输出目录。

```bash
python -m fewstep.scale_control --root run --dest run/scale
```

## 公平性和计算口径

- 双月由两段半圆叠加标准差 0.06 的高斯噪声得到，按解析总体方差标准化。棋盘是边长 2√3 的正方形，4×4 格中行列同奇偶的 8 格为有效区。
- 种子为 11、23、37、47、59、71、83、97。同一个数据集和种子下，两种网络复用初始权重、样本、噪声及均匀时间随机数。时间参数化不同，所以相同随机数不代表相同的信噪比。
- 网络为 27→128→128→128→2，三层 SiLU 隐层，共 36,866 个参数。输入是空间与时间及四组正余弦特征。Adam 更新 16,000 次，每批 512，线性预热 320 步后余弦衰减。评估仅取最后的 EMA 权重，衰减系数为 0.999。
- NFE 是实际神经网络前向调用次数，取 1、2、4、8、16、32、64。DDIM 使用等角网格，初始信号系数 0.02。FM 默认等分线性时间。中点法每个区间调用两次，只有偶数预算才评估。
- 每个种子使用 4096 个独立高斯起点与 4096 个独立参考点，方法之间配对。MMD² 的五个带宽为 0.125、0.25、0.5、1、2，使用全部点对。SW₁ 用 64 个等间距方向。双月的局部错误指还原坐标后到任一弧的最短距离大于 0.12，棋盘格的局部错误包括错格和出界。
- 仅测采样函数，包含时间网格构造，不含权重读取、起点抽样、评估和绘图。每项预热 3 轮，打乱顺序测 11 轮，每个模型取中位数，跨种子取均值与样本标准差。首次替换与全条件均值诊断使用了真实分布信息，不作为推理加速算法。

## 读源码与复核数据

| 源码 | 可以核对的内容 | 对应记录 |
|---|---|---|
| [core.py](fewstep/core.py)、[train.py](fewstep/train.py) | 数据、网络、两种训练目标、配对随机流 | [训练记录](results/logs)、[模型权重](results/weights) |
| [samplers.py](fewstep/samplers.py) | DDIM、FM、时间网格、逐步及末端补偿、中点法 | [逐种子指标](results/metrics.csv) |
| [metrics.py](fewstep/metrics.py)、[evaluate.py](fewstep/evaluate.py) | 分块精确核计算、投影距离、局部错误、起点扫描 | [汇总](results/summary.csv)、[配对差](results/paired.csv) |
| [benchmark.py](fewstep/benchmark.py) | 墙钟计时、预热、随机轮换 | [原始计时](results/timing.csv)、[环境](results/timing.json) |
| [oracle.py](fewstep/oracle.py) | 棋盘矩形积分、双月求积、首步替换 | [诊断汇总](results/oracle_summary.csv) |
| [moment.py](fewstep/moment.py) | 真实边缘输入的一步二阶矩预测与实测 | [二阶矩](results/moment_summary.csv) |
| [boundary.py](fewstep/boundary.py) | 独立起点的错格、出界与状态翻转 | [独立复验](results/boundary_summary.csv) |
| [summarize.py](fewstep/summarize.py)、[verify.py](fewstep/verify.py) | 汇总、配对区间、检查和重算 | [完整性清单](results/SHA256SUMS) |
| [figures.py](fewstep/figures.py)、[tables.py](fewstep/tables.py) | 排版图和表格行 | [图](results/figures)、[表](results/tables) |

### 常用字段

- `sampler` 的 `ddim` 和 `fm` 是两种基线。后缀 `_step` 为逐步径向补偿，`_end` 为末端放大，`_mid` 为显式中点法，`_angle` 为等角，`_match` 为与 DDIM 对齐网格和初值。`start` 是 DDIM 起点敏感性实验，必须结合 `a0` 读取。`real` 是两批独立真样本的对比。
- `mmd2` 是未放大的有偏 MMD²，读表时乘 1000。`mmd2_unbiased` 是去掉同批自身配对项的 U 统计量，有限样本下可能为负。`leak` 用 0 至 1 的比例记录，乘 100 才是百分比。`rms` 的目标值为 1。
- `paired.csv` 里所有差值均为左方法减右方法，`negative` 统计差值小于零的种子数。区间按种子做配对 t 估计，用于描述波动，未校正多重比较。
- 条件均值表里的 `oracle` 是同网格有限步参考轨迹，仍有离散化误差。`_first` 只把第一次网络预测换为条件均值。`endpoint_rmse` 衡量同起点样本的坐标偏差，与比较整体分布的 MMD² 不同。

## 参考资料

- [DDPM](https://arxiv.org/abs/2006.11239) 和 [DDIM](https://arxiv.org/abs/2010.02502) 提供噪声回归及确定性采样基础。
- [Flow Matching](https://arxiv.org/abs/2210.02747) 和 [Rectified Flow](https://arxiv.org/abs/2209.03003) 讨论条件速度、线性插值与重新配对。
- [Diffusion Meets Flow Matching](https://diffusionflow.github.io/)、[TrigFlow](https://arxiv.org/abs/2410.11081)、[Align Your Steps](https://proceedings.mlr.press/v235/sabour24a.html) 与 [EDM](https://arxiv.org/abs/2206.00364) 介绍采样器对应关系、角度参数化及调度。
- [A Kernel Two-Sample Test](https://www.jmlr.org/papers/v13/gretton12a.html) 和 [Sliced and Radon Wasserstein Barycenters of Measures](https://doi.org/10.1007/s10851-014-0506-3) 提供分布度量背景。
