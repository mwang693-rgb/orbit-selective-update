# 实验一　大转向后，模型还按原来的力场预测吗？

接实验四第二轮 Exp2 Part A2 的二维双势场测试。先看同一段历史能否支持小转向和大转向两次预测。暂时不做三维训练或表征干预。

## 在 GPU 机器上运行

在解压或克隆后的项目根目录操作。用已有的 Python 3.10+、NumPy 和支持 CUDA 的 PyTorch 环境即可。代码自己生成数据，无需下载训练集或模型。只用一张卡，作业调度器已经分配好 GPU 时不用再设置卡号。

**第一轮只需要运行这一条命令。**

```bash
python run.py
```

如果新环境缺包，先在合适的 CUDA 环境运行 `python -m pip install -r requirements.txt`。默认任务检测不到 GPU 会直接提示，不会悄悄改用 CPU 长时间训练。

看到 **DONE (pilot)** 后，请把 **`results/pilot/share.zip`** 发回。这个包包含所有三组的预测、统计表和环境信息，不含权重。请在原机器上暂存各组的 `last.pt`，后续可以复用。无需往 GitHub 上传结果。

- 每次启动会先在 CPU 生成轨迹，之后才会开始训练。每 500 步保存一次。被抢占后在同一个目录重跑同一条命令，自动续跑。保持代码、环境和输出路径一致。
- 默认 seed 42，三组依次训练，各 7,500 步，合计 22,500 步。先跑这一轮看现象。单个种子不能作为最终结论。
- 日志中 `[3/3]` 和 `DONE (pilot)` 表示全部完成。每组结束都会更新结果包，作业中断时里面可能只有部分结果。
- 如果只来得及跑一个模型，优先运行 `python run.py --profiles mixed_late`。之后重跑默认命令会复用这个模型。
- 若原版 A2 已有独立权重，直接用下面的评测入口，避免重复训练。两个入口选一个即可。

### 已有权重时

```bash
python run.py --checkpoint /path/to/a2_mixed_late.pt
```

可用 `--device cpu` 在 CPU 评测。支持原版 4 层 4 头、宽度 64、二维输入的 RoPE 模型，严格加载纯 state_dict 或 `model`、`model_state_dict`、`state_dict` 包装。每个文件各运行一次，发回终端打印路径下的 share.zip，附上对应组别和种子。原项目的统计 JSON 不能替代权重。

### 其他入口

| 目的 | 命令 |
| --- | --- |
| CPU 快速检查代码，仅 3 步，分数无研究意义 | `python run.py --mode smoke` |
| 只补 seed 43–46，输出到单独目录 | `python run.py --seeds 43 44 45 46 --out results/extra` |
| 从头跑完整五种子 | `python run.py --mode full` |
| 可选补充 0.02 和 0.25 两组 | `python run.py --profiles pk002 pk025 --out results/other` |
| 单元测试 | `python -m unittest discover -s tests -v` |

不同作业并行时使用不同的 `--out`。同一目录的 share.zip 只汇总本次命令指定的组和种子。

## 第一轮先看什么

打开结果包的 `REPORT.md`。先看 mixed_late 的 out 行。它在训练时见过一段长平滑轨迹后突然转向的情况。问题是，转向前已经足够区分牛顿和胡克的历史，在大转向后是否仍被用到？

1. 先看小转角的预测能否分清两种力场。gain30 应接近 1，同时 rel30 应小。如果小转角都没分清，不能说大转角让这项能力消失。
2. 再看大转角有没有跟上新方向。结合 center_err150、位置误差和 abs_ghost150 判断。整体预测很差时，力场差异也很难解释。
3. 若大转角跟得上新方向，但 gain150 明显低于 gain30、接近 0 且 rel150 变大，检查顺逆时针以及向内转是否复现。对比 smooth、pk005。这个结果最多说明旧信息的使用受转角影响，不能单凭行为断言内部表征消失。

详细设计、复现参数和结果字段见 [EXPERIMENT.md](EXPERIMENT.md)。
