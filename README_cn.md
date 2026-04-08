# 强化学习控制任务智能体

这是一个基于 NumPy 的简洁强化学习项目，实现了一个带资格迹的在线 Actor-Critic 智能体，并使用 Fourier basis 处理连续状态特征。

当前项目支持两个 Gymnasium 经典控制环境：
- `CartPole-v1`
- `MountainCar-v0`

## 项目特点
- 使用 Fourier basis 对连续状态做特征变换
- 使用带 temperature 的 softmax actor 处理离散动作策略
- 使用线性 critic 估计状态价值
- actor 和 critic 都支持 eligibility traces
- 逐步在线更新
- 使用 JSON 配置文件管理训练超参数
- 支持 temperature annealing 以增强探索
- 提供多随机种子实验脚本
- 支持奖励日志输出和奖励曲线绘图
- 支持训练期间最佳模型追踪与恢复
- 支持训练后贪心评估与视频录制

## 项目结构
```text
Reinforcement Learning Agent for Control Tasks/
├── configs/
│   └── actor_critic_configs.json
├── rl/
│   ├── agents/
│   │   └── actor_critic_agent.py
│   ├── features/
│   │   └── fourier_basis.py
│   ├── policies/
│   │   └── softmax_policy.py
│   └── value_functions/
│       └── value_function.py
├── scripts/
│   ├── train_actor_critic.py
│   └── run_multi_seed_experiment.py
├── results/
├── requirements.txt
├── README.md
└── README_cn.md
```

## 安装方式
在虚拟环境中安装依赖：

```powershell
.\.venv\Scripts\pip.exe install -r requirements.txt
```

依赖列表中已经包含 `moviepy` 和 `pygame-ce`，便于在当前 Python 版本下录制评估视频。

## 配置文件
训练超参数放在 [configs/actor_critic_configs.json](configs/actor_critic_configs.json)。

配置文件包含：
- 学习率
- 折扣因子
- eligibility traces 衰减参数
- Fourier 归一化边界
- 初始 temperature
- 退火后的最终 temperature
- temperature annealing 持续的回合数

## 如何训练
请在项目根目录下使用模块方式运行：

```powershell
.\.venv\Scripts\python.exe -m scripts.train_actor_critic --env CartPole-v1 --episodes 700 --plot-path .\results\cartpole_long.png
.\.venv\Scripts\python.exe -m scripts.train_actor_critic --env MountainCar-v0 --episodes 1000 --plot-path .\results\mountaincar_long.png
```

常用参数：
- `--env`：`CartPole-v1` 或 `MountainCar-v0`
- `--episodes`：训练回合数
- `--order`：Fourier basis 阶数，默认 `3`
- `--seed`：随机种子，默认 `0`
- `--config-path`：JSON 配置文件路径
- `--plot-path`：奖励曲线图输出路径
- `--record-video`：训练结束后录制一段贪心评估视频
- `--video-dir`：视频输出目录，默认 `videos/`
- `--render`：训练时渲染环境

## Temperature Annealing
现在 `MountainCar-v0` 默认使用 temperature annealing，在训练前期提高探索，在后期逐渐收敛。

当前默认设置：
- 初始 temperature：`3.0`
- 最终 temperature：`1.25`
- 退火持续：`700` 回合

训练脚本会每 50 回合打印一次当前 temperature。

## 多随机种子实验
你可以运行多随机种子实验并汇总结果：

```powershell
.\.venv\Scripts\python.exe -m scripts.run_multi_seed_experiment --env MountainCar-v0 --episodes 400 --seeds 0 1 2 --plot-path .\results\mountaincar_multi_seed.png --summary-path .\results\mountaincar_multi_seed_summary.json
```

这个脚本会输出：
- 一个均值和标准差的汇总奖励曲线图
- 一个包含最终窗口指标的 JSON 摘要文件

## 当前实验结果
### CartPole-v1
- 训练回合数：`700`
- 最后 50 回合平均奖励：`500.00`
- 结论：很快解出任务，并且训练稳定。

![CartPole Reward Curve](results/cartpole_long.png)

### MountainCar-v0
- 训练回合数：`1000`
- 运行中较好的阶段大约在：`-129` 到 `-131`
- 最后 50 回合平均奖励：`-160.20`
- 结论：相比 `-200` 的平线基线已经明显改善，但长时间训练仍有波动。

![MountainCar Reward Curve](results/mountaincar_long.png)

## GitHub 上传说明
- 仓库现在包含 `.gitignore`，会忽略虚拟环境、Python 缓存、生成的视频以及临时实验产物。
- `results/` 中保留了主要长实验结果图，上传到 GitHub 后可以直接在 README 中显示。
- 如果你想在本地重新生成视频，可以使用 `--record-video`；生成的视频会写入 `videos/`，默认不会被 Git 跟踪。

## 说明
- `CartPole-v1` 的观测空间中速度维度是无穷边界，因此本项目在 Fourier 归一化前使用了有限裁剪范围。
- `MountainCar-v0` 对探索和优化参数更敏感。
- 当前代码结构已经适合继续扩展到其他连续状态控制任务。

## 参考链接
- [Gymnasium CartPole-v1](https://gymnasium.farama.org/environments/classic_control/cart_pole/)
- [Gymnasium MountainCar-v0](https://gymnasium.farama.org/environments/classic_control/mountain_car/)

