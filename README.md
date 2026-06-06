# UniDexGrasp (精简版) 在 IsaacSim 运行 L20 PPO 抓取训练

本仓库已经做过瘦身，只保留了能在 IsaacSim 中跑通 L20 PPO 抓取训练的最小必要文件。  
当前配置是精简资产版本，训练对象为 2 个物体（`jar` + `bottle`），用于快速验证和可视化并行训练流程。

## 1. 当前仓库保留内容

核心代码和脚本位于：

- `dexgrasp/train_isaacsim.py`：训练主程序入口，负责启动 Isaac Sim、初始化环境和 PPO 算法，并运行训练循环。
- `dexgrasp/unidex_isaacsim/unidexgrasp_l20_env.py`：L20 手抓取环境的核心实现，包含仿真场景搭建、观测值计算、奖励函数定义和训练逻辑。
- `dexgrasp/cfg/ppo_isaacsim_unidexgrasp_l20_state_trainset.yaml`：PPO 强化学习算法的超参数配置，如学习率、迭代次数、神经网络层数等。
- `dexgrasp/cfg/unidexgrasp_l20_minimal_legacy.yaml`：环境相关的资产配置，指定了训练使用的机器人模型（L20 手）和任务物体（jar + bottle）。
- `dexgrasp/script/create_conda_env_isaacsim.sh`：给已有 `isaaclab` 环境补装本项目依赖的参考脚本。实际复现时更推荐按本文档逐行检查和安装，方便定位依赖冲突。
- `dexgrasp/script/run_train_ppo_isaacsim_unidexgrasp_l20_trainset.sh`：无头（Headless）模式训练启动脚本，适用于服务器端大规模并行训练。
- `dexgrasp/script/run_train_ppo_isaacsim_unidexgrasp_l20_trainset_viewer.sh`：可视化训练启动脚本，会自动打开 Isaac Sim 窗口，方便观察机械手的抓取动作。
- `assets_tiny_l20/`：专门为本项目裁剪的精简资产包，仅包含 L20 机械手和两个典型物体的 3D 模型与点云数据。

## 2. L20 URDF 与关节映射说明

当前 L20 手模型入口是：

```text
assets_tiny_l20/urdf/l20_652/urdf/l20_652.urdf
```

当前 URDF 包已经瘦身，仅保留训练链路需要的文件：

- `assets_tiny_l20/urdf/l20_652/urdf/l20_652.urdf`
- `assets_tiny_l20/urdf/l20_652/meshes/*.STL`
- `assets_tiny_l20/urdf/l20_652/package.xml`

已删除 ROS/Gazebo launch、`config/joint_names_l20_652.yaml`、SolidWorks 导出日志/CSV、带绝对路径的 `l20_652_noROS.urdf`、以及旧的 `l20_652.usd` 缓存。当前代码通过 IsaacLab `UrdfFileCfg` 从 URDF 转换资产，不直接加载仓库里的 USD。

L20 URDF 的非 fixed joint 顺序是：

```text
thumb_joint0..4
index_finger_joint0..3
middle_finger_joint0..3
ring_finger_joint0..3
little_finger_joint0..3
```

复现中手指错乱的主要风险来自先验数据和 URDF/Isaac 关节顺序不一致。数据集 `.npz` 里的 `qpos` 是 ShadowHand 风格 key，例如 `robot0:FFJ*`、`robot0:MFJ*`、`robot0:RFJ*`、`robot0:LFJ*`、`robot0:THJ*`、`WRJR*`、`WRJT*`。环境代码现在不再使用 `list(qpos_dict.values())` 按字典顺序截断，而是在 `dexgrasp/unidex_isaacsim/unidexgrasp_l20_env.py` 中显式映射：

- `THJ* -> thumb_joint*`
- `FFJ* -> index_finger_joint*`
- `MFJ* -> middle_finger_joint*`
- `RFJ* -> ring_finger_joint*`
- `LFJ* -> little_finger_joint*`

四指屈曲关节会从 ShadowHand 正向弯曲转换为 L20 URDF 的负向弯曲，并 clamp 到 L20 joint limit。环境启动后会打印 Isaac 实际 joint order 和 Shadow qpos mapping；如果 Isaac joint order 与 URDF 顺序不同，代码会按 Isaac 实际顺序生成目标 qpos，避免动作、观测和先验目标静默错位。

如果以后替换新的 URDF，需要同步检查：

1. `dexgrasp/cfg/unidexgrasp_l20_minimal_legacy.yaml` 中的 `assetFileName`
2. URDF 的 joint name、joint 数量、joint limit 和 mesh 路径
3. `dexgrasp/unidex_isaacsim/unidexgrasp_l20_env.py` 中的 L20 joint name 清单、fingertip body name、Shadow qpos 到 L20 joint 的映射
4. 启动日志中的 `Isaac joint order` 和 `Shadow qpos mapping`

## 3. 前置条件

1. Linux + NVIDIA GPU（驱动正常）
2. 云服务器已安装 IsaacSim 5.0
3. 云服务器已安装 IsaacLab 2.2.1，位置为 `/root/IsaacLab/`
4. Conda 中已有虚拟环境 `isaaclab`

## 4. 固定路径约定

本文档按下面三个固定位置写命令：

- 项目目录：`/home/5boxfr_i/dexgrasp_policy_l20hand_isaac_version`
- IsaacLab：`/root/IsaacLab/`
- Conda 环境：`isaaclab`

云服务器上的 IsaacSim 5.0 已经随 `isaaclab` 环境配置好；如果机器上同时有独立 `/opt/IsaacSim/setup_conda_env.sh`，启动脚本会自动 source，否则直接使用当前 `isaaclab` 环境里的 IsaacSim 包。

快速检查：

```bash
ls /home/5boxfr_i/dexgrasp_policy_l20hand_isaac_version
ls /root/IsaacLab
conda env list
```

## 5. 检查并补齐 Python 依赖

直接使用云服务器已有的 `isaaclab` 环境，不要新建项目内 `.conda_env` 或其它新环境。先激活环境：

```bash
conda activate isaaclab
```

确认 IsaacSim / IsaacLab / numpy 基本可用：

```bash
python - <<'PY'
import numpy
import torch
print("[CHECK] numpy", numpy.__version__)
print("[CHECK] torch", torch.__version__)
try:
    import isaaclab
    print("[CHECK] isaaclab import ok")
except Exception as exc:
    print("[CHECK] isaaclab import failed:", repr(exc))
PY
```

如果下面依赖缺失，再逐行补装。不要重装 IsaacSim、IsaacLab 或 torch。

```bash
pip install pyyaml scipy pandas matplotlib
pip install gymnasium==0.29.1
pip install tensorboardX
pip install trimesh
pip install transforms3d
pip install termcolor
```

做一次基础 import 检查：

```bash
python - <<'PY'
import gymnasium
import numpy
import yaml
import tensorboardX
print("[CHECK] gymnasium", gymnasium.__version__)
print("[CHECK] numpy", numpy.__version__)
print("[CHECK] pyyaml", yaml.__version__)
print("[CHECK] tensorboardX", tensorboardX.__version__)
PY
```

## 6. 必做自检：无头 1 轮训练

这一步用于确认环境、脚本、配置都可用。

```bash
cd /home/5boxfr_i/dexgrasp_policy_l20hand_isaac_version
conda activate isaaclab
bash dexgrasp/script/run_train_ppo_isaacsim_unidexgrasp_l20_trainset.sh \
  --num_envs 16 \
  --max_iterations 1 \
  --logdir logs/readme_smoke_test
```

成功标志：

1. 日志中出现 `PPO initialized, starting training loop`
2. 日志中出现 `Learning iteration 0/1`
3. 末尾出现 `PPO run finished`
4. `dexgrasp/logs/readme_smoke_test_seed7/metrics.csv` 被生成

如果遇到 numpy 冲突，先确认当前 shell 激活的是 `isaaclab` 环境。这个仓库的 `dexgrasp/script/_isaacsim_env.sh` 默认也会激活 `isaaclab`，并把 `/root/IsaacLab/` 加入 `PYTHONPATH`。

```bash
ls dexgrasp/logs/readme_smoke_test_seed7/metrics.csv
```

## 7. 可视化并行训练（任意轮次）

可视化推荐使用 viewer 脚本，它会自动设置 `DEXGRASP_HEADLESS=0`。

```bash
cd /home/5boxfr_i/dexgrasp_policy_l20hand_isaac_version
conda activate isaaclab
bash dexgrasp/script/run_train_ppo_isaacsim_unidexgrasp_l20_trainset_viewer.sh \
  --num_envs 64 \
  --max_iterations 500 \
  --rendering_mode performance \
  --logdir logs/ppo_l20_viewer_64env_500iter
```

日志目录：

```text
dexgrasp/logs/ppo_l20_viewer_64env_500iter_seed7/
```

## 8. 有先验抓取训练

当前环境有两种先验使用方式：

1. 无先验初始化：默认配置 `dexgrasp/cfg/ppo_isaacsim_unidexgrasp_l20_state_trainset.yaml`。环境会读取数据集里的抓取标签作为 observation/reward 目标，但每个 episode 仍从 L20 零关节和固定手部位置开始。
2. 有先验初始化：新增配置 `dexgrasp/cfg/ppo_isaacsim_unidexgrasp_l20_state_trainset_prior.yaml`。reset 时会采样 `.npz` 抓取标签，把手根位姿和 L20 关节初始化到先验附近，并加入少量位置、姿态和关节噪声。

无头训练：

```bash
cd /home/5boxfr_i/dexgrasp_policy_l20hand_isaac_version
conda activate isaaclab
bash dexgrasp/script/run_train_ppo_isaacsim_unidexgrasp_l20_trainset_prior.sh \
  --num_envs 32 \
  --max_iterations 1200 \
  --logdir logs/ppo_l20_prior
```

如果想在原脚本里临时切换，也可以显式覆盖配置：

```bash
bash dexgrasp/script/run_train_ppo_isaacsim_unidexgrasp_l20_trainset.sh \
  --config=cfg/ppo_isaacsim_unidexgrasp_l20_state_trainset_prior.yaml
```

有先验初始化的关键开关在 legacy override 的 `env` 下：

```yaml
goal_cond: true
reset_with_prior: true
reset_prior_root: true
reset_prior_dofs: true
reset_prior_position_offset: [0.0, 0.0, 0.03]
```

其中 `reset_prior_position_offset` 建议先保留一个很小的 z 方向抬升，避免一开始就把手深插进物体碰撞体。

## 9. generation_L20 的 Mujoco 训练数据

`generation_L20` 用于训练/评估抓取提案生成网络，然后把生成结果映射成 L20 可读的 `.npz` 先验，供 policy 训练读取。为了避免 `dexgraspnet` 当前跑不通的数据子集占用空间，generation 配置已经改为只使用 `mujoco`：

```yaml
root_path: "./data"
categories: ["mujoco"]
dataset_dir: "DFCData"
```

推荐目录结构：

```text
generation_L20/data/DFCData/
  datasetv4.1/mujoco/...
  meshes/mujoco/...
  splits/mujoco.json
```

下载和只解压 `mujoco`：

```bash
cd /home/5boxfr_i/dexgrasp_policy_l20hand_isaac_version/generation_L20
bash scripts/prepare_mujoco_dfcdata.sh
```

这个脚本会下载：

```bash
wget -c https://mirrors.pku.edu.cn/dl-release/UniDexGrasp_CVPR2023/DFCData/datasetv4.1.tar.gz
wget -c https://mirrors.pku.edu.cn/dl-release/UniDexGrasp_CVPR2023/DFCData/meshdatav3.tar.gz
```

然后只抽取 `datasetv4.1/mujoco` 和 `meshdatav3/mujoco`，并把后者放到 `data/DFCData/meshes/mujoco`。`splits` 不建议再用 `wget -r`，如果镜像返回的是 HTML，需要在浏览器里手动保存真实 JSON，至少保证：

```text
generation_L20/data/DFCData/splits/mujoco.json
```

生成网络评估完成后，可以把 `result.pt` 转成 policy 可读取的 `.npz` 先验：

```bash
cd /home/5boxfr_i/dexgrasp_policy_l20hand_isaac_version/generation_L20
python tests/data_for_RL.py \
  --pt_file_path ./eval/result.pt
```

脚本默认会保存到当前仓库的 `assets_tiny_l20/datasetv4.1`，不依赖你从哪个目录启动；也会写出 `assets_tiny_l20/generated_object_code_dict.yaml`，方便把新物体加入 PPO 配置。每个 `.npz` 会按 `object_code` 建目录，并保存为 `qpos/scale/plane` 三个字段；L20 关节名、屈曲方向和 policy 环境中的映射保持一致。

## 10. 训练监控

查看当前系统中是否正在运行训练进程：

```bash
ps -ef | rg "train_isaacsim.py" | rg -v rg
```

查看最新指标：

```bash
cd /home/5boxfr_i/dexgrasp_policy_l20hand_isaac_version
tail -n 20 dexgrasp/logs/ppo_l20_viewer_64env_500iter_seed7/metrics.csv
```

快速读取最终成功率：

```bash
cd /home/5boxfr_i/dexgrasp_policy_l20hand_isaac_version
python3 - <<'PY'
import csv
f = "dexgrasp/logs/ppo_l20_viewer_64env_500iter_seed7/metrics.csv"
rows = list(csv.DictReader(open(f, "r", encoding="utf-8")))
print("rows:", len(rows))
print("last_iter:", rows[-1]["iteration"])
print("last_success_rate:", rows[-1]["episode_success_rate"])
PY
```

## 11. 常见错误

1. `Conda env not found: isaaclab`

```bash
conda env list
conda activate isaaclab
```

2. `Isaac Lab root not found: /root/IsaacLab`

```bash
ls /root/IsaacLab
```

3. IsaacSim import 或 Kit 路径异常

```bash
conda activate isaaclab
python - <<'PY'
import torch
print(torch.__version__)
PY
```

如果云镜像提供了 `/opt/IsaacSim/setup_conda_env.sh`，可以手动 source 一次再运行训练：

```bash
source /opt/IsaacSim/setup_conda_env.sh
```

4. 可视化窗口不显示

- 使用 viewer 脚本
- 确认当前系统存在图形会话（X11/Wayland）

5. 显存不够

- 降低 `--num_envs`，例如 64 降到 32 或 16

## 12. 最短执行路径

```bash
cd /home/5boxfr_i/dexgrasp_policy_l20hand_isaac_version
conda activate isaaclab
pip install pyyaml scipy pandas matplotlib
pip install gymnasium==0.29.1
pip install tensorboardX
pip install trimesh
pip install transforms3d
pip install termcolor
bash dexgrasp/script/run_train_ppo_isaacsim_unidexgrasp_l20_trainset.sh \
  --num_envs 16 \
  --max_iterations 1 \
  --logdir logs/readme_smoke_test
```
