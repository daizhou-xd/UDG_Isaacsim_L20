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

### 8.1 当前单姿势 L20 prior 实验记录

#### 四、关节映射与数据转换

本阶段的目标是把 generation 网络输出的 ShadowHand 抓取结果，转换为 L20 手在 PPO 环境中可读取的抓取先验。实际调试后发现，仅靠关节名映射无法保证稳定可用的 L20 抓取姿态，主要原因有三点：

1. ShadowHand 和 L20 的运动学结构并不一致。尤其是大拇指和小拇指，两者的根部自由度、关节轴方向和指段结构差异较明显，简单按 joint name 一一对应会导致姿态偏差。
2. L20 手和 ShadowHand 的尺寸、掌心坐标系、手指长度都有差异。即使关节角方向修正正确，原始 ShadowHand 抓取迁移到 L20 后也可能出现指尖位置不贴合物体、拇指闭合不足或手掌位置偏移。
3. 数据集 `.npz` 中的 qpos 是 ShadowHand 风格 key，例如 `robot0:FFJ*`、`robot0:MFJ*`、`robot0:RFJ*`、`robot0:LFJ*`、`robot0:THJ*`。如果直接使用 `qpos_dict.values()` 或依赖字典顺序，会造成手指整体错位。

因此当前采用更保守的流程：先通过可视化逐条检查映射结果，选出肉眼效果最好的单条抓取，再把这一条包装成 PPO 可读取的 L20 prior。这个流程牺牲了数据多样性，但避免了大量质量不稳定的映射结果污染 PPO 训练。

当前调试过的一条效果较好的抓取来自：

```text
generation_L20/eval/result.pt
flattened num = 4
object_code  = mujoco/Cole_Hardware_Electric_Pot_Assortment_55
scale        = 0.1
```

generation 环境中可视化这条映射结果：

```bash
cd /root/gpufree-data/dexgrasp_policy_l20hand_isaac_version/generation_L20
conda activate unidexgrasp_gen

python tests/visualize_mapping_l20.py \
  --pt_file_path ./eval/result.pt \
  --num 4
```

最终选中的 `num=4` 会被单独导出为 policy 可读的 `.npz`。注意这里不是批量转换全部结果，而是只把这一条稳定姿态包装成 PPO 先验：

```bash
python tests/data_for_RL.py \
  --pt_file_path ./eval/result.pt \
  --asset_root ../assets_tiny_l20 \
  --indices 4 \
  --start_index 0 \
  --clear_target_object_dirs
```

生成的 policy prior 路径是：

```text
assets_tiny_l20/datasetv4.1/mujoco/Cole_Hardware_Electric_Pot_Assortment_55/00000.npz
```

`--indices 4` 表示只导出 flattened result 的第 4 条；`--clear_target_object_dirs` 会先清空该 object 目录下旧的 `.npz`，确保 PPO 加载时只看到这一种姿势。PPO 环境当前会读取某个 object 目录下的所有 `.npz`，所以如果目录中残留多条 prior，即使配置了 `random_prior: false`，也仍然可能读到不期望的数据。

该物体需要补齐 scale `0.1 -> 010` 的 policy 资产：

```text
assets_tiny_l20/meshdatav3_scaled/mujoco/Cole_Hardware_Electric_Pot_Assortment_55/coacd/coacd_010.urdf
assets_tiny_l20/meshdatav3_scaled/mujoco/Cole_Hardware_Electric_Pot_Assortment_55/coacd/decomposed_010.obj
assets_tiny_l20/meshdatav3_pc_feat/mujoco/Cole_Hardware_Electric_Pot_Assortment_55/pc_feat_010.npy
```

转换后直接看 policy 资产和 prior：

```bash
cd /root/gpufree-data/dexgrasp_policy_l20hand_isaac_version/generation_L20
conda activate unidexgrasp_gen

python tests/visualize_asset_tiny_prior_l20.py \
  --asset_root ../assets_tiny_l20 \
  --object_code mujoco/Cole_Hardware_Electric_Pot_Assortment_55 \
  --prior_idx 0 \
  --show_plane
```

这一步读取的是 `assets_tiny_l20` 中 PPO 实际使用的物体 mesh 和 `datasetv4.1` prior，不再依赖 generation 的 `result.pt`。因此它可以用来确认：导出的 `.npz`、缩放后的物体资产、URDF scale 后缀和 PPO 配置中的 object scale 是否一致。

#### 五、PPO 训练与优化

PPO 阶段不再尝试从大量生成姿态中随机学习，而是先固定单物体、单姿势，观察策略能否在一个可靠先验附近完成抓取和提升。当前实验的核心假设是：如果 reset 已经放在一个较好的抓取姿态附近，PPO 主要需要学习的是稳定闭合、保持接触和抬升物体，而不是从远处重新探索完整抓取。

当前 PPO prior 配置 `dexgrasp/cfg/ppo_isaacsim_unidexgrasp_l20_state_trainset_prior.yaml` 已改为单物体、单姿势：

```yaml
legacy_task_overrides:
  env:
    object_code_dict:
      mujoco/Cole_Hardware_Electric_Pot_Assortment_55:
      - 0.1
    max_scene_variants: 1
    random_prior: false
    reset_with_prior: true
    reset_prior_root: true
    reset_prior_dofs: true
    resetPositionNoise: 0.0
    resetRotationNoise: 0.0
    resetDofPosRandomInterval: 0.0
```

为了让单姿势先验真正生效，需要特别注意以下配置：

```yaml
useRelativeControl: true
dofSpeedScale: 4.0
use_urdf_joint_limits: true
enforce_hard_joint_limits: true
clip_actions: 0.25
```

`useRelativeControl: true` 非常关键。若使用绝对关节控制，策略初始动作接近 0 时会被映射到每个关节限位的中点，导致 reset 到 prior 后手指逐渐松开，尤其是大拇指会显得疲软。相对控制下，零动作表示保持当前 prior 姿态，策略只在先验附近输出小增量，更适合“照着这一种姿势抓”的实验设定。

`use_urdf_joint_limits` 和 `enforce_hard_joint_limits` 用于解决 Isaac 导入 URDF 后 soft joint limit 不可靠的问题。环境启动时会从 L20 URDF 读取 hard limit，并按 Isaac 实际 joint order 重排后覆盖训练中的 lower/upper limit；运行中如果关节状态越界，会被 clamp 回合法范围，并清零越界关节速度。这一项对防止手指乱甩非常重要。

此外，大拇指的 actuator 已单独加硬。`thumb_joint.*` 使用更高的 stiffness、damping 和 effort limit，避免接触物体时拇指支撑不足；其他四指仍使用较温和的控制参数，减少整体抖动。

训练时建议先开 viewer：

```bash
cd /root/gpufree-data/dexgrasp_policy_l20hand_isaac_version/dexgrasp
conda activate isaaclab

DEXGRASP_HEADLESS=0 \
NUM_ENVS=4 \
MAX_ITERATIONS=50 \
LOGDIR=logs/ppo_pot_single_prior_viewer \
bash script/run_train_ppo_isaacsim_unidexgrasp_l20_trainset_prior.sh \
  --rendering_mode=quality
```

确认姿态稳定后再无头训练：

```bash
DEXGRASP_HEADLESS=1 \
NUM_ENVS=32 \
MAX_ITERATIONS=1200 \
LOGDIR=logs/ppo_pot_single_prior_headless \
bash script/run_train_ppo_isaacsim_unidexgrasp_l20_trainset_prior.sh
```

本轮调试中比较重要的环境代码改动：

- prior 加载会按当前 object variant 的 `object_scale` 过滤 `.npz`。兼容官方数据里 `16.6667 = 1 / 0.06` 这种倒数 scale 写法。
- L20 joint target 不再依赖 `qpos_dict.values()` 顺序，而是按 Isaac 实际 `joint_names` 显式构造。
- 启动时从 L20 URDF 读取 hard joint limits，并按 Isaac joint order 覆盖环境里的 lower/upper limit。
- 运行中如果 joint state 越过 hard limit，会 clamp 回 URDF 限位内，并清零越界关节速度。
- PPO prior 配置使用 `useRelativeControl: true` 和较小 `dofSpeedScale`，避免 reset 到 prior 后被绝对动作拉回关节中点。
- 大拇指 actuator 单独加硬：`thumb_joint.*` 使用更高的 `stiffness/damping/effort_limit_sim`，避免接触时显得疲软。

对应症状和处理：

```text
手掌整体抽搐远离物体:
  降低 transition_scale / orientation_scale / clip_actions / init_noise_std。

手指甩出不可能角度:
  检查 URDF hard limits 是否启用；查看启动日志里的 per-joint limit 打印。

reset 后大拇指或手指慢慢松开:
  使用 useRelativeControl: true，零动作保持 prior，不要用绝对动作直接映射到关节限位中点。
```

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

最终 `DFCData` 目录应该长这样：

```text
generation_L20/data/DFCData/
  datasetv4.1/
    mujoco/<object_name>/*.npz
  meshes/
    mujoco/<object_name>/
      coacd/decomposed.obj
      coacd/coacd.urdf
      pc.npy
      poses.npy
      pcs.npy
      pcs_table.npy
  splits/
    mujoco.json
```

官方 `mujoco.json` 常见情况是 `train: []`、`test: 896`，它更像 test-only split。当前只保留 `mujoco` 训练时，需要把这 896 个物体重新切成 train/test，例如固定 seed 的 90/10：

```bash
cd /home/5boxfr_i/dexgrasp_policy_l20hand_isaac_version/generation_L20
mkdir -p data/DFCData/splits
python - <<'PY'
import json, hashlib
from pathlib import Path

src = Path("datasets/mujoco.json")
dst = Path("data/DFCData/splits/mujoco.json")
data = json.loads(src.read_text(encoding="utf-8"))
items = sorted(
    set(data.get("train", []) + data.get("test", [])),
    key=lambda x: hashlib.sha256(("seed7:" + x).encode()).hexdigest(),
)
n_train = int(len(items) * 0.9)
out = {"train": sorted(items[:n_train]), "test": sorted(items[n_train:])}
dst.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print("total", len(items), "train", len(out["train"]), "test", len(out["test"]))
PY
```

如果需要把下载好的精简数据包分享给别人，可以只打包这三部分：

```bash
cd /home/5boxfr_i/dexgrasp_policy_l20hand_isaac_version/generation_L20/data
tar -czf DFCData_mujoco_only.tar.gz \
  -C DFCData \
  datasetv4.1/mujoco \
  meshes/mujoco \
  splits/mujoco.json
sha256sum DFCData_mujoco_only.tar.gz > DFCData_mujoco_only.tar.gz.sha256
```

生成网络评估完成后，可以把 `result.pt` 转成 policy 可读取的 `.npz` 先验：

```bash
cd /home/5boxfr_i/dexgrasp_policy_l20hand_isaac_version/generation_L20
python tests/data_for_RL.py \
  --pt_file_path ./eval/result.pt
```

脚本默认会保存到当前仓库的 `assets_tiny_l20/datasetv4.1`，不依赖你从哪个目录启动；也会写出 `assets_tiny_l20/generated_object_code_dict.yaml`，方便把新物体加入 PPO 配置。每个 `.npz` 会按 `object_code` 建目录，并保存为 `qpos/scale/plane` 三个字段；L20 关节名、屈曲方向和 policy 环境中的映射保持一致。

## 10. generation_L20 专用环境

`generation_L20` 不建议使用 `isaaclab` 环境。它基本沿用 UniDexGrasp 原版 generation 栈，需要单独的 Python 3.8、PyTorch 1.10/cu113、PyTorch3D 0.6.2/cu113 和 CSDF。`isaaclab` 继续用于 IsaacSim/IsaacLab policy 训练；`unidexgrasp_gen` 只用于抓取提案生成网络。

如果云服务器默认 CUDA 是 12.x，编译 CSDF 时会报：

```text
The detected CUDA version (12.8) mismatches the version that was used to compile PyTorch (11.3)
```

需要安装 CUDA 11.3 toolkit，并确保当前 shell 的 `nvcc` 指向 `/usr/local/cuda-11.3/bin/nvcc`：

```bash
cd /tmp
wget -c https://developer.download.nvidia.com/compute/cuda/11.3.1/local_installers/cuda_11.3.1_465.19.01_linux.run
sh cuda_11.3.1_465.19.01_linux.run \
  --silent \
  --toolkit \
  --installpath=/usr/local/cuda-11.3 \
  --no-opengl-libs \
  --no-drm \
  --override

export CUDA_HOME=/usr/local/cuda-11.3
export PATH=/usr/local/cuda-11.3/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-11.3/lib64:$LD_LIBRARY_PATH
hash -r
which nvcc
nvcc --version
```

创建并安装 generation 环境：

```bash
conda create -n unidexgrasp_gen python=3.8 -y
conda activate unidexgrasp_gen

pip install torch==1.10.0+cu113 torchvision==0.11.0+cu113 torchaudio==0.10.0+cu113 \
  --extra-index-url https://download.pytorch.org/whl/cu113
conda install -y https://mirrors.bfsu.edu.cn/anaconda/cloud/pytorch3d/linux-64/pytorch3d-0.6.2-py38_cu113_pyt1100.tar.bz2

cd /home/5boxfr_i/dexgrasp_policy_l20hand_isaac_version/generation_L20
pip install -r requirements.txt
pip install setuptools==58.0.4 packaging ipdb

cd thirdparty/pytorch_kinematics
pip install -e .

cd ../nflows
pip install -e .
```

CSDF 编译还要求 host compiler 不高于 CUDA 11.3 支持范围。若报 `gcc versions later than 10 are not supported`，安装并指定 gcc-10/g++-10：

```bash
apt-get update
apt-get install -y gcc-10 g++-10

conda activate unidexgrasp_gen
export CUDA_HOME=/usr/local/cuda-11.3
export PATH=/usr/local/cuda-11.3/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-11.3/lib64:$LD_LIBRARY_PATH
export CC=/usr/bin/gcc-10
export CXX=/usr/bin/g++-10
export CUDAHOSTCXX=/usr/bin/g++-10
export MAX_JOBS=1

cd /home/5boxfr_i/dexgrasp_policy_l20hand_isaac_version/generation_L20/thirdparty/CSDF
rm -rf build csdf.egg-info
pip install -e .
```

验证：

```bash
python - <<'PY'
import torch
print("torch", torch.__version__, torch.version.cuda)
print("cuda available", torch.cuda.is_available())
import pytorch3d
from csdf import index_vertices_by_faces, compute_sdf
print("pytorch3d ok")
print("csdf ok")
PY
```

以后每次进入 generation 环境，先设置：

```bash
conda activate unidexgrasp_gen
export CUDA_HOME=/usr/local/cuda-11.3
export PATH=/usr/local/cuda-11.3/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-11.3/lib64:$LD_LIBRARY_PATH
export CC=/usr/bin/gcc-10
export CXX=/usr/bin/g++-10
export CUDAHOSTCXX=/usr/bin/g++-10
```

## 11. generation_L20 四阶段训练

四个抓取提案生成网络的关系是：

```text
阶段一：独立训练，可以并行，但单卡时建议顺序跑
  1. GraspIPDF    旋转预测
  2. ContactNet   接触图预测
  3. GraspGlow    基础姿态预测

阶段二：联合训练，依赖阶段一的 IPDF 和 ContactNet 权重
  4. GraspGlow Joint
```

先做一个最小 smoke test：

```bash
cd /home/5boxfr_i/dexgrasp_policy_l20hand_isaac_version/generation_L20
python network/train.py \
  --config-name ipdf_config \
  --exp-dir ./runs/smoke_ipdf \
  total_epoch=1 batch_size=2 num_workers=0 freq.save=1 freq.test=999999
```

单卡顺序训练命令：

```bash
python network/train.py \
  --config-name ipdf_config \
  --exp-dir ./runs/exp_ipdf_mujoco

python network/train.py \
  --config-name cm_net_config \
  --exp-dir ./runs/exp_cm_mujoco

python network/train.py \
  --config-name glow_config \
  --exp-dir ./runs/exp_glow_mujoco
```

阶段一结束后找最新权重：

```bash
ls runs/exp_ipdf_mujoco/ckpt/*.pt | tail -1
ls runs/exp_cm_mujoco/ckpt/*.pt | tail -1
```

然后启动 joint 微调，把 `model_XXXXXX.pt` 换成上一步输出的真实文件：

```bash
python network/train.py \
  --config-name glow_joint_config \
  --exp-dir ./runs/exp_glow_joint_mujoco \
  model.rotation_net.ckpt_path=./runs/exp_ipdf_mujoco/ckpt/model_XXXXXX.pt \
  model.contact_net.ckpt_path=./runs/exp_cm_mujoco/ckpt/model_XXXXXX.pt
```

默认配置很长：

```text
IPDF / ContactNet / GraspGlow: total_epoch = 250
GraspGlow Joint:              total_epoch = 2000
```

`tqdm` 里类似 `1405/10516` 的分母是当前 dataloader 的 batch 数，不是总 epoch。`10516` 大致等于训练样本数除以 batch size。只保留 mujoco 后，806 个 train 物体仍会展开出大量 `.npz` 抓取样本，所以一个 epoch 可能很久。

默认 `freq.save=10000` 偏低，建议先用命令行覆盖更频繁保存，并暂时关闭昂贵的 test：

```bash
python network/train.py \
  --config-name ipdf_config \
  --exp-dir ./runs/exp_ipdf_mujoco \
  freq.save=500 freq.plot=50 freq.test=999999
```

注意 checkpoint 文件名里的数字来自内部 epoch counter，不是 dataloader epoch。例如 `model_000101.pt` 可能是在第 10000 个 iteration 触发保存时写出的，属于正常现象。

TensorBoard：

```bash
cd /home/5boxfr_i/dexgrasp_policy_l20hand_isaac_version/generation_L20
tensorboard --logdir runs --host 0.0.0.0 --port 6006
```

如果服务器端口不能直接访问，在本地做 SSH 转发：

```bash
ssh -L 6006:127.0.0.1:6006 root@服务器IP
```

多 GPU 说明：当前 `network/train.py` 是单进程单卡训练，没有 DDP。8 卡不会自动加速单个模型，但可以把 IPDF、ContactNet、Glow 分别放到不同 GPU 并行跑：

```bash
CUDA_VISIBLE_DEVICES=0 python network/train.py --config-name ipdf_config --exp-dir ./runs/exp_ipdf_mujoco cuda_id=0
CUDA_VISIBLE_DEVICES=1 python network/train.py --config-name cm_net_config --exp-dir ./runs/exp_cm_mujoco cuda_id=0
CUDA_VISIBLE_DEVICES=2 python network/train.py --config-name glow_config --exp-dir ./runs/exp_glow_mujoco cuda_id=0
```

## 12. Policy 训练监控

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

## 13. 常见错误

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

6. `viewer.sh` 调用训练脚本时报 `权限不够`

```bash
cd /home/5boxfr_i/dexgrasp_policy_l20hand_isaac_version
chmod +x dexgrasp/script/*.sh
```

也可以绕过 viewer 脚本：

```bash
DEXGRASP_HEADLESS=0 bash dexgrasp/script/run_train_ppo_isaacsim_unidexgrasp_l20_trainset.sh \
  --num_envs 64 \
  --max_iterations 500 \
  --rendering_mode performance \
  --logdir logs/ppo_l20_viewer_64env_500iter
```

7. generation 环境缺包，例如 `No module named transforms3d`

不要在 `isaaclab` 环境里补 generation 栈；按上面的 `unidexgrasp_gen` 独立环境重新安装。`isaaclab` 只用于 policy/IsaacLab。

8. CSDF 编译错误

```text
detected CUDA version 12.8 mismatches PyTorch 11.3
```

说明当前 `nvcc` 还是系统 CUDA 12.x。重新设置：

```bash
export CUDA_HOME=/usr/local/cuda-11.3
export PATH=/usr/local/cuda-11.3/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda-11.3/lib64:$LD_LIBRARY_PATH
hash -r
which nvcc
nvcc --version
```

```text
gcc versions later than 10 are not supported
```

说明 CUDA 11.3 找到了，但 host gcc 太新。设置：

```bash
export CC=/usr/bin/gcc-10
export CXX=/usr/bin/g++-10
export CUDAHOSTCXX=/usr/bin/g++-10
```

## 14. 最短执行路径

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
