from __future__ import annotations

import os
import os.path as osp
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation as R

import isaaclab.sim as sim_utils
from isaaclab.actuators.actuator_cfg import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg, ViewerCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import TiledCamera, TiledCameraCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils import configclass
from isaaclab.utils.math import (
    euler_xyz_from_quat,
    quat_apply,
    quat_conjugate,
    quat_from_euler_xyz,
    quat_mul,
    saturate,
    scale_transform,
    transform_points,
    unproject_depth,
    unscale_transform,
)

try:
    from pointnet2_ops import pointnet2_utils
except Exception:
    pointnet2_utils = None

PROJECT_ROOT = osp.realpath(osp.join(osp.dirname(__file__), "..", ".."))
DEXGRASP_ROOT = osp.realpath(osp.join(osp.dirname(__file__), ".."))

L20_EXPECTED_JOINT_NAMES = [
    "thumb_joint0",
    "thumb_joint1",
    "thumb_joint2",
    "thumb_joint3",
    "thumb_joint4",
    "index_finger_joint0",
    "index_finger_joint1",
    "index_finger_joint2",
    "index_finger_joint3",
    "middle_finger_joint0",
    "middle_finger_joint1",
    "middle_finger_joint2",
    "middle_finger_joint3",
    "ring_finger_joint0",
    "ring_finger_joint1",
    "ring_finger_joint2",
    "ring_finger_joint3",
    "little_finger_joint0",
    "little_finger_joint1",
    "little_finger_joint2",
    "little_finger_joint3",
]

SHADOW_WRIST_ROT_KEYS = ("WRJRx", "WRJRy", "WRJRz")
SHADOW_WRIST_POS_KEYS = ("WRJTx", "WRJTy", "WRJTz")
SHADOW_QPOS_TO_L20_JOINTS: dict[str, tuple[str, float]] = {
    "thumb_joint0": ("robot0:THJ3", 1.0),
    "thumb_joint1": ("robot0:THJ4", 1.0),
    "thumb_joint2": ("robot0:THJ2", 1.0),
    "thumb_joint3": ("robot0:THJ1", 1.0),
    "thumb_joint4": ("robot0:THJ0", 1.0),
    "index_finger_joint0": ("robot0:FFJ3", 1.0),
    "index_finger_joint1": ("robot0:FFJ2", -1.0),
    "index_finger_joint2": ("robot0:FFJ1", -1.0),
    "index_finger_joint3": ("robot0:FFJ0", -1.0),
    "middle_finger_joint0": ("robot0:MFJ3", 1.0),
    "middle_finger_joint1": ("robot0:MFJ2", -1.0),
    "middle_finger_joint2": ("robot0:MFJ1", -1.0),
    "middle_finger_joint3": ("robot0:MFJ0", -1.0),
    "ring_finger_joint0": ("robot0:RFJ3", 1.0),
    "ring_finger_joint1": ("robot0:RFJ2", -1.0),
    "ring_finger_joint2": ("robot0:RFJ1", -1.0),
    "ring_finger_joint3": ("robot0:RFJ0", -1.0),
    "little_finger_joint0": ("robot0:LFJ3", 1.0),
    "little_finger_joint1": ("robot0:LFJ2", -1.0),
    "little_finger_joint2": ("robot0:LFJ1", -1.0),
    "little_finger_joint3": ("robot0:LFJ0", -1.0),
}


def _resolve_path(path: str) -> str:
    if osp.isabs(path):
        return path
    return osp.realpath(osp.join(DEXGRASP_ROOT, path))


def _parse_urdf_joint_names(urdf_path: str) -> list[str]:
    root = ET.parse(urdf_path).getroot()
    joint_names: list[str] = []
    for joint in root.findall("joint"):
        if joint.attrib.get("type", "fixed") != "fixed":
            joint_names.append(joint.attrib["name"])
    return joint_names


def _parse_urdf_joint_limits(urdf_path: str) -> dict[str, tuple[float, float]]:
    root = ET.parse(urdf_path).getroot()
    joint_limits: dict[str, tuple[float, float]] = {}
    for joint in root.findall("joint"):
        if joint.attrib.get("type", "fixed") == "fixed":
            continue
        limit = joint.find("limit")
        if limit is None or "lower" not in limit.attrib or "upper" not in limit.attrib:
            raise ValueError(f"URDF joint {joint.attrib.get('name', '<unnamed>')} is missing lower/upper limits")
        lower = float(limit.attrib["lower"])
        upper = float(limit.attrib["upper"])
        if lower > upper:
            raise ValueError(f"URDF joint {joint.attrib['name']} has invalid limits: lower={lower}, upper={upper}")
        joint_limits[joint.attrib["name"]] = (lower, upper)
    return joint_limits


def _scale_to_str(scale: float) -> str:
    scale_to_str = {0.06: "006", 0.08: "008", 0.1: "010", 0.12: "012", 0.15: "015"}
    rounded = round(float(scale), 2)
    if rounded not in scale_to_str:
        raise ValueError(f"Unsupported UniDexGrasp object scale: {scale}")
    return scale_to_str[rounded]


def _sample_scale_matches_object_scale(sample_scale: float, object_scale: float, atol: float = 1e-3) -> bool:
    sample_scale = float(sample_scale)
    object_scale = float(object_scale)
    if abs(sample_scale - object_scale) <= atol:
        return True
    if abs(sample_scale * object_scale - 1.0) <= atol:
        return True
    return False


def _read_npz_scale(sample: np.lib.npyio.NpzFile) -> float | None:
    scale_key = "scale" if "scale" in sample.files else "arr_1" if "arr_1" in sample.files else None
    if scale_key is None:
        return None
    scale_arr = np.asarray(sample[scale_key]).reshape(-1)
    if scale_arr.size == 0:
        return None
    return float(scale_arr[0])


def _load_object_code_dict(env_params: dict) -> dict[str, list[float]]:
    object_code_dict: dict[str, list[float]] = dict(env_params.get("object_code_dict", {}) or {})
    object_code_dict_file = env_params.get("object_code_dict_file")
    if object_code_dict_file:
        dict_file_path = _resolve_path(str(object_code_dict_file))
        if not osp.exists(dict_file_path):
            raise FileNotFoundError(f"object_code_dict_file not found: {dict_file_path}")
        with open(dict_file_path, "r", encoding="utf-8") as f:
            raw_text = f.read().strip()
        if not raw_text:
            raise ValueError(f"object_code_dict_file is empty: {dict_file_path}")
        if not raw_text.lstrip().startswith("{"):
            raw_text = "{\n" + raw_text + "\n}"
        loaded = yaml.safe_load(raw_text)
        if not isinstance(loaded, dict):
            raise ValueError(f"object_code_dict_file must parse to a dict: {dict_file_path}")
        merge_mode = str(env_params.get("object_code_dict_merge_mode", "file_overrides_inline")).strip().lower()
        if merge_mode in {"inline_overrides_file", "inline", "inline_first"}:
            object_code_dict = {**loaded, **object_code_dict}
        elif merge_mode in {"file_overrides_inline", "file", "file_first"}:
            object_code_dict = {**object_code_dict, **loaded}
        else:
            raise ValueError(
                "Unsupported object_code_dict_merge_mode=%s. "
                "Expected one of: file_overrides_inline, inline_overrides_file." % merge_mode
            )
    return object_code_dict


def _to_scene_key(object_code: str, scale: float) -> tuple[str, str]:
    return object_code, _scale_to_str(float(scale))


def _plane_to_pose(plane_parameters: np.ndarray) -> np.ndarray:
    r3 = plane_parameters[:3]
    r2 = np.zeros_like(r3)
    r2[0], r2[1], r2[2] = (-r3[1], r3[0], 0) if r3[2] * r3[2] <= 0.5 else (-r3[2], 0, r3[0])
    r1 = np.cross(r2, r3)
    pose = np.zeros([4, 4], dtype=np.float32)
    pose[0, :3] = r1
    pose[1, :3] = r2
    pose[2, :3] = r3
    pose[2, 3] = plane_parameters[3]
    pose[3, 3] = 1
    return pose


def _plane_to_euler(plane_parameters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pose = _plane_to_pose(plane_parameters)
    translation = pose[:3, 3]
    rotation = pose[:3, :3]
    euler = R.from_matrix(rotation).as_euler("xyz", degrees=False)
    return translation, euler


def _make_robot_cfg(
    asset_path: str,
    semantic_label: str = "hand",
    visual_color: tuple[float, float, float] = (0.10, 0.45, 0.95),
) -> ArticulationCfg:
    return ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UrdfFileCfg(
            asset_path=asset_path,
            fix_base=False,
            merge_fixed_joints=True,
            self_collision=True,
            collider_type="convex_decomposition",
            collision_from_visuals=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                retain_accelerations=True,
                linear_damping=118.0,
                angular_damping=118.0,
                sleep_threshold=0.0,
                max_depenetration_velocity=1000.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.0,
                stabilization_threshold=0.0,
            ),
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                drive_type="force",
                target_type="position",
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=120.0, damping=6.0),
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=visual_color,
                roughness=0.35,
                metallic=0.05,
            ),
            semantic_tags=[("class", semantic_label)],
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.8),
            joint_pos={".*": 0.0},
        ),
        actuators={
            "l20_thumb": ImplicitActuatorCfg(
                joint_names_expr=["thumb_joint.*"],
                effort_limit_sim=800.0,
                stiffness=320.0,
                damping=18.0,
            ),
            "l20_fingers": ImplicitActuatorCfg(
                joint_names_expr=[
                    "index_finger_joint.*",
                    "middle_finger_joint.*",
                    "ring_finger_joint.*",
                    "little_finger_joint.*",
                ],
                effort_limit_sim=400.0,
                stiffness=120.0,
                damping=6.0,
            )
        },
        soft_joint_pos_limit_factor=1.0,
    )


def _make_object_cfg(
    asset_path: str,
    semantic_label: str = "object",
    visual_color: tuple[float, float, float] = (0.95, 0.42, 0.08),
) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path="/World/envs/env_.*/Object",
        spawn=sim_utils.UrdfFileCfg(
            asset_path=asset_path,
            fix_base=False,
            joint_drive=None,
            merge_fixed_joints=True,
            collider_type="convex_decomposition",
            collision_from_visuals=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=False,
                disable_gravity=False,
                enable_gyroscopic_forces=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.0,
                stabilization_threshold=0.0,
                max_depenetration_velocity=1000.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(density=500.0),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=visual_color,
                roughness=0.45,
                metallic=0.03,
            ),
            semantic_tags=[("class", semantic_label)],
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.7)),
    )


def _make_table_cfg(
    semantic_label: str = "table",
    visual_color: tuple[float, float, float] = (0.20, 0.23, 0.28),
) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path="/World/envs/env_.*/Table",
        spawn=sim_utils.CuboidCfg(
            size=(1.0, 1.0, 0.6),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(density=1000.0),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=visual_color,
                roughness=0.55,
                metallic=0.0,
            ),
            semantic_tags=[("class", semantic_label)],
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.3)),
    )


@configclass
class UniDexGraspL20EnvCfg(DirectRLEnvCfg):
    episode_length_s = 6.666666666666667
    decimation = 2
    action_space = 27
    observation_space = 266
    state_space = 0

    sim: SimulationCfg = SimulationCfg(
        dt=1 / 120,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        physx=PhysxCfg(
            solver_type=1,
            min_position_iteration_count=1,
            max_position_iteration_count=8,
            min_velocity_iteration_count=0,
            max_velocity_iteration_count=0,
            bounce_threshold_velocity=0.2,
        ),
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=64,
        env_spacing=2.0,
        replicate_physics=True,
        clone_in_fabric=True,
    )
    viewer: ViewerCfg = ViewerCfg(
        eye=(0.95, -0.85, 1.12),
        lookat=(0.00, 0.00, 0.74),
        origin_type="env",
        env_index=0,
    )

    robot_cfg: ArticulationCfg = _make_robot_cfg("")
    object_cfg: RigidObjectCfg = _make_object_cfg("")
    table_cfg: RigidObjectCfg = _make_table_cfg()

    asset_root: str = ""
    robot_urdf_path: str = ""
    object_urdf_path: str = ""
    dataset_file: str = ""
    visual_feat_path: str = ""
    object_code: str = ""
    object_scale: float = 0.1
    num_hand_dofs: int = 21
    robot_joint_names: list[str] | None = None
    object_entries: list[dict] | None = None

    observation_type: str = "full_state"
    asymmetric_observations: bool = False
    goal_cond: bool = False
    random_prior: bool = True
    reset_with_prior: bool = False
    reset_prior_root: bool = True
    reset_prior_dofs: bool = True
    reset_prior_position_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    random_time: bool = True
    repose_z: bool = True
    use_relative_control: bool = False
    use_urdf_joint_limits: bool = True
    enforce_hard_joint_limits: bool = True

    dof_speed_scale: float = 20.0
    actions_moving_average: float = 1.0
    transition_scale: float = 0.5
    orientation_scale: float = 0.1
    vel_obs_scale: float = 0.2
    force_torque_obs_scale: float = 10.0

    reset_position_noise: float = 0.0
    reset_rotation_noise: float = 0.0
    reset_dof_pos_noise: float = 0.0
    reset_dof_vel_noise: float = 0.0

    dist_reward_scale: float = 20.0
    rot_reward_scale: float = 1.0
    action_penalty_scale: float = -0.0002
    success_tolerance: float = 0.05
    reach_goal_bonus: float = 250.0
    fall_dist: float = 0.4
    fall_penalty: float = 0.0
    rot_eps: float = 0.1
    max_consecutive_successes: int = 0
    av_factor: float = 0.01
    terminate_on_success: bool = True
    early_terminate_on_drop: bool = False
    early_terminate_on_far: bool = False
    drop_height_threshold: float = 0.56
    hand_far_threshold: float = 0.85
    early_terminate_warmup_steps: int = 40
    success_lift_margin: float = 0.03
    success_eval_warmup_steps: int = 20
    success_tolerance_start: float = 0.10
    success_tolerance_curriculum_steps: int = 0
    success_grasp_palm_dist: float = 0.14
    success_grasp_finger_sum_dist: float = 1.05
    goal_lift_offset_min: float = 0.20
    goal_lift_offset_max: float = 0.20
    goal_lift_curriculum_steps: int = 0

    palm_body_name: str = "base_link"
    thumb_body_name: str = "thumb4"
    index_body_name: str = "index_finger3"
    middle_body_name: str = "middle_finger3"
    ring_body_name: str = "ring_finger3"
    little_body_name: str = "little_finger3"
    strict_l20_asset: bool = True
    expected_l20_dofs: int = 21
    visualize_goal: bool = True
    max_cached_variants: int = 32
    max_scene_variants: int = 64
    preload_variant_priors: bool = True
    allow_missing_objects: bool = True
    hand_visual_color: tuple[float, float, float] = (0.10, 0.45, 0.95)
    object_visual_color: tuple[float, float, float] = (0.95, 0.42, 0.08)
    table_visual_color: tuple[float, float, float] = (0.20, 0.23, 0.28)
    vision_enabled: bool = False
    vision_backend: str = "rtx"
    vision_obs_start: int = 300
    vision_state_left_end: int = 191
    vision_state_right_start: int = 207
    vision_state_right_end: int = 236
    vision_num_downsample: int = 1024
    vision_num_each_point: int = 6
    vision_num_hand_points: int = 512
    vision_num_presample: int = 65536
    vision_camera_width: int = 256
    vision_camera_height: int = 256
    vision_camera_eye: tuple[tuple[float, float, float], ...] = (
        (0.0, 0.0, 0.55),
        (0.5, 0.0, 0.05),
        (-0.5, 0.0, 0.05),
        (0.0, 0.5, 0.05),
        (0.0, -0.5, 0.05),
    )
    vision_camera_lookat: tuple[tuple[float, float, float], ...] = (
        (0.01, 0.0, 0.05),
        (0.0, 0.0, 0.05),
        (0.0, 0.0, 0.05),
        (0.0, 0.0, 0.05),
        (0.0, 0.0, 0.05),
    )
    vision_bar_x_n: float = -1.0
    vision_bar_x_p: float = 1.0
    vision_bar_y_n: float = -1.0
    vision_bar_y_p: float = 1.0
    vision_bar_z_n: float = 0.61
    vision_bar_z_p: float = 1.3
    vision_depth_bar: float = 1.2
    vision_hand_color: tuple[float, float, float] = (0.50, 0.50, 0.50)
    vision_object_color: tuple[float, float, float] = (1.00, 0.20, 0.20)


def build_unidexgrasp_l20_env_cfg(
    legacy_cfg: dict,
    num_envs: int,
    device: str,
    seed: int,
    use_fabric: bool | None,
) -> UniDexGraspL20EnvCfg:
    env_cfg = UniDexGraspL20EnvCfg()

    env_params = legacy_cfg["env"]
    asset_root = _resolve_path(env_params["asset"]["assetRoot"])
    asset_file_name = env_params["asset"]["assetFileName"]
    robot_urdf_path = osp.join(asset_root, asset_file_name)
    joint_names = _parse_urdf_joint_names(robot_urdf_path)
    num_hand_dofs = len(joint_names)

    if env_cfg.strict_l20_asset:
        if "l20" not in asset_file_name.lower() and "l20" not in osp.basename(robot_urdf_path).lower():
            raise ValueError(
                "UniDexGrasp-L20-State-Direct-v0 expects the same L20 URDF as Isaac Gym, "
                f"but got assetFileName={asset_file_name}"
            )
        if num_hand_dofs != env_cfg.expected_l20_dofs:
            raise ValueError(
                f"L20 DOF mismatch: expected {env_cfg.expected_l20_dofs}, got {num_hand_dofs} from {robot_urdf_path}"
            )
        missing_joint_names = sorted(set(L20_EXPECTED_JOINT_NAMES) - set(joint_names))
        extra_joint_names = sorted(set(joint_names) - set(L20_EXPECTED_JOINT_NAMES))
        if missing_joint_names or extra_joint_names:
            raise ValueError(
                "L20 joint name mismatch from %s. Missing=%s extra=%s"
                % (robot_urdf_path, missing_joint_names, extra_joint_names)
            )

    object_code_dict = _load_object_code_dict(env_params)
    if not object_code_dict:
        raise ValueError("shadow_hand_grasp.yaml does not define env.object_code_dict")
    allow_missing_objects = bool(env_params.get("allow_missing_objects", env_cfg.allow_missing_objects))
    object_entries: list[dict] = []
    skipped_entries = 0
    for object_code, scales in object_code_dict.items():
        for scale in scales:
            object_scale = float(scale)
            scale_str = _scale_to_str(object_scale)
            object_urdf_path = osp.join(asset_root, "meshdatav3_scaled", object_code, "coacd", f"coacd_{scale_str}.urdf")
            dataset_dir = osp.join(asset_root, "datasetv4.1", object_code)
            visual_feat_path = osp.join(asset_root, "meshdatav3_pc_feat", object_code, f"pc_feat_{scale_str}.npy")
            if not osp.exists(object_urdf_path):
                if allow_missing_objects:
                    skipped_entries += 1
                    continue
                raise FileNotFoundError(f"UniDexGrasp object URDF not found: {object_urdf_path}")
            if not osp.isdir(dataset_dir):
                if allow_missing_objects:
                    skipped_entries += 1
                    continue
                raise FileNotFoundError(f"UniDexGrasp dataset directory not found: {dataset_dir}")
            object_entries.append(
                {
                    "object_code": object_code,
                    "object_scale": object_scale,
                    "scale_str": scale_str,
                    "object_urdf_path": object_urdf_path,
                    "dataset_dir": dataset_dir,
                    "visual_feat_path": visual_feat_path,
                }
            )
    if not object_entries:
        raise ValueError("No valid UniDexGrasp object entries were resolved from env.object_code_dict")
    scene_object_code_dict = env_params.get("scene_object_code_dict")
    if isinstance(scene_object_code_dict, dict) and len(scene_object_code_dict) > 0:
        allowed_keys: set[tuple[str, str]] = set()
        for object_code, scales in scene_object_code_dict.items():
            if not isinstance(scales, (list, tuple)):
                scales = [scales]
            for scale in scales:
                allowed_keys.add(_to_scene_key(str(object_code), float(scale)))
        filtered_entries = [
            entry for entry in object_entries if (entry["object_code"], entry["scale_str"]) in allowed_keys
        ]
        if len(filtered_entries) == 0:
            raise ValueError("scene_object_code_dict is set but none of its entries are available in resolved assets")
        object_entries = filtered_entries
        print(
            "[UniDexGrasp IsaacSim] Applied scene_object_code_dict, remaining entries=%d."
            % len(object_entries),
            flush=True,
        )
    scene_object_prefixes = env_params.get("scene_object_prefixes")
    if isinstance(scene_object_prefixes, (list, tuple)) and len(scene_object_prefixes) > 0:
        prefixes = tuple(str(prefix) for prefix in scene_object_prefixes if str(prefix))
        filtered_entries = [entry for entry in object_entries if entry["object_code"].startswith(prefixes)]
        if len(filtered_entries) > 0:
            object_entries = filtered_entries
            print(
                "[UniDexGrasp IsaacSim] Applied scene_object_prefixes=%s, remaining entries=%d."
                % (list(prefixes), len(object_entries)),
                flush=True,
            )
    total_valid_entries = len(object_entries)
    max_scene_variants = int(env_params.get("max_scene_variants", env_cfg.max_scene_variants))
    if max_scene_variants > 0 and len(object_entries) > max_scene_variants:
        rng = np.random.default_rng(seed if seed >= 0 else 0)
        selected_indices = rng.choice(len(object_entries), size=max_scene_variants, replace=False)
        object_entries = [object_entries[idx] for idx in selected_indices.tolist()]
        print(
            "[UniDexGrasp IsaacSim] Selected %d scene variants from %d total entries for this run."
            % (len(object_entries), total_valid_entries),
            flush=True,
        )
    if skipped_entries > 0:
        print(
            f"[UniDexGrasp IsaacSim] Skipped {skipped_entries} missing object entries; using {len(object_entries)} valid entries.",
            flush=True,
        )

    first_entry = object_entries[0]

    obs_dim = 3 * num_hand_dofs + 65 + 6 + 24 + 16 + 28 + 64

    env_cfg.seed = seed
    env_cfg.sim.device = device
    env_cfg.scene.num_envs = num_envs
    env_cfg.scene.replicate_physics = num_envs > 1
    env_cfg.scene.clone_in_fabric = bool(use_fabric) if use_fabric is not None else (num_envs > 1)
    if num_envs > 1:
        grid_cols = int(np.ceil(np.sqrt(float(num_envs))))
        grid_rows = int(np.ceil(float(num_envs) / float(grid_cols)))
        span_x = max(1.0, float(grid_rows - 1) * float(env_cfg.scene.env_spacing))
        span_y = max(1.0, float(grid_cols - 1) * float(env_cfg.scene.env_spacing))
        span_max = max(span_x, span_y)
        env_cfg.viewer.origin_type = "world"
        env_cfg.viewer.env_index = 0
        env_cfg.viewer.eye = (
            0.95 * span_max + 2.5,
            -(0.95 * span_max + 2.5),
            max(4.5, 0.65 * span_max + 2.2),
        )
        env_cfg.viewer.lookat = (0.0, 0.0, 0.74)
    else:
        env_cfg.viewer.origin_type = "env"
        env_cfg.viewer.env_index = 0
        env_cfg.viewer.eye = (0.95, -0.85, 1.12)
        env_cfg.viewer.lookat = (0.00, 0.00, 0.74)
    env_cfg.asset_root = asset_root
    env_cfg.robot_urdf_path = robot_urdf_path
    env_cfg.object_urdf_path = first_entry["object_urdf_path"]
    env_cfg.dataset_file = osp.join(first_entry["dataset_dir"], "00000.npz")
    env_cfg.visual_feat_path = first_entry["visual_feat_path"]
    env_cfg.object_code = first_entry["object_code"]
    env_cfg.object_scale = float(first_entry["object_scale"])
    env_cfg.object_entries = object_entries
    env_cfg.num_hand_dofs = num_hand_dofs
    env_cfg.robot_joint_names = joint_names
    env_cfg.observation_space = obs_dim
    env_cfg.state_space = obs_dim if env_params.get("asymmetric_observations", False) else 0
    env_cfg.action_space = num_hand_dofs + 6
    env_cfg.observation_type = env_params.get("observationType", "full_state")
    env_cfg.asymmetric_observations = bool(env_params.get("asymmetric_observations", False))
    env_cfg.goal_cond = bool(env_params.get("goal_cond", False))
    env_cfg.random_prior = bool(env_params.get("random_prior", True))
    env_cfg.reset_with_prior = bool(env_params.get("reset_with_prior", env_params.get("resetWithPrior", False)))
    env_cfg.reset_prior_root = bool(env_params.get("reset_prior_root", env_params.get("resetPriorRoot", True)))
    env_cfg.reset_prior_dofs = bool(env_params.get("reset_prior_dofs", env_params.get("resetPriorDofs", True)))
    reset_prior_position_offset = env_params.get(
        "reset_prior_position_offset",
        env_params.get("resetPriorPositionOffset", env_cfg.reset_prior_position_offset),
    )
    if len(reset_prior_position_offset) != 3:
        raise ValueError("reset_prior_position_offset/resetPriorPositionOffset must contain exactly 3 values")
    env_cfg.reset_prior_position_offset = tuple(float(v) for v in reset_prior_position_offset)
    env_cfg.random_time = bool(env_params.get("random_time", True))
    env_cfg.repose_z = bool(env_params.get("repose_z", True))
    env_cfg.use_relative_control = bool(env_params.get("useRelativeControl", False))
    env_cfg.use_urdf_joint_limits = bool(env_params.get("use_urdf_joint_limits", True))
    env_cfg.enforce_hard_joint_limits = bool(env_params.get("enforce_hard_joint_limits", True))
    env_cfg.dof_speed_scale = float(env_params.get("dofSpeedScale", 20.0))
    env_cfg.actions_moving_average = float(env_params.get("actionsMovingAverage", 1.0))
    env_cfg.transition_scale = float(env_params.get("transition_scale", 0.5))
    env_cfg.orientation_scale = float(env_params.get("orientation_scale", 0.1))
    env_cfg.reset_position_noise = float(env_params.get("resetPositionNoise", 0.0))
    env_cfg.reset_rotation_noise = float(env_params.get("resetRotationNoise", 0.0))
    env_cfg.reset_dof_pos_noise = float(env_params.get("resetDofPosRandomInterval", 0.0))
    env_cfg.reset_dof_vel_noise = float(env_params.get("resetDofVelRandomInterval", 0.0))
    env_cfg.dist_reward_scale = float(env_params.get("distRewardScale", 20.0))
    env_cfg.rot_reward_scale = float(env_params.get("rotRewardScale", 1.0))
    env_cfg.action_penalty_scale = float(env_params.get("actionPenaltyScale", -0.0002))
    env_cfg.success_tolerance = float(env_params.get("successTolerance", 0.05))
    env_cfg.reach_goal_bonus = float(env_params.get("reachGoalBonus", 250.0))
    env_cfg.fall_dist = float(env_params.get("fallDistance", 0.4))
    env_cfg.fall_penalty = float(env_params.get("fallPenalty", 0.0))
    env_cfg.rot_eps = float(env_params.get("rotEps", 0.1))
    env_cfg.max_consecutive_successes = int(env_params.get("maxConsecutiveSuccesses", 0))
    env_cfg.av_factor = float(env_params.get("averFactor", 0.01))
    env_cfg.terminate_on_success = bool(env_params.get("terminateOnSuccess", True))
    env_cfg.early_terminate_on_drop = bool(env_params.get("early_terminate_on_drop", False))
    env_cfg.early_terminate_on_far = bool(env_params.get("early_terminate_on_far", False))
    env_cfg.drop_height_threshold = float(env_params.get("dropHeightThreshold", 0.56))
    env_cfg.hand_far_threshold = float(env_params.get("handFarThreshold", 0.85))
    env_cfg.early_terminate_warmup_steps = int(env_params.get("earlyTerminateWarmupSteps", 40))
    env_cfg.success_lift_margin = float(env_params.get("successLiftMargin", env_cfg.success_lift_margin))
    env_cfg.success_eval_warmup_steps = int(env_params.get("successEvalWarmupSteps", env_cfg.success_eval_warmup_steps))
    env_cfg.success_tolerance_start = float(env_params.get("successToleranceStart", env_cfg.success_tolerance))
    env_cfg.success_tolerance_curriculum_steps = int(
        env_params.get("successToleranceCurriculumSteps", env_cfg.success_tolerance_curriculum_steps)
    )
    env_cfg.success_grasp_palm_dist = float(
        env_params.get("successGraspPalmDist", env_cfg.success_grasp_palm_dist)
    )
    env_cfg.success_grasp_finger_sum_dist = float(
        env_params.get("successGraspFingerSumDist", env_cfg.success_grasp_finger_sum_dist)
    )
    env_cfg.goal_lift_offset_min = float(env_params.get("goalLiftOffsetMin", env_cfg.goal_lift_offset_min))
    env_cfg.goal_lift_offset_max = float(env_params.get("goalLiftOffsetMax", env_cfg.goal_lift_offset_max))
    env_cfg.goal_lift_curriculum_steps = int(
        env_params.get("goalLiftCurriculumSteps", env_cfg.goal_lift_curriculum_steps)
    )
    env_cfg.episode_length_s = float(env_params["episodeLength"]) * env_cfg.sim.dt * env_cfg.decimation

    vision_params = env_params.get("vision")
    if isinstance(vision_params, dict):
        pointcloud_cfg = vision_params.get("pointclouds", {})
        camera_cfg = vision_params.get("camera", {})
        color_cfg = vision_params.get("color", {})
        bar_cfg = vision_params.get("bar", {})
        env_cfg.vision_enabled = True
        env_cfg.vision_backend = str(vision_params.get("backend", env_cfg.vision_backend)).strip().lower()
        env_cfg.vision_num_downsample = int(pointcloud_cfg.get("numDownsample", env_cfg.vision_num_downsample))
        env_cfg.vision_num_each_point = int(pointcloud_cfg.get("numEachPoint", env_cfg.vision_num_each_point))
        env_cfg.vision_num_presample = int(pointcloud_cfg.get("numPresample", env_cfg.vision_num_presample))
        env_cfg.vision_num_hand_points = int(pointcloud_cfg.get("numHandPoints", env_cfg.vision_num_downsample // 2))
        env_cfg.vision_camera_width = int(camera_cfg.get("width", env_cfg.vision_camera_width))
        env_cfg.vision_camera_height = int(camera_cfg.get("height", env_cfg.vision_camera_height))
        env_cfg.vision_camera_eye = tuple(tuple(float(v) for v in eye) for eye in camera_cfg.get("eye", env_cfg.vision_camera_eye))
        env_cfg.vision_camera_lookat = tuple(
            tuple(float(v) for v in lookat) for lookat in camera_cfg.get("lookat", env_cfg.vision_camera_lookat)
        )
        if len(env_cfg.vision_camera_eye) != len(env_cfg.vision_camera_lookat):
            raise ValueError(
                f"Vision camera eye/lookat mismatch: {len(env_cfg.vision_camera_eye)} vs {len(env_cfg.vision_camera_lookat)}"
            )
        env_cfg.vision_bar_x_n = float(bar_cfg.get("x_n", env_cfg.vision_bar_x_n))
        env_cfg.vision_bar_x_p = float(bar_cfg.get("x_p", env_cfg.vision_bar_x_p))
        env_cfg.vision_bar_y_n = float(bar_cfg.get("y_n", env_cfg.vision_bar_y_n))
        env_cfg.vision_bar_y_p = float(bar_cfg.get("y_p", env_cfg.vision_bar_y_p))
        env_cfg.vision_bar_z_n = float(bar_cfg.get("z_n", env_cfg.vision_bar_z_n))
        env_cfg.vision_bar_z_p = float(bar_cfg.get("z_p", env_cfg.vision_bar_z_p))
        env_cfg.vision_depth_bar = float(bar_cfg.get("depth", env_cfg.vision_depth_bar))
        env_cfg.vision_hand_color = tuple(float(v) for v in color_cfg.get("hand", env_cfg.vision_hand_color))
        env_cfg.vision_object_color = tuple(float(v) for v in color_cfg.get("object", env_cfg.vision_object_color))
        env_cfg.observation_space = (
            env_cfg.vision_obs_start
            + env_cfg.vision_num_downsample * env_cfg.vision_num_each_point
            + env_cfg.vision_num_downsample * 2
        )
        env_cfg.state_space = env_cfg.observation_space if env_cfg.asymmetric_observations else 0

    env_cfg.vision_backend = str(env_cfg.vision_backend).strip().lower()
    if env_cfg.vision_backend not in {"rtx", "proxy"}:
        raise ValueError(f"Unsupported vision backend in config: {env_cfg.vision_backend}")

    env_cfg.robot_cfg = _make_robot_cfg(robot_urdf_path, visual_color=env_cfg.hand_visual_color)
    env_cfg.object_cfg = _make_object_cfg(first_entry["object_urdf_path"], visual_color=env_cfg.object_visual_color)
    env_cfg.table_cfg = _make_table_cfg(visual_color=env_cfg.table_visual_color)
    return env_cfg


class UniDexGraspL20Env(DirectRLEnv):
    cfg: UniDexGraspL20EnvCfg

    def __init__(self, cfg: UniDexGraspL20EnvCfg, render_mode: str | None = None, **kwargs):
        self._torch_device = torch.device(cfg.sim.device)
        self._default_goal_local_pos = torch.tensor([0.0, 0.0, 0.9], dtype=torch.float32, device=self._torch_device)
        self._default_object_local_pos = torch.tensor([0.0, 0.0, 0.7], dtype=torch.float32, device=self._torch_device)
        self._default_hand_local_pos = torch.tensor([0.0, 0.0, 0.8], dtype=torch.float32, device=self._torch_device)
        self._palm_offset = torch.tensor([0.0, -0.02, 0.08], dtype=torch.float32, device=self._torch_device)
        self._finger_offset = torch.tensor([0.0, 0.0, 0.02], dtype=torch.float32, device=self._torch_device)
        self._goal_rot_identity = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=self._torch_device)
        super().__init__(cfg, render_mode, **kwargs)
        self.object_entries = list(self.cfg.object_entries or [])
        self.num_object_variants = len(self.object_entries)
        if self.num_object_variants == 0:
            raise RuntimeError("UniDexGraspL20Env requires at least one object variant in cfg.object_entries")
        self.max_cached_variants = max(1, int(self.cfg.max_cached_variants))
        self.env_ids_long = torch.arange(self.num_envs, dtype=torch.long, device=self.device)

        self.num_hand_dofs = self.hand.num_joints
        if self.num_hand_dofs != self.cfg.num_hand_dofs:
            raise RuntimeError(
                f"L20 joint count mismatch: cfg expects {self.cfg.num_hand_dofs}, Isaac Sim reported {self.num_hand_dofs}"
            )

        self.all_joint_ids = list(range(self.num_hand_dofs))
        self.hand_dof_lower_limits = self.hand.data.soft_joint_pos_limits[:, :, 0].to(self.device)
        self.hand_dof_upper_limits = self.hand.data.soft_joint_pos_limits[:, :, 1].to(self.device)
        self.hand_joint_names = self._resolve_hand_joint_names()
        self._validate_hand_joint_mapping()
        self._apply_urdf_joint_limits_if_enabled()
        self._single_hand_dof_lower_limits = self.hand_dof_lower_limits[0]
        self._single_hand_dof_upper_limits = self.hand_dof_upper_limits[0]
        self._joint_limit_violation_warned = False

        self.palm_body_id = self.hand.find_bodies(self.cfg.palm_body_name)[0][0]
        self.thumb_body_id = self.hand.find_bodies(self.cfg.thumb_body_name)[0][0]
        self.index_body_id = self.hand.find_bodies(self.cfg.index_body_name)[0][0]
        self.middle_body_id = self.hand.find_bodies(self.cfg.middle_body_name)[0][0]
        self.ring_body_id = self.hand.find_bodies(self.cfg.ring_body_name)[0][0]
        self.little_body_id = self.hand.find_bodies(self.cfg.little_body_name)[0][0]
        self.fingertip_body_ids = [
            self.thumb_body_id,
            self.index_body_id,
            self.middle_body_id,
            self.ring_body_id,
            self.little_body_id,
        ]
        self.num_fingertips = len(self.fingertip_body_ids)

        self.prev_targets = torch.zeros((self.num_envs, self.num_hand_dofs), dtype=torch.float32, device=self.device)
        self.cur_targets = torch.zeros_like(self.prev_targets)
        self.actions = torch.zeros((self.num_envs, self.cfg.action_space), dtype=torch.float32, device=self.device)
        self.target_qpos = torch.zeros_like(self.prev_targets)
        self.target_hand_pos = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self.target_hand_rot = torch.zeros((self.num_envs, 4), dtype=torch.float32, device=self.device)
        self.object_init_euler_xy = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
        self.object_init_z = torch.zeros((self.num_envs, 1), dtype=torch.float32, device=self.device)
        self.visual_feat_buf = torch.zeros((self.num_envs, 64), dtype=torch.float32, device=self.device)
        self.active_object_ids = torch.zeros((self.num_envs,), dtype=torch.long, device=self.device)
        self.active_object_codes = [""] * self.num_envs

        self.goal_pos = self._default_goal_local_pos.repeat(self.num_envs, 1)
        self.goal_rot = self._goal_rot_identity.repeat(self.num_envs, 1)
        self.goal_markers = None
        if self.cfg.visualize_goal and render_mode is not None:
            self.goal_markers = VisualizationMarkers(
                VisualizationMarkersCfg(
                    prim_path="/Visuals/unidexgrasp_goal",
                    markers={
                        "goal": sim_utils.SphereCfg(
                            radius=0.005,
                            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.4, 0.3, 1.0)),
                        )
                    },
                )
            )
        self.reset_goal_buf = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.successes = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.current_successes = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.consecutive_successes = torch.zeros(1, dtype=torch.float32, device=self.device)
        self.z_theta = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._random_time_pending = self.cfg.random_time
        self.prev_goal_dist = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.prev_object_height = torch.full((self.num_envs,), 0.70, dtype=torch.float32, device=self.device)
        self._curriculum_env_steps = 0.0

        self._external_forces = torch.zeros((self.num_envs, 1, 3), dtype=torch.float32, device=self.device)
        self._external_torques = torch.zeros((self.num_envs, 1, 3), dtype=torch.float32, device=self.device)
        self._init_vision_runtime()
        self._configure_vision_cameras()
        self._load_prior_and_feature_data()
        if self.cfg.preload_variant_priors:
            self._preload_variant_priors()
        self._compute_intermediate_values()
        self._update_goal_markers()

    def _resolve_hand_joint_names(self) -> list[str]:
        joint_names = getattr(self.hand, "joint_names", None)
        if joint_names is None:
            data = getattr(self.hand, "data", None)
            joint_names = getattr(data, "joint_names", None) if data is not None else None
        if joint_names is None:
            joint_names = self.cfg.robot_joint_names
            print(
                "[UniDexGrasp IsaacSim] Articulation joint_names unavailable; falling back to URDF joint order.",
                flush=True,
            )
        if joint_names is None:
            raise RuntimeError("Unable to resolve L20 joint names from Isaac Sim or URDF config")

        resolved_names = [str(name) for name in joint_names]
        if len(resolved_names) != self.num_hand_dofs:
            raise RuntimeError(
                f"L20 joint name count mismatch: got {len(resolved_names)}, expected {self.num_hand_dofs}"
            )
        if len(set(resolved_names)) != len(resolved_names):
            raise RuntimeError(f"L20 joint names contain duplicates: {resolved_names}")
        return resolved_names

    def _validate_hand_joint_mapping(self):
        missing_mappings = sorted(set(self.hand_joint_names) - set(SHADOW_QPOS_TO_L20_JOINTS))
        if missing_mappings:
            raise RuntimeError(
                "No ShadowHand qpos mapping is defined for L20 joints: %s" % missing_mappings
            )

        cfg_joint_names = list(self.cfg.robot_joint_names or [])
        if cfg_joint_names and self.hand_joint_names != cfg_joint_names:
            print(
                "[UniDexGrasp IsaacSim] Isaac joint order differs from URDF order; using Isaac order for actions/obs/qpos.",
                flush=True,
            )
            print(f"[UniDexGrasp IsaacSim] URDF joint order: {cfg_joint_names}", flush=True)
        print(f"[UniDexGrasp IsaacSim] Isaac joint order: {self.hand_joint_names}", flush=True)
        qpos_mapping = [
            f"{joint}<={source}" if scale == 1.0 else f"{joint}<={scale:g}*{source}"
            for joint, (source, scale) in ((name, SHADOW_QPOS_TO_L20_JOINTS[name]) for name in self.hand_joint_names)
        ]
        print(f"[UniDexGrasp IsaacSim] Shadow qpos mapping: {qpos_mapping}", flush=True)

    def _apply_urdf_joint_limits_if_enabled(self):
        if not self.cfg.use_urdf_joint_limits:
            return

        urdf_limits = _parse_urdf_joint_limits(self.cfg.robot_urdf_path)
        missing_limits = sorted(set(self.hand_joint_names) - set(urdf_limits))
        if missing_limits:
            raise RuntimeError(f"URDF joint limits missing for Isaac joints: {missing_limits}")

        lower = torch.tensor(
            [urdf_limits[joint_name][0] for joint_name in self.hand_joint_names],
            dtype=torch.float32,
            device=self.device,
        )
        upper = torch.tensor(
            [urdf_limits[joint_name][1] for joint_name in self.hand_joint_names],
            dtype=torch.float32,
            device=self.device,
        )
        isaac_lower = self.hand_dof_lower_limits[0].detach().clone()
        isaac_upper = self.hand_dof_upper_limits[0].detach().clone()
        self.hand_dof_lower_limits = lower.view(1, -1).repeat(self.num_envs, 1)
        self.hand_dof_upper_limits = upper.view(1, -1).repeat(self.num_envs, 1)

        print("[UniDexGrasp IsaacSim] Using URDF hard joint limits in Isaac joint order:", flush=True)
        for joint_name, lo, hi, isaac_lo, isaac_hi in zip(
            self.hand_joint_names,
            lower.detach().cpu().tolist(),
            upper.detach().cpu().tolist(),
            isaac_lower.detach().cpu().tolist(),
            isaac_upper.detach().cpu().tolist(),
        ):
            changed = abs(lo - isaac_lo) > 1.0e-4 or abs(hi - isaac_hi) > 1.0e-4
            marker = " override" if changed else ""
            print(
                f"[UniDexGrasp IsaacSim]   {joint_name}: [{lo:.4f}, {hi:.4f}]"
                f" isaac_soft=[{isaac_lo:.4f}, {isaac_hi:.4f}]{marker}",
                flush=True,
            )

    def _enforce_joint_position_limits(self):
        if not self.cfg.enforce_hard_joint_limits:
            return
        if not hasattr(self, "hand_dof_pos") or not hasattr(self, "hand_dof_vel"):
            return

        eps = 1.0e-4
        below = self.hand_dof_pos < (self.hand_dof_lower_limits - eps)
        above = self.hand_dof_pos > (self.hand_dof_upper_limits + eps)
        violation_mask = below | above
        if not torch.any(violation_mask):
            return

        lower_violation = torch.clamp(self.hand_dof_lower_limits - self.hand_dof_pos, min=0.0)
        upper_violation = torch.clamp(self.hand_dof_pos - self.hand_dof_upper_limits, min=0.0)
        max_violation = torch.max(lower_violation + upper_violation).item()
        clamped_pos = saturate(self.hand_dof_pos, self.hand_dof_lower_limits, self.hand_dof_upper_limits)
        clamped_vel = torch.where(violation_mask, torch.zeros_like(self.hand_dof_vel), self.hand_dof_vel)
        clamped_targets = saturate(self.cur_targets, self.hand_dof_lower_limits, self.hand_dof_upper_limits)

        self.hand.write_joint_state_to_sim(clamped_pos, clamped_vel)
        self.hand.set_joint_position_target(clamped_targets)
        self.hand_dof_pos = clamped_pos
        self.hand_dof_vel = clamped_vel
        self.cur_targets[:] = clamped_targets
        self.prev_targets[:] = saturate(self.prev_targets, self.hand_dof_lower_limits, self.hand_dof_upper_limits)

        if not self._joint_limit_violation_warned:
            print(
                "[UniDexGrasp IsaacSim] Joint state exceeded hard limits; clamped positions and zeroed violating velocities. "
                f"max_violation={max_violation:.6f}",
                flush=True,
            )
            self._joint_limit_violation_warned = True

    def _qpos_dict_to_l20_target(
        self,
        qpos_dict: dict,
        dataset_file: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qpos_keys = set(qpos_dict.keys())
        wrist_keys = set(SHADOW_WRIST_ROT_KEYS + SHADOW_WRIST_POS_KEYS)
        direct_l20_keys = set(self.hand_joint_names)
        shadow_hand_keys = {source for source, _ in SHADOW_QPOS_TO_L20_JOINTS.values()}

        missing_wrist_keys = sorted(wrist_keys - qpos_keys)
        if missing_wrist_keys:
            raise ValueError(f"{dataset_file} missing wrist qpos keys: {missing_wrist_keys}")

        if direct_l20_keys.issubset(qpos_keys):
            target_values = [float(qpos_dict[joint_name]) for joint_name in self.hand_joint_names]
        else:
            missing_shadow_keys = sorted(shadow_hand_keys - qpos_keys)
            if missing_shadow_keys:
                raise ValueError(f"{dataset_file} missing ShadowHand qpos keys: {missing_shadow_keys}")
            target_values = []
            for joint_name in self.hand_joint_names:
                source_key, scale = SHADOW_QPOS_TO_L20_JOINTS[joint_name]
                target_values.append(float(qpos_dict[source_key]) * float(scale))

        target_qpos = torch.tensor(target_values, dtype=torch.float32, device=self.device)
        target_qpos = torch.max(
            torch.min(target_qpos, self._single_hand_dof_upper_limits),
            self._single_hand_dof_lower_limits,
        )
        target_hand_rot_xyz = torch.tensor(
            [float(qpos_dict[key]) for key in SHADOW_WRIST_ROT_KEYS],
            dtype=torch.float32,
            device=self.device,
        )
        target_hand_pos = torch.tensor(
            [float(qpos_dict[key]) for key in SHADOW_WRIST_POS_KEYS],
            dtype=torch.float32,
            device=self.device,
        )
        return target_qpos, target_hand_rot_xyz, target_hand_pos

    def _setup_scene(self):
        self.hand = Articulation(self.cfg.robot_cfg)
        self.object_assets: list[RigidObject] = []
        for object_id, entry in enumerate(self.cfg.object_entries or []):
            object_asset = RigidObject(
                _make_object_cfg(
                    entry["object_urdf_path"],
                    visual_color=self.cfg.object_visual_color,
                ).replace(
                    prim_path=f"/World/envs/env_.*/Object_{object_id}"
                )
            )
            self.object_assets.append(object_asset)
        self.table = RigidObject(self.cfg.table_cfg)
        self._vision_cameras: list[TiledCamera] = []
        if self.cfg.vision_enabled and str(self.cfg.vision_backend).strip().lower() == "rtx":
            if len(self.cfg.vision_camera_eye) == 0:
                raise ValueError("vision_enabled=True but no cameras configured in vision_camera_eye")
            for cam_id, _ in enumerate(self.cfg.vision_camera_eye):
                cam_cfg = TiledCameraCfg(
                    prim_path=f"/World/envs/env_.*/VisionCamera_{cam_id}",
                    offset=TiledCameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="world"),
                    data_types=["rgb", "distance_to_image_plane", "semantic_segmentation"],
                    colorize_semantic_segmentation=False,
                    semantic_filter="*:*",
                    spawn=sim_utils.PinholeCameraCfg(
                        focal_length=12.0,
                        focus_distance=400.0,
                        horizontal_aperture=24.0,
                        clipping_range=(0.01, max(2.0, float(self.cfg.vision_depth_bar) + 0.5)),
                    ),
                    width=int(self.cfg.vision_camera_width),
                    height=int(self.cfg.vision_camera_height),
                    update_latest_camera_pose=False,
                )
                self._vision_cameras.append(TiledCamera(cam_cfg))

        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())
        self.scene.clone_environments(copy_from_source=False)
        self.scene.articulations["robot"] = self.hand
        for object_id, object_asset in enumerate(self.object_assets):
            self.scene.rigid_objects[f"object_{object_id}"] = object_asset
        self.scene.rigid_objects["table"] = self.table
        for cam_id, camera in enumerate(self._vision_cameras):
            self.scene.sensors[f"vision_camera_{cam_id}"] = camera
        if self.object_assets:
            self.object = self.object_assets[0]

        dome_light_cfg = sim_utils.DomeLightCfg(intensity=3200.0, color=(0.98, 0.98, 0.98))
        dome_light_cfg.func("/World/DomeLight", dome_light_cfg)
        key_light_cfg = sim_utils.SphereLightCfg(
            intensity=36000.0,
            radius=0.3,
            color=(1.0, 0.97, 0.92),
            treat_as_point=False,
        )
        key_light_cfg.func("/World/KeyLight", key_light_cfg, translation=(1.0, -0.8, 1.8))
        fill_light_cfg = sim_utils.SphereLightCfg(
            intensity=12000.0,
            radius=0.28,
            color=(0.90, 0.95, 1.0),
            treat_as_point=False,
        )
        fill_light_cfg.func("/World/FillLight", fill_light_cfg, translation=(-0.7, 0.9, 1.5))

    def _load_prior_and_feature_data(self):
        self.variant_dataset_files: list[list[str]] = []
        self.variant_visual_features: list[torch.Tensor] = []
        self.variant_prior_cache: dict[int, dict[str, torch.Tensor]] = {}
        self.variant_cache_order: list[int] = []
        for entry in self.object_entries:
            dataset_files = sorted(
                osp.join(entry["dataset_dir"], name)
                for name in os.listdir(entry["dataset_dir"])
                if name.endswith(".npz")
            )
            if not dataset_files:
                raise RuntimeError(f"No prior files found under {entry['dataset_dir']}")

            feature = np.load(entry["visual_feat_path"]).astype(np.float32) if osp.exists(entry["visual_feat_path"]) else np.zeros(64)
            feature_t = torch.tensor(feature, dtype=torch.float32, device=self.device).view(-1)
            if feature_t.numel() != 64:
                raise RuntimeError(
                    f"Expected 64-dim visual feature, got {feature_t.numel()} from {entry['visual_feat_path']}"
                )
            self.variant_dataset_files.append(dataset_files)
            self.variant_visual_features.append(feature_t)

    def _preload_variant_priors(self):
        print(f"[UniDexGraspEnv] preloading priors for {self.num_object_variants} variants", flush=True)
        for variant_id in range(self.num_object_variants):
            self._get_variant_prior_data(variant_id)
        print("[UniDexGraspEnv] preload complete", flush=True)

    def _get_variant_prior_data(self, variant_id: int) -> dict[str, torch.Tensor]:
        cached = self.variant_prior_cache.get(variant_id)
        if cached is not None:
            if variant_id in self.variant_cache_order:
                self.variant_cache_order.remove(variant_id)
            self.variant_cache_order.append(variant_id)
            return cached

        dataset_files = self.variant_dataset_files[variant_id]
        target_qpos_list: list[torch.Tensor] = []
        target_hand_pos_list: list[torch.Tensor] = []
        target_hand_rot_list: list[torch.Tensor] = []
        object_euler_xy_list: list[torch.Tensor] = []
        object_init_z_list: list[torch.Tensor] = []
        object_scale = float(self.object_entries[variant_id]["object_scale"])
        skipped_scale_count = 0

        for dataset_file in dataset_files:
            sample = np.load(dataset_file, allow_pickle=True)
            sample_scale = _read_npz_scale(sample)
            if sample_scale is not None and not _sample_scale_matches_object_scale(sample_scale, object_scale):
                skipped_scale_count += 1
                continue

            if "arr_0" in sample.files and "arr_2" in sample.files:
                qpos_dict = sample["arr_0"].item()
                plane = sample["arr_2"]
            elif "qpos" in sample.files and "plane" in sample.files:
                qpos_dict = sample["qpos"].item()
                plane = sample["plane"]
            else:
                continue
            target_qpos, target_hand_rot_xyz, target_hand_pos = self._qpos_dict_to_l20_target(
                qpos_dict,
                dataset_file,
            )

            translation, euler = _plane_to_euler(plane)
            object_euler_xy = torch.tensor([euler[0], euler[1]], dtype=torch.float32, device=self.device)
            object_init_z = torch.tensor([translation[2]], dtype=torch.float32, device=self.device)
            if object_init_z.item() > 0.05:
                continue

            target_hand_rot = quat_from_euler_xyz(
                target_hand_rot_xyz[0:1],
                target_hand_rot_xyz[1:2],
                target_hand_rot_xyz[2:3],
            )[0]

            target_qpos_list.append(target_qpos)
            target_hand_pos_list.append(target_hand_pos)
            target_hand_rot_list.append(target_hand_rot)
            object_euler_xy_list.append(object_euler_xy)
            object_init_z_list.append(object_init_z)

        if not target_qpos_list:
            raise RuntimeError(
                "No valid grasp priors were loaded from %s for object_scale=%s. "
                "Skipped %d files by scale; .npz scale may be either direct scale like 0.06 "
                "or inverse scale like 16.6667."
                % (self.object_entries[variant_id]["dataset_dir"], object_scale, skipped_scale_count)
            )

        if skipped_scale_count > 0:
            print(
                "[UniDexGraspEnv] loaded %d priors for %s scale=%s, skipped %d priors with mismatched scale"
                % (
                    len(target_qpos_list),
                    self.object_entries[variant_id]["object_code"],
                    object_scale,
                    skipped_scale_count,
                ),
                flush=True,
            )

        prior_data = {
            "target_qpos": torch.stack(target_qpos_list, dim=0),
            "target_hand_pos": torch.stack(target_hand_pos_list, dim=0),
            "target_hand_rot": torch.stack(target_hand_rot_list, dim=0),
            "object_euler_xy": torch.stack(object_euler_xy_list, dim=0),
            "object_init_z": torch.stack(object_init_z_list, dim=0),
            "visual_feat": self.variant_visual_features[variant_id],
        }
        self.variant_prior_cache[variant_id] = prior_data
        if variant_id in self.variant_cache_order:
            self.variant_cache_order.remove(variant_id)
        self.variant_cache_order.append(variant_id)

        while len(self.variant_cache_order) > self.max_cached_variants:
            evict_variant_id = self.variant_cache_order.pop(0)
            if evict_variant_id != variant_id:
                self.variant_prior_cache.pop(evict_variant_id, None)

        return prior_data

    def _sample_variant_assignment(self, env_ids: torch.Tensor) -> torch.Tensor:
        if self.num_object_variants == 1:
            return torch.zeros((len(env_ids),), dtype=torch.long, device=self.device)
        return torch.randint(0, self.num_object_variants, (len(env_ids),), device=self.device)

    def _apply_variant_prior(self, env_ids: torch.Tensor, variant_ids: torch.Tensor):
        for env_id, variant_id in zip(env_ids.tolist(), variant_ids.tolist()):
            prior_data = self._get_variant_prior_data(variant_id)
            if self.cfg.random_prior:
                prior_idx = torch.randint(0, prior_data["target_qpos"].shape[0], (1,), device=self.device).item()
            else:
                prior_idx = 0

            self.target_qpos[env_id] = prior_data["target_qpos"][prior_idx]
            self.target_hand_pos[env_id] = prior_data["target_hand_pos"][prior_idx]
            self.target_hand_rot[env_id] = prior_data["target_hand_rot"][prior_idx]
            self.object_init_euler_xy[env_id] = prior_data["object_euler_xy"][prior_idx]
            self.object_init_z[env_id] = prior_data["object_init_z"][prior_idx]
            self.visual_feat_buf[env_id] = prior_data["visual_feat"]
            self.active_object_ids[env_id] = variant_id
            self.active_object_codes[env_id] = self.object_entries[variant_id]["object_code"]

    def _write_object_states(self, env_ids: torch.Tensor, variant_ids: torch.Tensor, object_rot: torch.Tensor):
        zeros_root_vel = torch.zeros((len(env_ids), 6), dtype=torch.float32, device=self.device)
        far_pos = torch.tensor([0.0, 0.0, -5.0], dtype=torch.float32, device=self.device)

        for object_id, object_asset in enumerate(self.object_assets):
            object_pose = torch.zeros((len(env_ids), 7), dtype=torch.float32, device=self.device)
            object_pose[:, 0:3] = far_pos + self.scene.env_origins[env_ids]
            object_pose[:, 3] = 1.0

            active_mask = variant_ids == object_id
            if active_mask.any():
                active_env_ids = active_mask.nonzero(as_tuple=False).squeeze(-1)
                object_pose[active_env_ids, 0:3] = self._default_object_local_pos + self.scene.env_origins[env_ids[active_env_ids]]
                object_pose[active_env_ids, 3:7] = object_rot[active_env_ids]

            object_asset.write_root_pose_to_sim(object_pose, env_ids=env_ids)
            object_asset.write_root_velocity_to_sim(zeros_root_vel, env_ids=env_ids)

    def _pre_physics_step(self, actions: torch.Tensor):
        self._curriculum_env_steps += float(self.num_envs)
        self.actions = actions.clone()
        self._get_pose_quat()
        self.actions[:, 0:3] = self._pose_vec(self.actions[:, 0:3])
        self.actions[:, 3:6] = self._pose_vec(self.actions[:, 3:6])

    def _current_goal_lift_offset(self) -> float:
        lift_min = float(self.cfg.goal_lift_offset_min)
        lift_max = float(self.cfg.goal_lift_offset_max)
        steps = int(self.cfg.goal_lift_curriculum_steps)
        if steps <= 0 or lift_max <= lift_min:
            return lift_max
        progress = min(1.0, self._curriculum_env_steps / float(steps))
        return lift_min + (lift_max - lift_min) * progress

    def _current_success_tolerance(self) -> float:
        tol_start = float(self.cfg.success_tolerance_start)
        tol_end = float(self.cfg.success_tolerance)
        steps = int(self.cfg.success_tolerance_curriculum_steps)
        if steps <= 0 or abs(tol_end - tol_start) <= 1.0e-6:
            return tol_end
        progress = min(1.0, self._curriculum_env_steps / float(steps))
        return tol_start + (tol_end - tol_start) * progress

    def _update_goal_markers(self):
        if self.goal_markers is None:
            return
        self.goal_markers.visualize(self.goal_pos + self.scene.env_origins, self.goal_rot)

    def _apply_action(self):
        joint_actions = self.actions[:, 6:]
        if self.cfg.use_relative_control:
            targets = self.prev_targets + self.cfg.dof_speed_scale * self.physics_dt * joint_actions
            self.cur_targets = saturate(targets, self.hand_dof_lower_limits, self.hand_dof_upper_limits)
        else:
            targets = unscale_transform(joint_actions, self.hand_dof_lower_limits, self.hand_dof_upper_limits)
            self.cur_targets = self.cfg.actions_moving_average * targets + (
                1.0 - self.cfg.actions_moving_average
            ) * self.prev_targets
            self.cur_targets = saturate(self.cur_targets, self.hand_dof_lower_limits, self.hand_dof_upper_limits)

        self.prev_targets[:] = self.cur_targets
        self.hand.set_joint_position_target(self.cur_targets)

        self._external_forces[:, 0, :] = self.actions[:, 0:3] * self.physics_dt * self.cfg.transition_scale * 100000.0
        self._external_torques[:, 0, :] = self.actions[:, 3:6] * self.physics_dt * self.cfg.orientation_scale * 1000.0
        self.hand.set_external_force_and_torque(
            self._external_forces,
            self._external_torques,
            body_ids=[self.palm_body_id],
            is_global=True,
        )

    def _get_observations(self) -> dict[str, torch.Tensor]:
        self._compute_intermediate_values()
        state_obs = self._compute_full_state()
        if self.cfg.vision_enabled:
            obs = self._compute_vision_observation(state_obs)
        else:
            obs = state_obs
        observations = {"policy": obs}
        if self.cfg.asymmetric_observations:
            observations["critic"] = obs.clone()
        return observations

    def _get_rewards(self) -> torch.Tensor:
        success_tolerance = float(self._current_success_tolerance())
        reward, goal_dist, hand_obj_dist, object_height, goal_progress = compute_unidexgrasp_reward(
            object_init_z=self.object_init_z,
            delta_qpos=self.delta_qpos,
            delta_target_hand_pos=self.delta_target_hand_pos,
            delta_target_hand_rot=self.delta_target_hand_rot,
            object_pos=self.object_pos,
            object_handle_pos=self.object_handle_pos,
            object_rot=self.object_rot,
            target_pos=self.goal_pos,
            target_rot=self.goal_rot,
            right_hand_pos=self.right_hand_pos,
            right_hand_ff_pos=self.right_hand_ff_pos,
            right_hand_mf_pos=self.right_hand_mf_pos,
            right_hand_rf_pos=self.right_hand_rf_pos,
            right_hand_lf_pos=self.right_hand_lf_pos,
            right_hand_th_pos=self.right_hand_th_pos,
            actions=self.actions,
            goal_cond=self.cfg.goal_cond,
            prev_goal_dist=self.prev_goal_dist,
            prev_object_height=self.prev_object_height,
            success_tolerance=success_tolerance,
            success_lift_margin=float(self.cfg.success_lift_margin),
        )
        self.prev_goal_dist.copy_(goal_dist.detach())
        self.prev_object_height.copy_(object_height.detach())
        finger_dist = (
            torch.norm(self.object_handle_pos - self.right_hand_ff_pos, p=2, dim=-1)
            + torch.norm(self.object_handle_pos - self.right_hand_mf_pos, p=2, dim=-1)
            + torch.norm(self.object_handle_pos - self.right_hand_rf_pos, p=2, dim=-1)
            + torch.norm(self.object_handle_pos - self.right_hand_lf_pos, p=2, dim=-1)
            + torch.norm(self.object_handle_pos - self.right_hand_th_pos, p=2, dim=-1)
        )
        grasp_proxy = ((hand_obj_dist <= 0.16) & (finger_dist <= 1.0)).to(torch.float32)
        grasp_ready = (hand_obj_dist <= float(self.cfg.success_grasp_palm_dist)) & (
            finger_dist <= float(self.cfg.success_grasp_finger_sum_dist)
        )

        success_lift = object_height >= (self.object_init_z[:, 0] + 0.603 + float(self.cfg.success_lift_margin))
        success_eval_warmup = self.episode_length_buf >= int(self.cfg.success_eval_warmup_steps)
        success_mask = (goal_dist <= success_tolerance) & success_lift & success_eval_warmup & grasp_ready
        self.successes = torch.where(success_mask, torch.ones_like(self.successes), self.successes)
        resets = self.episode_length_buf >= self.max_episode_length - 1
        num_resets = resets.sum()
        finished_cons_successes = torch.sum(self.successes * resets.float())
        self.current_successes = torch.where(resets, self.successes, self.current_successes)
        self.consecutive_successes = torch.where(
            num_resets > 0,
            self.cfg.av_factor * finished_cons_successes / num_resets
            + (1.0 - self.cfg.av_factor) * self.consecutive_successes,
            self.consecutive_successes,
        )

        self.extras["log"] = {
            "consecutive_successes": self.consecutive_successes.mean(),
            "mean_goal_dist": goal_dist.mean(),
            "success_rate": success_mask.float().mean(),
            "mean_hand_obj_dist": hand_obj_dist.mean(),
            "mean_finger_obj_dist_sum": finger_dist.mean(),
            "grasp_proxy_rate": grasp_proxy.mean(),
            "mean_object_height": object_height.mean(),
            "mean_goal_progress": goal_progress.mean(),
            "goal_lift_offset": torch.tensor(self._current_goal_lift_offset(), dtype=torch.float32, device=self.device),
            "success_tolerance": torch.tensor(success_tolerance, dtype=torch.float32, device=self.device),
            "success_lift_rate": success_lift.float().mean(),
            "success_grasp_ready_rate": grasp_ready.float().mean(),
        }
        self.extras["successes"] = self.successes
        self.extras["current_successes"] = self.current_successes
        self.extras["consecutive_successes"] = self.consecutive_successes
        return reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._compute_intermediate_values()
        success_tolerance = float(self._current_success_tolerance())
        goal_dist = torch.norm(self.goal_pos - self.object_pos, p=2, dim=-1)
        finger_dist = (
            torch.norm(self.object_handle_pos - self.right_hand_ff_pos, p=2, dim=-1)
            + torch.norm(self.object_handle_pos - self.right_hand_mf_pos, p=2, dim=-1)
            + torch.norm(self.object_handle_pos - self.right_hand_rf_pos, p=2, dim=-1)
            + torch.norm(self.object_handle_pos - self.right_hand_lf_pos, p=2, dim=-1)
            + torch.norm(self.object_handle_pos - self.right_hand_th_pos, p=2, dim=-1)
        )
        grasp_ready = (torch.norm(self.object_handle_pos - self.right_hand_pos, p=2, dim=-1) <= float(self.cfg.success_grasp_palm_dist)) & (
            finger_dist <= float(self.cfg.success_grasp_finger_sum_dist)
        )
        success_lift = self.object_pos[:, 2] >= (self.object_init_z[:, 0] + 0.603 + float(self.cfg.success_lift_margin))
        success_eval_warmup = self.episode_length_buf >= int(self.cfg.success_eval_warmup_steps)
        success = (goal_dist <= success_tolerance) & success_lift & success_eval_warmup & grasp_ready
        warmup_done = self.episode_length_buf >= int(self.cfg.early_terminate_warmup_steps)
        object_dropped = self.object_pos[:, 2] < float(self.cfg.drop_height_threshold)
        hand_too_far = torch.norm(self.object_handle_pos - self.right_hand_pos, p=2, dim=-1) > float(
            self.cfg.hand_far_threshold
        )
        terminated = torch.zeros_like(success)
        if self.cfg.terminate_on_success:
            terminated |= success
        if self.cfg.early_terminate_on_drop:
            terminated |= warmup_done & object_dropped
        if self.cfg.early_terminate_on_far:
            terminated |= warmup_done & hand_too_far
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.hand._ALL_INDICES
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        super()._reset_idx(env_ids)

        num_resets = int(env_ids.numel())
        if num_resets == 0:
            return

        zeros_joint = torch.zeros((num_resets, self.num_hand_dofs), dtype=torch.float32, device=self.device)
        zeros_root_vel = torch.zeros((num_resets, 6), dtype=torch.float32, device=self.device)
        zeros_actions = torch.zeros((num_resets, self.cfg.action_space), dtype=torch.float32, device=self.device)
        reset_joint_pos = zeros_joint.clone()
        reset_joint_vel = zeros_joint.clone()

        variant_ids = self._sample_variant_assignment(env_ids)
        self._apply_variant_prior(env_ids, variant_ids)

        theta = _sample_uniform(-torch.pi, torch.pi, (num_resets,), self.device)
        new_object_rot = quat_from_euler_xyz(
            self.object_init_euler_xy[env_ids, 0],
            self.object_init_euler_xy[env_ids, 1],
            theta,
        )
        prior_rot_z = euler_xyz_from_quat(quat_mul(new_object_rot, self.target_hand_rot[env_ids]))[2]
        self.z_theta[env_ids] = prior_rot_z
        hand_rot = quat_from_euler_xyz(
            torch.full((num_resets,), 1.57, dtype=torch.float32, device=self.device),
            torch.zeros(num_resets, dtype=torch.float32, device=self.device),
            prior_rot_z,
        )
        hand_local_pos = self._default_hand_local_pos.repeat(num_resets, 1)

        if self.cfg.reset_with_prior:
            if self.cfg.reset_prior_root:
                hand_rot = quat_mul(new_object_rot, self.target_hand_rot[env_ids])
                if self.cfg.reset_rotation_noise > 0.0:
                    rot_noise = _sample_uniform(
                        -self.cfg.reset_rotation_noise,
                        self.cfg.reset_rotation_noise,
                        (num_resets, 3),
                        self.device,
                    )
                    hand_rot = quat_mul(
                        quat_from_euler_xyz(rot_noise[:, 0], rot_noise[:, 1], rot_noise[:, 2]),
                        hand_rot,
                    )
                prior_offset = torch.tensor(
                    self.cfg.reset_prior_position_offset,
                    dtype=torch.float32,
                    device=self.device,
                ).view(1, 3)
                desired_palm_pos = (
                    self._default_object_local_pos.view(1, 3)
                    + quat_apply(new_object_rot, self.target_hand_pos[env_ids])
                    + prior_offset
                )
                if self.cfg.reset_position_noise > 0.0:
                    desired_palm_pos += _sample_uniform(
                        -self.cfg.reset_position_noise,
                        self.cfg.reset_position_noise,
                        (num_resets, 3),
                        self.device,
                    )
                hand_local_pos = desired_palm_pos - quat_apply(
                    hand_rot,
                    self._palm_offset.repeat(num_resets, 1),
                )
            if self.cfg.reset_prior_dofs:
                reset_joint_pos = self.target_qpos[env_ids].clone()
                if self.cfg.reset_dof_pos_noise > 0.0:
                    reset_joint_pos += _sample_uniform(
                        -self.cfg.reset_dof_pos_noise,
                        self.cfg.reset_dof_pos_noise,
                        (num_resets, self.num_hand_dofs),
                        self.device,
                    )
                reset_joint_pos = saturate(
                    reset_joint_pos,
                    self.hand_dof_lower_limits[env_ids],
                    self.hand_dof_upper_limits[env_ids],
                )
                if self.cfg.reset_dof_vel_noise > 0.0:
                    reset_joint_vel = _sample_uniform(
                        -self.cfg.reset_dof_vel_noise,
                        self.cfg.reset_dof_vel_noise,
                        (num_resets, self.num_hand_dofs),
                        self.device,
                    )

        hand_pose = torch.zeros((num_resets, 7), dtype=torch.float32, device=self.device)
        hand_pose[:, 0:3] = hand_local_pos + self.scene.env_origins[env_ids]
        hand_pose[:, 3:7] = hand_rot

        table_pose = torch.zeros((num_resets, 7), dtype=torch.float32, device=self.device)
        table_pose[:, 0:3] = torch.tensor([0.0, 0.0, 0.3], dtype=torch.float32, device=self.device) + self.scene.env_origins[env_ids]
        table_pose[:, 3] = 1.0

        self.hand.write_root_pose_to_sim(hand_pose, env_ids=env_ids)
        self.hand.write_root_velocity_to_sim(zeros_root_vel, env_ids=env_ids)
        self.hand.write_joint_state_to_sim(reset_joint_pos, reset_joint_vel, env_ids=env_ids)
        self.hand.set_joint_position_target(reset_joint_pos, env_ids=env_ids)
        self._write_object_states(env_ids, variant_ids, new_object_rot)

        self.table.write_root_pose_to_sim(table_pose, env_ids=env_ids)
        self.table.write_root_velocity_to_sim(zeros_root_vel, env_ids=env_ids)

        self.actions[env_ids] = zeros_actions
        self.prev_targets[env_ids] = reset_joint_pos
        self.cur_targets[env_ids] = reset_joint_pos
        self.reset_goal_buf[env_ids] = False
        self.successes[env_ids] = 0.0
        self.current_successes[env_ids] = 0.0
        goal_lift_offset = self._current_goal_lift_offset()
        self.goal_pos[env_ids, 0:2] = 0.0
        self.goal_pos[env_ids, 2] = self._default_object_local_pos[2] + goal_lift_offset
        self.goal_rot[env_ids] = self._goal_rot_identity
        self._update_goal_markers()

        if self._random_time_pending:
            self.episode_length_buf[env_ids] = torch.randint(
                0, self.max_episode_length, (num_resets,), device=self.device
            )
            self._random_time_pending = False

        self._compute_intermediate_values()
        current_goal_dist = torch.norm(self.goal_pos[env_ids] - self.object_pos[env_ids], p=2, dim=-1)
        self.prev_goal_dist[env_ids] = current_goal_dist
        self.prev_object_height[env_ids] = self.object_pos[env_ids, 2]

    def _compute_intermediate_values(self):
        env_origins = self.scene.env_origins

        self.hand_dof_pos = self.hand.data.joint_pos
        self.hand_dof_vel = self.hand.data.joint_vel
        self._enforce_joint_position_limits()
        self.hand_root_pos = self.hand.data.root_pos_w - env_origins
        self.hand_root_rot = self.hand.data.root_quat_w

        object_pos_all = torch.stack([asset.data.root_pos_w - env_origins for asset in self.object_assets], dim=0)
        object_rot_all = torch.stack([asset.data.root_quat_w for asset in self.object_assets], dim=0)
        object_linvel_all = torch.stack([asset.data.root_lin_vel_w for asset in self.object_assets], dim=0)
        object_angvel_all = torch.stack([asset.data.root_ang_vel_w for asset in self.object_assets], dim=0)

        self.object_pos = object_pos_all[self.active_object_ids, self.env_ids_long]
        self.object_rot = object_rot_all[self.active_object_ids, self.env_ids_long]
        self.object_linvel = object_linvel_all[self.active_object_ids, self.env_ids_long]
        self.object_angvel = object_angvel_all[self.active_object_ids, self.env_ids_long]
        self.object_handle_pos = self.object_pos
        self.object_back_pos = self.object_pos + quat_apply(
            self.object_rot,
            torch.tensor([0.04, 0.0, 0.0], dtype=torch.float32, device=self.device).repeat(self.num_envs, 1),
        )

        palm_pos = self.hand.data.body_pos_w[:, self.palm_body_id] - env_origins
        palm_rot = self.hand.data.body_quat_w[:, self.palm_body_id]
        self.right_hand_rot = palm_rot
        self.right_hand_pos = palm_pos + quat_apply(palm_rot, self._palm_offset.repeat(self.num_envs, 1))

        self.right_hand_ff_pos = self._body_pos_with_offset(self.index_body_id)
        self.right_hand_mf_pos = self._body_pos_with_offset(self.middle_body_id)
        self.right_hand_rf_pos = self._body_pos_with_offset(self.ring_body_id)
        self.right_hand_lf_pos = self._body_pos_with_offset(self.little_body_id)
        self.right_hand_th_pos = self._body_pos_with_offset(self.thumb_body_id)

        fingertip_pos = self.hand.data.body_pos_w[:, self.fingertip_body_ids] - env_origins.unsqueeze(1)
        fingertip_rot = self.hand.data.body_quat_w[:, self.fingertip_body_ids]
        fingertip_linvel = self.hand.data.body_lin_vel_w[:, self.fingertip_body_ids]
        fingertip_angvel = self.hand.data.body_ang_vel_w[:, self.fingertip_body_ids]
        self.fingertip_state = torch.cat((fingertip_pos, fingertip_rot, fingertip_linvel, fingertip_angvel), dim=-1)

        self.delta_target_hand_pos = self._world_to_object_vec(self.right_hand_pos) - self.target_hand_pos
        self.rel_hand_rot = self._world_to_object_quat(self.right_hand_rot)
        self.delta_target_hand_rot = quat_mul(self.rel_hand_rot, quat_conjugate(self.target_hand_rot))
        self.delta_qpos = self.hand_dof_pos - self.target_qpos

    def _body_pos_with_offset(self, body_id: int) -> torch.Tensor:
        body_pos = self.hand.data.body_pos_w[:, body_id] - self.scene.env_origins
        body_rot = self.hand.data.body_quat_w[:, body_id]
        return body_pos + quat_apply(body_rot, self._finger_offset.repeat(self.num_envs, 1))

    def _compute_full_state(self) -> torch.Tensor:
        self._get_unpose_quat()

        obs = torch.zeros((self.num_envs, self.cfg.observation_space), dtype=torch.float32, device=self.device)
        num_ft_states = 13 * self.num_fingertips
        dof_obs_end = 3 * self.num_hand_dofs

        obs[:, 0 : self.num_hand_dofs] = scale_transform(
            self.hand_dof_pos, self.hand_dof_lower_limits, self.hand_dof_upper_limits
        )
        obs[:, self.num_hand_dofs : 2 * self.num_hand_dofs] = self.cfg.vel_obs_scale * self.hand_dof_vel
        obs[:, 2 * self.num_hand_dofs : dof_obs_end] = self.cfg.force_torque_obs_scale

        fingertip_obs = self.fingertip_state.reshape(self.num_envs, num_ft_states).clone()
        for i in range(self.num_fingertips):
            start = i * 13
            fingertip_obs[:, start : start + 13] = self._unpose_state(fingertip_obs[:, start : start + 13])
        obs[:, dof_obs_end : dof_obs_end + num_ft_states] = fingertip_obs

        hand_pose_start = dof_obs_end + num_ft_states
        obs[:, hand_pose_start : hand_pose_start + 3] = self._unpose_point(self.right_hand_pos)
        roll, pitch, yaw = euler_xyz_from_quat(self._unpose_quat(self.hand_root_rot))
        obs[:, hand_pose_start + 3] = roll
        obs[:, hand_pose_start + 4] = pitch
        obs[:, hand_pose_start + 5] = yaw

        action_obs_start = hand_pose_start + 6
        action_obs = self.actions[:, :24].clone()
        action_obs[:, 0:3] = self._unpose_vec(action_obs[:, 0:3])
        action_obs[:, 3:6] = self._unpose_vec(action_obs[:, 3:6])
        obs[:, action_obs_start : action_obs_start + 24] = action_obs

        object_obs_start = action_obs_start + 24
        obs[:, object_obs_start : object_obs_start + 3] = self._unpose_point(self.object_pos)
        obs[:, object_obs_start + 3 : object_obs_start + 7] = self._unpose_quat(self.object_rot)
        obs[:, object_obs_start + 7 : object_obs_start + 10] = self._unpose_vec(self.object_linvel)
        obs[:, object_obs_start + 10 : object_obs_start + 13] = self.cfg.vel_obs_scale * self._unpose_vec(
            self.object_angvel
        )
        obs[:, object_obs_start + 13 : object_obs_start + 16] = self._unpose_vec(self.goal_pos - self.object_pos)

        hand_goal_start = object_obs_start + 16
        obs[:, hand_goal_start : hand_goal_start + 3] = self.delta_target_hand_pos
        obs[:, hand_goal_start + 3 : hand_goal_start + 7] = self.delta_target_hand_rot
        obs[:, hand_goal_start + 7 : hand_goal_start + 7 + self.num_hand_dofs] = self.delta_qpos

        visual_feat_start = hand_goal_start + 7 + self.num_hand_dofs
        obs[:, visual_feat_start : visual_feat_start + 64] = 0.1 * self.visual_feat_buf
        return obs

    def _init_vision_runtime(self):
        self._vision_hand_template = None
        self._vision_object_template = None
        self._vision_hand_rgb = None
        self._vision_object_rgb = None
        self._vision_semantic_ids: dict[str, set[int]] = {"hand": set(), "object": set()}
        self._vision_table_center = torch.tensor([0.0, 0.0, 0.6], dtype=torch.float32, device=self.device)
        self._vision_backend = str(self.cfg.vision_backend).strip().lower()
        if self._vision_backend not in {"rtx", "proxy"}:
            raise ValueError(f"Unsupported vision backend: {self.cfg.vision_backend}. Expected one of ['rtx', 'proxy'].")
        if not self.cfg.vision_enabled:
            return
        if self.cfg.vision_num_each_point != 6:
            raise ValueError(
                f"UniDexGrasp IsaacSim vision mode currently supports 6D points only, got {self.cfg.vision_num_each_point}"
            )
        num_points = int(self.cfg.vision_num_downsample)
        num_hand = int(min(max(self.cfg.vision_num_hand_points, 1), num_points - 1))
        num_object = num_points - num_hand
        self.cfg.vision_num_hand_points = num_hand
        self._vision_num_object_points = num_object

        rng = torch.Generator()
        rng.manual_seed(7)
        hand_template = torch.randn((num_hand, 3), dtype=torch.float32, generator=rng)
        object_template = torch.randn((num_object, 3), dtype=torch.float32, generator=rng)
        hand_template = 0.012 * hand_template / torch.clamp(torch.norm(hand_template, dim=1, keepdim=True), min=1e-6)
        object_template = 0.018 * object_template / torch.clamp(torch.norm(object_template, dim=1, keepdim=True), min=1e-6)
        self._vision_hand_template = hand_template.to(self.device)
        self._vision_object_template = object_template.to(self.device)

        self._vision_hand_rgb = torch.tensor(self.cfg.vision_hand_color, dtype=torch.float32, device=self.device)
        self._vision_object_rgb = torch.tensor(self.cfg.vision_object_color, dtype=torch.float32, device=self.device)

    def _configure_vision_cameras(self):
        if not self.cfg.vision_enabled or self._vision_backend != "rtx":
            return
        if len(self._vision_cameras) != len(self.cfg.vision_camera_eye):
            raise RuntimeError(
                f"Vision camera count mismatch: scene has {len(self._vision_cameras)} cameras, cfg has {len(self.cfg.vision_camera_eye)}"
            )
        env_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        for cam_id, camera in enumerate(self._vision_cameras):
            eye_local = torch.tensor(self.cfg.vision_camera_eye[cam_id], dtype=torch.float32, device=self.device)
            lookat_local = torch.tensor(self.cfg.vision_camera_lookat[cam_id], dtype=torch.float32, device=self.device)
            eyes = self.scene.env_origins + self._vision_table_center + eye_local
            targets = self.scene.env_origins + self._vision_table_center + lookat_local
            camera.set_world_poses_from_view(eyes, targets, env_ids=env_ids)
            camera.reset(env_ids)

    def _value_contains_label(self, value: Any, label: str) -> bool:
        if isinstance(value, str):
            return label in value.lower()
        if isinstance(value, dict):
            for key, nested in value.items():
                if self._value_contains_label(key, label) or self._value_contains_label(nested, label):
                    return True
            return False
        if isinstance(value, (list, tuple, set)):
            return any(self._value_contains_label(v, label) for v in value)
        return False

    def _extract_ids_from_info(self, info: Any, label: str) -> set[int]:
        ids: set[int] = set()

        def _walk(node: Any):
            if isinstance(node, dict):
                for key, value in node.items():
                    key_str = str(key)
                    if key_str.lstrip("-").isdigit() and self._value_contains_label(value, label):
                        ids.add(int(key_str))
                    _walk(value)
            elif isinstance(node, (list, tuple)):
                for item in node:
                    _walk(item)

        _walk(info)
        return ids

    def _update_segmentation_id_cache(self, camera: TiledCamera):
        info = camera.data.info
        semantic_info = info.get("semantic_segmentation", {}) if isinstance(info, dict) else {}

        if not self._vision_semantic_ids["hand"]:
            self._vision_semantic_ids["hand"] |= self._extract_ids_from_info(semantic_info, "hand")
            self._vision_semantic_ids["hand"] |= self._extract_ids_from_info(semantic_info, "robot")
        if not self._vision_semantic_ids["object"]:
            self._vision_semantic_ids["object"] |= self._extract_ids_from_info(semantic_info, "object")

    def _sample_points(self, points: torch.Tensor, sample_num: int) -> torch.Tensor:
        if points.shape[1] == 0:
            raise ValueError("Cannot sample from an empty point cloud.")
        target_num = int(sample_num)
        if target_num <= 0:
            raise ValueError(f"sample_num must be positive, got {sample_num}")

        sample_num_eff = min(target_num, points.shape[1])
        sample_mode = os.environ.get("DEXGRASP_ISAACSIM_POINT_SAMPLE", "random").lower()
        if sample_mode == "fps" and pointnet2_utils is not None:
            idx = pointnet2_utils.furthest_point_sample(points[:, :, :3].contiguous(), sample_num_eff).long()
        else:
            idx = torch.randint(0, points.shape[1], (points.shape[0], sample_num_eff), device=points.device, dtype=torch.long)
        idx = idx.unsqueeze(-1).repeat(1, 1, points.shape[-1])
        sampled = torch.gather(points, dim=1, index=idx)
        if sample_num_eff < target_num:
            pad = sampled[:, -1:, :].repeat(1, target_num - sample_num_eff, 1)
            sampled = torch.cat([sampled, pad], dim=1)
        return sampled

    def _fallback_points(self, env_id: int) -> torch.Tensor:
        hand_center = (
            self.right_hand_ff_pos[env_id]
            + self.right_hand_mf_pos[env_id]
            + self.right_hand_rf_pos[env_id]
            + self.right_hand_lf_pos[env_id]
            + self.right_hand_th_pos[env_id]
        ) / 5.0
        object_center = self.object_pos[env_id]

        hand_xyz = hand_center.view(1, 3) + self._vision_hand_template
        object_xyz = object_center.view(1, 3) + self._vision_object_template
        xyz = torch.cat([hand_xyz, object_xyz], dim=0)
        rgb = torch.cat(
            [
                self._vision_hand_rgb.view(1, 3).repeat(self.cfg.vision_num_hand_points, 1),
                self._vision_object_rgb.view(1, 3).repeat(self._vision_num_object_points, 1),
            ],
            dim=0,
        )
        sem_hand = torch.full((self.cfg.vision_num_hand_points, 1), 2.0, dtype=torch.float32, device=self.device)
        sem_obj = torch.full((self._vision_num_object_points, 1), 3.0, dtype=torch.float32, device=self.device)
        sem = torch.cat([sem_hand, sem_obj], dim=0)
        points = torch.cat([xyz, rgb, sem], dim=-1)
        presample = int(self.cfg.vision_num_presample)
        rand_idx = torch.randint(0, points.shape[0], (presample,), dtype=torch.long, device=self.device)
        return points[rand_idx]

    def _collect_pointclouds(self) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if not self._vision_cameras:
            if self.cfg.vision_enabled:
                return self._collect_proxy_pointclouds()
            points = torch.zeros(
                (self.num_envs, self.cfg.vision_num_downsample, self.cfg.vision_num_each_point),
                dtype=torch.float32,
                device=self.device,
            )
            mask_hand = torch.zeros((self.num_envs, self.cfg.vision_num_downsample), dtype=torch.float32, device=self.device)
            mask_object = torch.zeros_like(mask_hand)
            return points, {"mask_hand": mask_hand, "mask_object": mask_object}

        all_points = []
        all_valid_depth = []
        for camera in self._vision_cameras:
            self._update_segmentation_id_cache(camera)
            output = camera.data.output
            depth = output["distance_to_image_plane"][..., 0]
            rgb = output["rgb"].to(torch.float32) / 255.0
            sem = output["semantic_segmentation"][..., 0].to(torch.int32)

            points_cam = unproject_depth(depth, camera.data.intrinsic_matrices, is_ortho=True)
            points_world = transform_points(points_cam, pos=camera.data.pos_w, quat=camera.data.quat_w_ros)

            rgb_flat = rgb.permute(0, 2, 1, 3).reshape(self.num_envs, -1, 3)
            sem_flat = sem.permute(0, 2, 1).reshape(self.num_envs, -1).to(torch.float32)
            depth_flat = depth.permute(0, 2, 1).reshape(self.num_envs, -1)
            valid_depth = torch.isfinite(depth_flat) & (depth_flat > 0.0) & (depth_flat < float(self.cfg.vision_depth_bar))

            points = torch.cat([points_world, rgb_flat, sem_flat.unsqueeze(-1)], dim=-1)
            all_points.append(points)
            all_valid_depth.append(valid_depth)

        points = torch.cat(all_points, dim=1)
        valid_depth = torch.cat(all_valid_depth, dim=1)
        points[:, :, :3] -= self.scene.env_origins.view(self.num_envs, 1, 3)

        x_mask = (points[:, :, 0] > float(self.cfg.vision_bar_x_n)) & (points[:, :, 0] < float(self.cfg.vision_bar_x_p))
        y_mask = (points[:, :, 1] > float(self.cfg.vision_bar_y_n)) & (points[:, :, 1] < float(self.cfg.vision_bar_y_p))
        z_mask = (points[:, :, 2] > float(self.cfg.vision_bar_z_n)) & (points[:, :, 2] < float(self.cfg.vision_bar_z_p))
        valid = valid_depth & x_mask & y_mask & z_mask

        presample = int(self.cfg.vision_num_presample)
        presampled_points = []
        for env_id in range(self.num_envs):
            valid_ids = torch.nonzero(valid[env_id], as_tuple=False).squeeze(-1)
            if valid_ids.numel() == 0:
                presampled_points.append(self._fallback_points(env_id))
                continue
            points_all = points[env_id, valid_ids]
            random_ids = torch.randint(0, points_all.shape[0], (presample,), device=self.device, dtype=torch.long)
            presampled_points.append(points_all[random_ids])
        points_batch = torch.stack(presampled_points, dim=0)

        points_fps = self._sample_points(points_batch, int(self.cfg.vision_num_downsample))
        sem_ids = points_fps[:, :, 6].to(torch.int32)

        mask_hand = torch.zeros((self.num_envs, self.cfg.vision_num_downsample), dtype=torch.bool, device=self.device)
        mask_object = torch.zeros_like(mask_hand)
        if self._vision_semantic_ids["hand"]:
            hand_ids = torch.tensor(sorted(self._vision_semantic_ids["hand"]), dtype=torch.int32, device=self.device)
            mask_hand |= torch.isin(sem_ids, hand_ids)
        if self._vision_semantic_ids["object"]:
            object_ids = torch.tensor(sorted(self._vision_semantic_ids["object"]), dtype=torch.int32, device=self.device)
            mask_object |= torch.isin(sem_ids, object_ids)
        if not mask_hand.any() or not mask_object.any():
            hand_center = (
                self.right_hand_ff_pos
                + self.right_hand_mf_pos
                + self.right_hand_rf_pos
                + self.right_hand_lf_pos
                + self.right_hand_th_pos
            ) / 5.0
            dist_hand = torch.norm(points_fps[:, :, :3] - hand_center.unsqueeze(1), p=2, dim=-1)
            dist_obj = torch.norm(points_fps[:, :, :3] - self.object_pos.unsqueeze(1), p=2, dim=-1)
            geo_mask_hand = dist_hand <= dist_obj
            if not mask_hand.any():
                mask_hand = geo_mask_hand
            if not mask_object.any():
                mask_object = ~geo_mask_hand

        return self._format_pointcloud_observation(points_fps, mask_hand, mask_object)

    def _collect_proxy_pointclouds(self) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        presampled_points = []
        for env_id in range(self.num_envs):
            presampled_points.append(self._fallback_points(env_id))
        points_batch = torch.stack(presampled_points, dim=0)
        points_fps = self._sample_points(points_batch, int(self.cfg.vision_num_downsample))
        sem_ids = points_fps[:, :, 6].to(torch.int32)
        mask_hand = sem_ids == 2
        mask_object = sem_ids == 3
        return self._format_pointcloud_observation(points_fps, mask_hand, mask_object)

    def _format_pointcloud_observation(
        self,
        points_fps: torch.Tensor,
        mask_hand: torch.Tensor,
        mask_object: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        points_xyz = points_fps[:, :, :3]
        if self.cfg.repose_z:
            points_xyz = self._unpose_pc(points_xyz)
        points_rgb = points_fps[:, :, 3:6]
        points_out = torch.cat([points_xyz, points_rgb], dim=-1)
        others = {"mask_hand": mask_hand.to(torch.float32), "mask_object": mask_object.to(torch.float32)}
        return points_out, others

    def _unpose_pc(self, points: torch.Tensor) -> torch.Tensor:
        if self.cfg.repose_z:
            num_pts = points.shape[1]
            return quat_apply(self.unpose_z_theta_quat.view(-1, 1, 4).expand(-1, num_pts, 4), points)
        return points

    def _compute_vision_observation(self, state_obs: torch.Tensor) -> torch.Tensor:
        obs = torch.zeros((self.num_envs, self.cfg.observation_space), dtype=torch.float32, device=self.device)

        left_end = min(int(self.cfg.vision_state_left_end), state_obs.shape[1])
        obs[:, :left_end] = state_obs[:, :left_end]

        right_start = int(self.cfg.vision_state_right_start)
        obs[:, right_start : right_start + 3] = self.delta_target_hand_pos
        obs[:, right_start + 3 : right_start + 7] = self.delta_target_hand_rot
        qpos_end = min(right_start + 7 + self.num_hand_dofs, int(self.cfg.vision_state_right_end))
        obs[:, right_start + 7 : qpos_end] = self.delta_qpos[:, : qpos_end - (right_start + 7)]

        visual_start = int(self.cfg.vision_state_right_end)
        visual_end = min(visual_start + 64, int(self.cfg.vision_obs_start))
        obs[:, visual_start:visual_end] = 0.1 * self.visual_feat_buf[:, : visual_end - visual_start]
        points, others = self._collect_pointclouds()

        point_cloud_start = int(self.cfg.vision_obs_start)
        pc_flat_dim = int(self.cfg.vision_num_downsample * self.cfg.vision_num_each_point)
        obs[:, point_cloud_start : point_cloud_start + pc_flat_dim] = points.reshape(self.num_envs, pc_flat_dim)

        mask_start = point_cloud_start + pc_flat_dim
        mask_hand = others["mask_hand"]
        mask_object = others["mask_object"]
        obs[:, mask_start : mask_start + self.cfg.vision_num_downsample] = mask_hand
        obs[
            :,
            mask_start + self.cfg.vision_num_downsample : mask_start + 2 * self.cfg.vision_num_downsample,
        ] = mask_object
        return obs

    def _world_to_object_vec(self, vec: torch.Tensor) -> torch.Tensor:
        return quat_apply(quat_conjugate(self.object_rot), vec - self.object_pos)

    def _world_to_object_quat(self, quat: torch.Tensor) -> torch.Tensor:
        return quat_mul(quat_conjugate(self.object_rot), quat)

    def _get_unpose_quat(self):
        if self.cfg.repose_z:
            self.unpose_z_theta_quat = quat_from_euler_xyz(
                torch.zeros_like(self.z_theta),
                torch.zeros_like(self.z_theta),
                -self.z_theta,
            )

    def _get_pose_quat(self):
        if self.cfg.repose_z:
            self.pose_z_theta_quat = quat_from_euler_xyz(
                torch.zeros_like(self.z_theta),
                torch.zeros_like(self.z_theta),
                self.z_theta,
            )

    def _unpose_point(self, point: torch.Tensor) -> torch.Tensor:
        if self.cfg.repose_z:
            return self._unpose_vec(point)
        return point

    def _unpose_vec(self, vec: torch.Tensor) -> torch.Tensor:
        if self.cfg.repose_z:
            return quat_apply(self.unpose_z_theta_quat, vec)
        return vec

    def _unpose_quat(self, quat: torch.Tensor) -> torch.Tensor:
        if self.cfg.repose_z:
            return quat_mul(self.unpose_z_theta_quat, quat)
        return quat

    def _unpose_state(self, state: torch.Tensor) -> torch.Tensor:
        if not self.cfg.repose_z:
            return state
        unposed = state.clone()
        unposed[:, 0:3] = self._unpose_point(unposed[:, 0:3])
        unposed[:, 3:7] = self._unpose_quat(unposed[:, 3:7])
        unposed[:, 7:10] = self._unpose_vec(unposed[:, 7:10])
        unposed[:, 10:13] = self._unpose_vec(unposed[:, 10:13])
        return unposed

    def _pose_vec(self, vec: torch.Tensor) -> torch.Tensor:
        if self.cfg.repose_z:
            return quat_apply(self.pose_z_theta_quat, vec)
        return vec


def _sample_uniform(low: float | torch.Tensor, high: float | torch.Tensor, shape: tuple[int, ...], device: str) -> torch.Tensor:
    return (torch.rand(shape, device=device) * (high - low)) + low


@torch.jit.script
def compute_unidexgrasp_reward(
    object_init_z: torch.Tensor,
    delta_qpos: torch.Tensor,
    delta_target_hand_pos: torch.Tensor,
    delta_target_hand_rot: torch.Tensor,
    object_pos: torch.Tensor,
    object_handle_pos: torch.Tensor,
    object_rot: torch.Tensor,
    target_pos: torch.Tensor,
    target_rot: torch.Tensor,
    right_hand_pos: torch.Tensor,
    right_hand_ff_pos: torch.Tensor,
    right_hand_mf_pos: torch.Tensor,
    right_hand_rf_pos: torch.Tensor,
    right_hand_lf_pos: torch.Tensor,
    right_hand_th_pos: torch.Tensor,
    actions: torch.Tensor,
    goal_cond: bool,
    prev_goal_dist: torch.Tensor,
    prev_object_height: torch.Tensor,
    success_tolerance: float,
    success_lift_margin: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    goal_dist = torch.norm(target_pos - object_pos, p=2, dim=-1)
    right_hand_dist = torch.norm(object_handle_pos - right_hand_pos, p=2, dim=-1)
    right_hand_dist = torch.clamp(right_hand_dist, max=0.6)

    right_hand_finger_dist = (
        torch.norm(object_handle_pos - right_hand_ff_pos, p=2, dim=-1)
        + torch.norm(object_handle_pos - right_hand_mf_pos, p=2, dim=-1)
        + torch.norm(object_handle_pos - right_hand_rf_pos, p=2, dim=-1)
        + torch.norm(object_handle_pos - right_hand_lf_pos, p=2, dim=-1)
        + torch.norm(object_handle_pos - right_hand_th_pos, p=2, dim=-1)
    )
    right_hand_finger_dist = torch.clamp(right_hand_finger_dist, max=3.0)
    right_hand_finger_mean_dist = right_hand_finger_dist / 5.0

    delta_hand_pos_value = torch.norm(delta_target_hand_pos, p=2, dim=-1)
    delta_hand_rot_value = 2.0 * torch.asin(
        torch.clamp(torch.norm(delta_target_hand_rot[:, 1:4], p=2, dim=-1), max=1.0)
    )
    delta_qpos_value = torch.norm(delta_qpos, p=1, dim=-1)

    goal_progress = torch.clamp(prev_goal_dist - goal_dist, min=-0.05, max=0.05)
    object_height = object_pos[:, 2]
    lift_base = object_init_z[:, 0] + 0.603
    lift_height = torch.clamp(object_height - lift_base, min=0.0, max=0.35)
    lift_progress = torch.clamp(object_height - prev_object_height, min=-0.03, max=0.03)

    reach_palm = torch.exp(-8.0 * right_hand_dist)
    reach_fingers = torch.exp(-6.0 * right_hand_finger_mean_dist)
    target_hand_align = torch.exp(-3.0 * torch.clamp(delta_hand_pos_value, min=0.0, max=2.0))
    target_rot_align = torch.exp(-1.5 * torch.clamp(delta_hand_rot_value, min=0.0, max=3.14))
    target_qpos_align = torch.exp(-0.12 * torch.clamp(delta_qpos_value, min=0.0, max=40.0))

    grasp_gate = (right_hand_dist <= 0.14).to(torch.float32) * (right_hand_finger_mean_dist <= 0.24).to(torch.float32)
    if goal_cond:
        target_gate = (
            (delta_hand_pos_value <= 0.35).to(torch.float32)
            * (delta_hand_rot_value <= 1.0).to(torch.float32)
            * (delta_qpos_value <= 6.0).to(torch.float32)
        )
        grasp_gate = grasp_gate * target_gate

    grasp_contact = grasp_gate
    lift_ready = (object_height >= (lift_base + 0.025)).to(torch.float32)

    # Reduce pure "touching" reward after contact and shift incentive to lifting and goal-reaching.
    pregrasp_rew = (1.1 * reach_palm + 0.7 * reach_fingers) * (1.0 - 0.70 * grasp_contact)
    pose_rew = 0.42 * target_hand_align + 0.14 * target_rot_align + 0.12 * target_qpos_align

    lift_rew = grasp_contact * (14.0 * lift_height + 30.0 * torch.clamp(lift_progress, min=0.0, max=0.03))
    goal_attract = grasp_contact * torch.clamp(1.5 - 2.2 * goal_dist, min=-0.3, max=1.5)
    goal_shape_rew = (0.3 + 3.2 * grasp_contact + 2.4 * lift_ready) * torch.exp(-14.0 * goal_dist)
    hold_rew = lift_ready * (1.2 + 5.0 * torch.exp(-12.0 * goal_dist))
    progress_rew = (3.0 + 12.0 * grasp_contact + 10.0 * lift_ready) * goal_progress
    lifted_for_success = (object_height >= (lift_base + success_lift_margin)).to(torch.float32)
    success_bonus = ((goal_dist <= success_tolerance).to(torch.float32) * lifted_for_success) * (55.0 + 25.0 * grasp_contact)

    touch_without_lift = grasp_contact * torch.clamp((lift_base + 0.03) - object_height, min=0.0, max=0.08)
    stall_penalty = 1.4 * touch_without_lift
    goal_dist_penalty = 0.35 * goal_dist
    drop_penalty = (object_height < 0.56).to(torch.float32) * (0.45 + 0.45 * grasp_contact)

    action_penalty = 0.0008 * torch.mean(actions[:, 0:6] * actions[:, 0:6], dim=-1) + 0.0006 * torch.mean(
        actions[:, 6:] * actions[:, 6:], dim=-1
    )

    reward = (
        pregrasp_rew
        + pose_rew
        + lift_rew
        + goal_attract
        + goal_shape_rew
        + hold_rew
        + progress_rew
        + success_bonus
        - stall_penalty
        - goal_dist_penalty
        - drop_penalty
        - action_penalty
    )

    return reward, goal_dist, right_hand_dist, object_height, goal_progress
