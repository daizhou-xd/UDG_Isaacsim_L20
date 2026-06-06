import argparse
import os
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import trimesh as tm
from scipy.spatial.transform import Rotation as R

GENERATION_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = GENERATION_ROOT.parent
TESTS_ROOT = Path(__file__).resolve().parent
DATASETS_ROOT = GENERATION_ROOT / "datasets"
DEFAULT_ASSET_ROOT = PROJECT_ROOT / "assets_tiny_l20"

os.chdir(GENERATION_ROOT)
sys.path.insert(0, str(TESTS_ROOT))
sys.path.insert(0, str(DATASETS_ROOT))
sys.path.insert(0, str(GENERATION_ROOT))

SHADOW_HAND_QPOS_NAMES = [
    "robot0:FFJ3", "robot0:FFJ2", "robot0:FFJ1", "robot0:FFJ0",
    "robot0:MFJ3", "robot0:MFJ2", "robot0:MFJ1", "robot0:MFJ0",
    "robot0:RFJ3", "robot0:RFJ2", "robot0:RFJ1", "robot0:RFJ0",
    "robot0:LFJ4", "robot0:LFJ3", "robot0:LFJ2", "robot0:LFJ1", "robot0:LFJ0",
    "robot0:THJ4", "robot0:THJ3", "robot0:THJ2", "robot0:THJ1", "robot0:THJ0",
]
WRIST_ROT_KEYS = ("WRJRx", "WRJRy", "WRJRz")
WRIST_POS_KEYS = ("WRJTx", "WRJTy", "WRJTz")
SUPPORTED_OBJECT_SCALES = (0.06, 0.08, 0.10, 0.12, 0.15)
SCALE_TO_SUFFIX = {0.06: "006", 0.08: "008", 0.10: "010", 0.12: "012", 0.15: "015"}


def _load_l20_hand_builder_class():
    from l20_hand_builder import L20HandBuilder

    return L20HandBuilder


def _exchange_shadow_to_l20(shadow_qpos):
    from data_for_RL import exchange_qpos

    return exchange_qpos(shadow_qpos)


def _resolve_path(path_spec):
    path = Path(path_spec).expanduser()
    if path.is_absolute():
        return path
    return (Path.cwd() / path).resolve()


def _mesh_to_plotly(mesh, color, opacity, name):
    return go.Mesh3d(
        x=mesh.vertices[:, 0],
        y=mesh.vertices[:, 1],
        z=mesh.vertices[:, 2],
        i=mesh.faces[:, 0],
        j=mesh.faces[:, 1],
        k=mesh.faces[:, 2],
        color=color,
        opacity=opacity,
        name=name,
    )


def _pytorch3d_mesh_to_trimesh(mesh):
    return tm.Trimesh(
        vertices=mesh.verts_list()[0].detach().cpu().numpy(),
        faces=mesh.faces_list()[0].detach().cpu().numpy(),
        process=False,
    )


def _load_trimesh(mesh_path):
    loaded = tm.load(mesh_path, process=False)
    if isinstance(loaded, tm.Scene):
        meshes = [geom for geom in loaded.geometry.values()]
        if not meshes:
            raise ValueError(f"No geometry found in {mesh_path}")
        loaded = tm.util.concatenate(meshes)
    return loaded


def _scale_value_to_object_scale(scale_value):
    scale_value = float(np.asarray(scale_value).reshape(-1)[0])
    direct = min(SUPPORTED_OBJECT_SCALES, key=lambda scale: abs(scale - scale_value))
    inverse_value = 1.0 / scale_value if abs(scale_value) > 1e-8 else scale_value
    inverse = min(SUPPORTED_OBJECT_SCALES, key=lambda scale: abs(scale - inverse_value))
    if abs(direct - scale_value) <= abs(inverse - inverse_value):
        return direct
    return inverse


def _object_mesh_path(asset_root, object_code, object_scale):
    suffix = SCALE_TO_SUFFIX[object_scale]
    coacd_dir = asset_root / "meshdatav3_scaled" / object_code / "coacd"
    scaled_mesh_path = coacd_dir / f"decomposed_{suffix}.obj"
    if scaled_mesh_path.exists():
        return scaled_mesh_path
    mesh_path = coacd_dir / "decomposed.obj"
    if not mesh_path.exists():
        raise FileNotFoundError(f"Object mesh not found under {coacd_dir}")
    return mesh_path


def _list_object_codes(asset_root):
    dataset_root = asset_root / "datasetv4.1"
    object_codes = []
    for category_dir in sorted(p for p in dataset_root.iterdir() if p.is_dir()):
        for object_dir in sorted(p for p in category_dir.iterdir() if p.is_dir()):
            object_codes.append(f"{category_dir.name}/{object_dir.name}")
    return object_codes


def _load_prior(prior_path):
    sample = np.load(prior_path, allow_pickle=True)
    qpos_key = "qpos" if "qpos" in sample.files else "arr_0"
    scale_key = "scale" if "scale" in sample.files else "arr_1"
    plane_key = "plane" if "plane" in sample.files else "arr_2"
    qpos = sample[qpos_key]
    if qpos.shape == ():
        qpos = qpos.item()
    if not isinstance(qpos, dict):
        raise TypeError(f"{prior_path} qpos must be a dict, got {type(qpos)}")
    return qpos, sample[scale_key], sample[plane_key]


def _qpos_dict_to_l20(qpos_dict, l20_joint_names):
    if set(l20_joint_names).issubset(qpos_dict.keys()):
        return {name: float(qpos_dict[name]) for name in l20_joint_names}

    missing_shadow = [name for name in SHADOW_HAND_QPOS_NAMES if name not in qpos_dict]
    if missing_shadow:
        raise ValueError(f"Missing ShadowHand qpos keys: {missing_shadow}")
    shadow_qpos = np.array([float(qpos_dict[name]) for name in SHADOW_HAND_QPOS_NAMES], dtype=np.float32)
    return _exchange_shadow_to_l20(shadow_qpos)


def _make_plane_trace(plane, radius):
    normal = np.asarray(plane[:3], dtype=np.float64)
    norm = np.linalg.norm(normal)
    if norm < 1e-8:
        return None
    normal = normal / norm
    tangent_a = np.cross(normal, np.array([0.0, 0.0, 1.0]))
    if np.linalg.norm(tangent_a) < 1e-8:
        tangent_a = np.cross(normal, np.array([0.0, 1.0, 0.0]))
    tangent_a = tangent_a / np.linalg.norm(tangent_a)
    tangent_b = np.cross(normal, tangent_a)
    center = normal * float(plane[3])
    corners = np.array([
        center + radius * (-tangent_a - tangent_b),
        center + radius * (tangent_a - tangent_b),
        center + radius * (tangent_a + tangent_b),
        center + radius * (-tangent_a + tangent_b),
    ])
    return go.Mesh3d(
        x=corners[:, 0],
        y=corners[:, 1],
        z=corners[:, 2],
        i=[0, 0],
        j=[1, 2],
        k=[2, 3],
        color="lightgrey",
        opacity=0.22,
        name="prior plane",
    )


def _make_prior_figure(asset_root, object_code, prior_idx, prior_path, show_plane):
    if prior_path is None:
        prior_path = asset_root / "datasetv4.1" / object_code / f"{prior_idx:05d}.npz"
    if not prior_path.exists():
        raise FileNotFoundError(f"Prior file not found: {prior_path}")

    qpos_dict, scale_value, plane = _load_prior(prior_path)
    object_scale = _scale_value_to_object_scale(scale_value)
    object_mesh = _load_trimesh(_object_mesh_path(asset_root, object_code, object_scale))
    L20HandBuilder = _load_l20_hand_builder_class()
    l20_builder = L20HandBuilder()
    l20_qpos_dict = _qpos_dict_to_l20(qpos_dict, l20_builder.joint_names)
    l20_qpos = np.array([l20_qpos_dict[name] for name in l20_builder.joint_names], dtype=np.float32)
    wrist_translation = np.array([float(qpos_dict[key]) for key in WRIST_POS_KEYS], dtype=np.float32)
    wrist_rotation = R.from_euler("xyz", [float(qpos_dict[key]) for key in WRIST_ROT_KEYS]).as_matrix()

    hand_mesh = l20_builder.get_hand_mesh(
        rotation_mat=wrist_rotation,
        world_translation=wrist_translation,
        qpos=l20_qpos,
        without_arm=True,
    )
    hand_mesh = _pytorch3d_mesh_to_trimesh(hand_mesh)

    traces = [
        _mesh_to_plotly(object_mesh, "lightgreen", 0.42, "object mesh"),
        _mesh_to_plotly(hand_mesh, "orange", 0.9, "L20 prior hand"),
        go.Scatter3d(
            x=[wrist_translation[0]],
            y=[wrist_translation[1]],
            z=[wrist_translation[2]],
            mode="markers",
            marker=dict(size=5, color="red"),
            name="wrist root",
        ),
    ]
    if show_plane:
        plane_trace = _make_plane_trace(plane, radius=0.16)
        if plane_trace is not None:
            traces.append(plane_trace)

    fig = go.Figure(traces)
    fig.update_layout(
        title=(
            f"{object_code} prior {prior_path.stem}, "
            f"npz scale={float(np.asarray(scale_value).reshape(-1)[0]):g}, object_scale={object_scale:g}"
        ),
        scene_aspectmode="data",
        legend=dict(itemsizing="constant"),
    )
    return fig, prior_path, object_scale


def main():
    parser = argparse.ArgumentParser(description="Visualize L20 PPO prior grasps from assets_tiny_l20/datasetv4.1.")
    parser.add_argument("--asset_root", type=str, default=str(DEFAULT_ASSET_ROOT))
    parser.add_argument("--object_code", type=str, default=None, help="Example: core/jar-...")
    parser.add_argument("--object_index", type=int, default=0, help="Used when --object_code is omitted.")
    parser.add_argument("--prior_idx", type=int, default=0)
    parser.add_argument("--prior_path", type=str, default=None, help="Optional explicit .npz path.")
    parser.add_argument("--list", action="store_true", help="List available tiny objects and prior counts.")
    parser.add_argument("--show_plane", action="store_true")
    parser.add_argument("--output_html", type=str, default=None)
    parser.add_argument("--show", action="store_true", help="Open the Plotly figure in the default browser.")
    args = parser.parse_args()

    asset_root = _resolve_path(args.asset_root)
    object_codes = _list_object_codes(asset_root)
    if args.list:
        for idx, object_code in enumerate(object_codes):
            prior_count = len(list((asset_root / "datasetv4.1" / object_code).glob("*.npz")))
            print(f"{idx}: {object_code} ({prior_count} priors)")
        return

    object_code = args.object_code
    if object_code is None:
        if args.object_index < 0 or args.object_index >= len(object_codes):
            raise IndexError(f"--object_index must be in [0, {len(object_codes) - 1}], got {args.object_index}")
        object_code = object_codes[args.object_index]

    prior_path = _resolve_path(args.prior_path) if args.prior_path else None
    fig, used_prior_path, object_scale = _make_prior_figure(
        asset_root=asset_root,
        object_code=object_code,
        prior_idx=args.prior_idx,
        prior_path=prior_path,
        show_plane=args.show_plane,
    )

    if args.output_html is not None:
        output_html = _resolve_path(args.output_html)
        output_html.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(output_html)
        print(f"wrote: {output_html}")

    print(f"object_code: {object_code}")
    print(f"prior_path: {used_prior_path}")
    print(f"object_scale: {object_scale:g}")
    if args.show or args.output_html is None:
        fig.show()


if __name__ == "__main__":
    main()
