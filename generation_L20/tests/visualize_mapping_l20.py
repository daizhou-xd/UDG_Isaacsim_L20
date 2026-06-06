import argparse
import os
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import torch
import trimesh as tm
from pytorch3d import transforms as pttf

GENERATION_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = GENERATION_ROOT.parent
TESTS_ROOT = Path(__file__).resolve().parent
os.chdir(GENERATION_ROOT)
sys.path.append(str(GENERATION_ROOT))
sys.path.append(str(TESTS_ROOT))

from datasets.l20_hand_builder import L20HandBuilder
from datasets.shadow_hand_builder import ShadowHandBuilder
from data_for_RL import combine_transforms, exchange_qpos
from utils.global_utils import flatten_result


def _load_flat_result(pt_file_path):
    data = torch.load(pt_file_path, map_location="cpu")
    if isinstance(data, list) and data and isinstance(data[0], dict):
        return flatten_result(data)
    if isinstance(data, dict):
        return data
    raise TypeError(f"Unsupported result format: {type(data)}")


def _to_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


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


def main():
    parser = argparse.ArgumentParser(description="Visualize Shadow-to-L20 mapping from generation result.pt.")
    parser.add_argument("--pt_file_path", type=str, default="./eval/result.pt")
    parser.add_argument("--num", type=int, default=0, help="Flattened result index to visualize.")
    parser.add_argument("--canonical_frame", action="store_true")
    parser.add_argument("--hide_shadow", action="store_true", help="Only show mapped L20 hand.")
    parser.add_argument("--output_html", type=str, default=None, help="Optional path to save the Plotly HTML.")
    parser.add_argument("--show", action="store_true", help="Open the Plotly figure in the default browser.")
    args = parser.parse_args()

    result = _load_flat_result(Path(args.pt_file_path).resolve())
    total = len(result["object_code"])
    if args.num < 0 or args.num >= total:
        raise IndexError(f"--num must be in [0, {total - 1}], got {args.num}")

    object_code = result["object_code"][args.num]
    object_scale = float(_to_numpy(result["scale"][args.num]).reshape(-1)[0])
    obj_pc_key = "canon_obj_pc" if args.canonical_frame else "obj_pc"
    object_pc = _to_numpy(result[obj_pc_key][args.num])

    object_plotly = go.Scatter3d(
        x=object_pc[:, 0],
        y=object_pc[:, 1],
        z=object_pc[:, 2],
        mode="markers",
        marker=dict(size=2, color="lightgreen"),
        name=f"object_pc {object_code}",
    )

    tta_pose = result["tta_hand_pose"][args.num]
    sampled_rotation = _to_numpy(result["sampled_rotation"][args.num])
    if args.canonical_frame:
        shadow_translation = sampled_rotation.T @ _to_numpy(tta_pose[:3])
        shadow_rotation = np.eye(3)
    else:
        shadow_translation = _to_numpy(tta_pose[:3])
        shadow_rotation = pttf.axis_angle_to_matrix(tta_pose[3:6]).detach().cpu().numpy()
    shadow_qpos = _to_numpy(tta_pose[6:])

    traces = [object_plotly]

    if not args.hide_shadow:
        shadow_builder = ShadowHandBuilder()
        shadow_mesh = shadow_builder.get_hand_mesh(
            rotation_mat=shadow_rotation,
            world_translation=shadow_translation,
            qpos=shadow_qpos,
            without_arm=True,
        )
        shadow_mesh = _pytorch3d_mesh_to_trimesh(shadow_mesh)
        traces.append(_mesh_to_plotly(shadow_mesh, "rgba(80,120,255,0.35)", 0.35, "shadow source"))

    hand_rotation_z = np.array(
        [
            [0, 1, 0],
            [-1, 0, 0],
            [0, 0, 1],
        ]
    )
    hand_translation_l20 = np.array([0, -0.006, -0.063])
    l20_qpos_dict = exchange_qpos(shadow_qpos)
    l20_rotation = shadow_rotation @ hand_rotation_z
    l20_rotation, l20_translation = combine_transforms(hand_translation_l20, l20_rotation, shadow_translation)

    l20_builder = L20HandBuilder()
    l20_qpos = np.array([l20_qpos_dict[name] for name in l20_builder.joint_names], dtype=np.float32)
    l20_mesh = l20_builder.get_hand_mesh(
        rotation_mat=l20_rotation,
        world_translation=l20_translation,
        qpos=l20_qpos,
        without_arm=True,
    )
    l20_mesh = _pytorch3d_mesh_to_trimesh(l20_mesh)
    traces.append(_mesh_to_plotly(l20_mesh, "orange", 0.85, "mapped L20"))

    fig = go.Figure(traces)
    fig.update_layout(
        title=f"Mapping #{args.num}: {object_code}, scale={object_scale:g}",
        scene_aspectmode="data",
        legend=dict(itemsizing="constant"),
    )

    if args.output_html is not None:
        output_html = Path(args.output_html).expanduser().resolve()
        output_html.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(output_html)
        print(f"wrote: {output_html}")

    print(f"object_code: {object_code}")
    print(f"scale: {object_scale:g}")
    if args.show or args.output_html is None:
        fig.show()


if __name__ == "__main__":
    main()
