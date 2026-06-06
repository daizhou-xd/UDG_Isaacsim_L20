import os
import sys

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.realpath("."))

import argparse
import csv

import torch
from hydra import compose, initialize
from omegaconf.omegaconf import open_dict
from tqdm import tqdm

from utils.eval_utils import KaolinModel, eval_result
from utils.global_utils import flatten_result
from utils.hand_model import HandModel


SCORE_KEYS = [
    "q1",
    "pen",
    "tpen",
    "valid_q1",
    "tta_q1",
    "tta_pen",
    "tta_tpen",
    "tta_valid_q1",
]


def _load_flat_result(pt_file_path):
    data = torch.load(pt_file_path, map_location="cpu")
    if isinstance(data, dict):
        return data
    if isinstance(data, list) and data and isinstance(data[0], dict):
        return flatten_result(data)
    raise TypeError(f"Unsupported result format in {pt_file_path}: {type(data)}")


def _item(value, index):
    if isinstance(value, torch.Tensor):
        value = value[index]
        if value.numel() == 1:
            return value.item()
        return value
    return value[index]


def _scalar(value):
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.item()
        return value.detach().cpu().tolist()
    return value


def _has_scores(result):
    return all(key in result for key in SCORE_KEYS)


def _compute_scores(result, cfg, indices):
    device = cfg["device"]
    hand_model = HandModel(
        mjcf_path="data/mjcf/shadow_hand.xml",
        mesh_path="data/mjcf/meshes",
        n_surface_points=cfg["dataset"]["num_hand_points"],
        contact_points_path="data/mjcf/contact_points.json",
        penetration_points_path="data/mjcf/penetration_points.json",
        device=device,
    )
    object_model = KaolinModel(
        data_root_path=cfg["dataset"]["root_path"],
        batch_size_each=1,
        device=device,
    )

    scores_by_index = {}
    for idx in tqdm(indices, desc="scoring"):
        one = {key: _item(value, idx) for key, value in result.items()}
        score = eval_result(cfg["q1"], one, hand_model, object_model, device)
        scores_by_index[idx] = {key: _scalar(value[0]) for key, value in score.items()}
    return scores_by_index


def _format_float(value):
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def main():
    parser = argparse.ArgumentParser(
        description="Print result.pt indices, object names, and evaluation scores."
    )
    parser.add_argument("--pt_file_path", type=str, default="./eval/result.pt")
    parser.add_argument("--config-name", type=str, default="eval_config")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Number of rows to print. 0 means all rows.",
    )
    parser.add_argument(
        "--no_compute_scores",
        action="store_true",
        help="Only print stored scores. If result.pt has no scores, leave score columns empty.",
    )
    parser.add_argument("--csv", type=str, default=None, help="Optional CSV output path.")
    args = parser.parse_args()

    initialize(version_base=None, config_path="../configs", job_name="list_result_scores")
    cfg = compose(config_name=args.config_name)
    with open_dict(cfg):
        cfg["device"] = f"cuda:{cfg['cuda_id']}" if torch.cuda.is_available() else "cpu"

    result = _load_flat_result(args.pt_file_path)
    total = len(result["object_code"])
    end = total if args.limit <= 0 else min(total, args.start + args.limit)
    indices = list(range(args.start, end))

    has_scores = _has_scores(result)
    computed_scores = {}
    if not has_scores and not args.no_compute_scores:
        print(
            "[info] score fields are not stored in result.pt; computing q1/pen/tpen now.",
            file=sys.stderr,
        )
        computed_scores = _compute_scores(result, cfg, indices)
    elif not has_scores:
        print(
            "[warn] score fields are not stored in result.pt; use without --no_compute_scores to compute them.",
            file=sys.stderr,
        )

    rows = []
    for idx in indices:
        row = {
            "num": idx,
            "object_code": _item(result["object_code"], idx),
            "scale": _scalar(_item(result["scale"], idx)) if "scale" in result else "",
        }
        for key in SCORE_KEYS:
            if key in result:
                row[key] = _scalar(_item(result[key], idx))
            else:
                row[key] = computed_scores.get(idx, {}).get(key, "")
        rows.append(row)

    columns = ["num", "object_code", "scale", *SCORE_KEYS]
    print("\t".join(columns))
    for row in rows:
        print("\t".join(_format_float(row[col]) for col in columns))

    scored_rows = [row for row in rows if row["tta_valid_q1"] != ""]
    if scored_rows:
        print("\nsummary")
        for key in SCORE_KEYS:
            values = [float(row[key]) for row in scored_rows if row[key] != ""]
            if values:
                print(f"{key}: mean={sum(values) / len(values):.6g}")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
