"""Command line interface for JSON batches."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from . import (
    Mano,
    Skeleton,
    export_mano45,
    fit,
    fit_3d,
    fit_prior,
    fit_sequence,
    fit_surface,
    map_joints_3d,
)
from .adapters import SOURCES, _auto_input, _replay, adapt_input
from .evaluate import _ids, save_predictions
from .multiview import fit_prepared_mesh, prepare_views
from .preview import preview
from .surface import CONTACT_MODES


def _output_ids(raw, route, n):
    ids = raw.get("sample_ids")
    if not isinstance(ids, list) or not all(
        isinstance(i, str) and i.strip() for i in ids
    ):
        raise ValueError("Provide sample_ids as a list of nonempty strings")
    if route and "input_rows" in route:
        rows = route["input_rows"]
        if len(ids) != len(raw["views"]["sync_id"]):
            raise ValueError("Expected one sample ID per input view")
        if any(len({ids[i] for i in group}) != 1 for group in rows):
            raise ValueError("Fused views must share a sample ID")
        ids = [ids[group[0]] for group in rows]
    if len(ids) != n:
        raise ValueError("Expected one sample ID per output")
    return _ids(ids)


def run(args):
    if args.device == "cpu":
        torch.set_num_threads(1)
    data = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "side" not in data:
        raise ValueError("Expected a JSON object with side and landmark data")
    route = None
    replay = False
    raw_input = data
    sequence = getattr(args, "sequence", None)
    profile_path = getattr(args, "quality_profile", None)
    profile = None
    if not getattr(args, "auto", False) and (
        ("weights" in data and not getattr(args, "source", None))
        or (isinstance(data.get("views"), dict) and "weights" in data["views"])
    ):
        raise ValueError("Use --auto for weighted observations or views")
    if profile_path is not None:
        if not getattr(args, "auto", False):
            raise ValueError("--quality-profile requires --auto")
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        if not isinstance(profile, dict):
            raise ValueError("Expected a quality profile JSON object")
    if getattr(args, "auto", False):
        if not args.mano:
            raise ValueError("--auto requires --mano")
        data, sequence, route = _auto_input(
            data, args.source, data["side"], sequence, profile
        )
        replay = route["method"] == "replay"
        if replay and (args.steps is not None or args.solver or args.contact_mode):
            raise ValueError("Replay does not use solver options")
        if route["method"] == "joints3d" and not args.solver:
            args.solver = "lm"
    elif getattr(args, "source", None):
        data = adapt_input(data, source=args.source)
    if route or getattr(args, "source", None):
        data = {
            key: val.tolist() if torch.is_tensor(val) else val
            for key, val in data.items()
        }
    registered = replay or "mano_vertices" in data
    mesh_options = {
        key: getattr(args, key)
        for key in ("max_pose_step", "shape_limit")
        if getattr(args, key, None) is not None
    }
    if mesh_options and (not registered or replay):
        raise ValueError("Mesh step and shape limits require registered mesh input")
    principal = getattr(args, "principal", False)
    if principal and not args.export_mano45:
        raise ValueError("--principal requires --export-mano45")
    surface = "vertices" in data or "faces" in data
    if args.wrist_crop and not surface:
        raise ValueError("--wrist-crop requires an anchored surface input")
    metric = "points" not in data
    tips = getattr(args, "tip_vertices", None)
    if tips is not None and not args.mano:
        raise ValueError("--tip-vertices requires --mano")
    if sequence and (
        not metric
        or surface
        or registered
        or not args.mano
        or args.solver == "adam"
        or args.pca_init_steps
        or args.regressor
        or args.joint_convention not in (None, "mano")
    ):
        raise ValueError(
            "--sequence expects one native MANO hand, metric landmarks and LM"
        )
    if surface:
        if (
            registered
            or not args.mano
            or not metric
            or "initial_pose" in data
            or not {"vertices", "faces", "joints_3d", "unit"} <= data.keys()
        ):
            raise ValueError(
                "Supply --mano with vertices, faces, joints_3d and unit for a surface"
            )
        if (
            args.solver == "lm"
            or args.contact_mode
            or args.training_poses
            or args.pca_init_steps
            or args.prior_weight is not None
        ):
            raise ValueError(
                "Unregistered surfaces use Adam without joint-only solver options"
            )
        if args.pose_dim is None:
            args.pose_dim = 15
    if "joint_map" in data and (registered or not metric):
        raise ValueError("joint_map is for metric 3D skeletons")
    if args.export_mano45 and not args.mano:
        raise ValueError("--export-mano45 requires --mano")
    if registered:
        if (
            not args.mano
            or (not replay and "unit" not in data)
            or any(k in data for k in ("points", "camera", "initial_pose", "joints_3d"))
        ):
            raise ValueError(
                "Provide --mano, side, unit and mano_vertices without joint or camera inputs"
            )
        if (
            args.solver == "adam"
            or args.guide_weight is not None
            or args.prior_weight is not None
            or args.pca_init_steps
        ):
            raise ValueError(
                "Mesh input uses direct LM fitting without joint-specific options"
            )
        if args.pose_dim is None:
            args.pose_dim = 45
    if args.contact_mode or args.training_poses:
        if not (args.contact_mode and args.training_poses):
            raise ValueError("Use --contact-mode and --training-poses together")
        if not metric or not args.mano or args.pose_dim not in (None, 45):
            raise ValueError("Contact modes require 3D input and 45D MANO")
        args.pose_dim = 45
    if metric and not registered:
        if not {"joints_3d", "unit"} <= data.keys() or "camera" in data:
            raise ValueError(
                "For 3D fitting supply joints_3d and unit without a camera"
            )
        if args.guide_weight is not None:
            raise ValueError("--guide-weight is for 2D fitting with a 3D guide")
    elif not metric and ("camera" not in data or "unit" in data):
        raise ValueError("For 2D fitting supply points and camera without unit")
    if not metric and (
        args.solver
        or args.pose_dim is not None
        or args.joint_convention
        or args.pca_init_steps
        or args.prior_weight is not None
        or args.regressor
    ):
        raise ValueError("Solver, pose, prior and landmark options require 3D input")
    if not args.mano and (
        args.pose_dim is not None or args.joint_convention or args.regressor
    ):
        raise ValueError(
            "--pose-dim, --regressor and --joint-convention require --mano"
        )
    if args.mano:
        reg = None
        if args.regressor:
            reg = np.load(args.regressor, allow_pickle=False)
            if not isinstance(reg, np.ndarray):
                raise ValueError("Expected a single .npy array")
        model = Mano(
            args.mano,
            pose_dim=args.pose_dim,
            joint_convention=args.joint_convention or "mano",
            joint_regressor=reg,
            tip_vertices=tips,
        )
    else:
        model = Skeleton(data["side"])
    if model.side != data["side"]:
        raise ValueError("Input side does not match the selected model")
    if args.obj and not args.mano:
        raise ValueError("--obj requires --mano")
    model.to(args.device)
    if route and "views" in raw_input:
        data = prepare_views(model, data, raw_input["views"], route)
        if "mano_vertices" in data:
            data["mano_vertices"] = torch.as_tensor(data["mano_vertices"]).tolist()
    if replay:
        outputs = _replay(model, data)
        data["mano_vertices"] = outputs.pop("vertices_m").tolist()
        data["unit"] = "m"
    observations = data[
        "mano_vertices" if registered else "joints_3d" if metric else "points"
    ]
    options = {"steps": args.steps, "initial_pose": data.get("initial_pose")}
    if "joint_map" in data:
        observations = map_joints_3d(observations, data["joint_map"]).tolist()
    contacts = {}
    if args.contact_mode:
        poses = np.load(args.training_poses, allow_pickle=False)
        if not isinstance(poses, np.ndarray):
            raise ValueError("Expected training poses in one .npy array")
        offsets = torch.as_tensor(poses, dtype=torch.float32, device=args.device)
        contacts.update(
            contact_mode=args.contact_mode,
            contact_prior=fit_prior(model, offsets, scale=0.8),
        )
    if surface:
        outputs = fit_surface(
            model,
            data["vertices"],
            data["faces"],
            observations,
            wrist_crop=args.wrist_crop,
            unit=data["unit"],
            steps=100 if args.steps is None else args.steps,
        )
    elif registered and not replay:
        outputs = fit_prepared_mesh(
            model,
            data,
            quality_profile=profile,
            steps=20 if args.steps is None else args.steps,
            **mesh_options,
            **contacts,
        )
    elif metric and not replay:
        options.update(contacts)
        if sequence:
            if args.steps is None:
                options["steps"] = 30
            outputs = fit_sequence(
                model,
                observations,
                unit=data["unit"],
                mode=sequence,
                prior_weight=10.0 if args.prior_weight is None else args.prior_weight,
                **options,
            )
        else:
            outputs = fit_3d(
                model,
                observations,
                unit=data["unit"],
                solver=args.solver or "adam",
                pca_init_steps=args.pca_init_steps,
                prior_weight=1.0 if args.prior_weight is None else args.prior_weight,
                **options,
            )
    elif not replay:
        if args.steps is None:
            options["steps"] = 180
        outputs = fit(
            model,
            observations,
            data["camera"],
            **options,
            joints_3d=data.get("joints_3d"),
            guide_weight=0.15 if args.guide_weight is None else args.guide_weight,
        )
    mesh = None
    faces = None
    archive = getattr(args, "save_npz", False)
    sample_ids = _output_ids(raw_input, route, len(observations)) if archive else None
    if args.mano and (args.obj or args.preview or archive):
        with torch.no_grad():
            _, v = model.geometry(outputs["pose"], outputs["shape"])
            mesh = (
                (v @ outputs["rotation"].mT + outputs["translation_m"][:, None])
                .cpu()
                .numpy()
            )
            faces = model.layer.faces
    args.out.mkdir(exist_ok=True, parents=True)
    if archive:
        save_predictions(
            args.out / "predictions.npz",
            sample_ids,
            joints_m=outputs["joints_m"].detach().cpu().numpy(),
            vertices_m=mesh,
        )
    if route:
        (args.out / "route.json").write_text(
            json.dumps(route, indent=2) + "\n", encoding="utf-8"
        )
        print(route.get("reason", route["method"]))
    if "offsets_m" in outputs:
        (args.out / "offsets_m.json").write_text(
            json.dumps(outputs.pop("offsets_m").tolist(), allow_nan=False, indent=2)
            + "\n",
            encoding="utf-8",
        )
    if args.export_mano45:
        payload = export_mano45(model, outputs, principal=principal)
        if archive:
            payload["sample_ids"] = sample_ids
        (args.out / "mano45.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    for i, pts in enumerate(observations):
        name = args.out / f"hand-{i:04d}"
        row = {"model": model.name, "side": model.side}
        if registered:
            row["input_type"] = "mano45" if replay else "mano_vertices"
        if surface:
            row["input_type"] = "surface"
            if args.wrist_crop:
                row["wrist_crop"] = True
        if args.contact_mode:
            row["contact_mode"] = args.contact_mode
        if metric and args.mano and model.joint_convention != "mano":
            row["joint_convention"] = model.joint_convention
        if tips is not None:
            row["tip_vertices"] = tips
        if not metric:
            row["camera"] = data["camera"][i]
        row.update({k: v[i].tolist() for k, v in outputs.items()})
        name.with_suffix(".json").write_text(
            json.dumps(row, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        if args.obj:
            with name.with_suffix(".obj").open("w", encoding="ascii") as stream:
                for x, y, z in mesh[i]:
                    stream.write(f"v {x:.9f} {y:.9f} {z:.9f}\n")
                for a, b, c in faces + 1:
                    stream.write(f"f {a} {b} {c}\n")
        if args.preview:
            if registered and data.get("weights") is not None:
                pts = np.column_stack((pts, data["weights"][i]))
            preview(
                name.with_suffix(".png"),
                data["vertices"][i] if surface else pts,
                row,
                input_faces=np.asarray(data["faces"]) if surface else None,
                unit=data.get("unit"),
                vertices=None if mesh is None else mesh[i],
                faces=faces,
            )
        if replay:
            print(f"{name}.json   replay")
            continue
        suffix = "mm" if metric else "px"
        print(f"{name}.json   mean error {row['mean_error_' + suffix]:.2f} {suffix}")


def main():
    if sys.argv[1:2] == ["models"]:
        from .model_cli import main as models
        return models(sys.argv[2:])
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="Configure models with manoify models --help"
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Batch JSON with side and points, joints_3d, anchored vertices + faces, or mano_vertices",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output folder")
    parser.add_argument(
        "--sequence",
        choices=["shape", "offsets", "smooth"],
        help="Share shape or offsets for 3D joints. With --auto, use shape or smooth for synchronized MANO meshes.",
    )
    parser.add_argument(
        "--quality-profile",
        type=Path,
        help="Calibrated error profile JSON for a multiview shape or smooth sequence",
    )
    parser.add_argument(
        "--source", choices=SOURCES, help="Adapt a batch of source predictions"
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Select a route from input fields, with optional --source",
    )
    parser.add_argument("--mano", type=Path, help="Trusted local MANO model file")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--steps",
        type=int,
        help="Iterations (Adam 180, joint LM 15, mesh LM 20, surface refinement 100)",
    )
    parser.add_argument(
        "--contact-mode",
        choices=CONTACT_MODES,
        help="Optional 3D MANO depth pass or depth with SDF retry",
    )
    parser.add_argument(
        "--training-poses",
        type=Path,
        help="Same-side training-only MANO offsets [N,45] in radians (.npy)",
    )
    parser.add_argument(
        "--solver", choices=["adam", "lm"], help="Metric 3D solver (default adam)"
    )
    landmarks = parser.add_mutually_exclusive_group()
    landmarks.add_argument(
        "--regressor", type=Path, help="Custom [21,778] 3D MANO landmark matrix (.npy)"
    )
    parser.add_argument(
        "--prior-weight",
        type=float,
        help="3D pose and shape penalty multiplier (default 1)",
    )
    landmarks.add_argument(
        "--joint-convention",
        choices=["mano", "freihand"],
        help="3D MANO landmark definition",
    )
    parser.add_argument(
        "--tip-vertices",
        nargs=5,
        type=int,
        metavar=("THUMB", "INDEX", "MIDDLE", "RING", "LITTLE"),
        help="Override five zero-based fingertip vertex IDs on native MANO joints",
    )
    parser.add_argument(
        "--pose-dim",
        type=int,
        help="3D MANO pose dimension (1-44 PCA, 45 axis-angle offsets)",
    )
    parser.add_argument(
        "--guide-weight",
        type=float,
        help="3D guidance after initialization in 2D fits (default 0.15)",
    )
    parser.add_argument(
        "--wrist-crop",
        action="store_true",
        help="Softly downweight forearm matches when fitting an anchored surface",
    )
    parser.add_argument("--preview", action="store_true", help="Draw diagnostic PNGs")
    parser.add_argument(
        "--pca-init-steps",
        type=int,
        default=0,
        help="Additional 30D PCA steps for a 45D LM fit",
    )
    parser.add_argument("--obj", action="store_true", help="Export fitted MANO meshes")
    parser.add_argument(
        "--save-npz",
        action="store_true",
        help="Write predictions.npz for scoring. Requires sample_ids in the input JSON.",
    )
    parser.add_argument(
        "--export-mano45",
        action="store_true",
        help="Save full pose offsets and native wrist transforms to mano45.json",
    )
    parser.add_argument(
        "--max-pose-step",
        type=float,
        help="Local joint step cap in radians for mesh LM",
    )
    parser.add_argument(
        "--shape-limit",
        type=float,
        help="Refit meshes outside this absolute beta limit",
    )
    parser.add_argument(
        "--principal",
        action="store_true",
        help="Use principal local rotations in --export-mano45",
    )
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, OSError, ImportError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
