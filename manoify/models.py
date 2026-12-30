"""Wrist-relative models. All lengths are in metres."""

import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn


class Skeleton(nn.Module):
    """Small procedural rig for testing the solver without external assets."""

    pose_dim = 20
    shape_dim = 0
    name = "skeleton"

    def __init__(self, side="right"):
        super().__init__()
        if side not in ("right", "left"):
            raise ValueError("side must be left or right")
        self.side = side
        self.register_buffer(
            "bases",
            torch.tensor(
                [
                    [-32.0, -23, -9],
                    [-26.0, -78, 0],
                    [-7.0, -84, 0],
                    [12.0, -79, 0],
                    [29.0, -69, -4],
                ]
            )
            / 1000,
        )
        self.register_buffer(
            "lengths",
            torch.tensor(
                [
                    [30.0, 24, 21],
                    [40.0, 23, 17],
                    [43.0, 27, 19],
                    [40.0, 25, 17],
                    [33.0, 19, 15],
                ]
            )
            / 1000,
        )
        self.register_buffer("fan", torch.tensor([-0.93, -0.13, 0.0, 0.10, 0.24]))
        self.register_buffer(
            "mirror", torch.tensor([1.0 if side == "right" else -1.0, 1.0, 1.0])
        )

    def forward(self, pose, shape):
        # Five rays, each with a spread and three relative flexion angles.
        angles = pose.reshape(-1, 5, 4)
        fan = self.fan + angles[:, :, 0]
        bend = angles[:, :, 1:].cumsum(-1)
        length = self.lengths * bend.cos()
        bones = torch.stack(
            (
                fan.sin()[..., None] * length,
                -fan.cos()[..., None] * length,
                -self.lengths * bend.sin(),
            ),
            -1,
        )
        roots = self.bases.expand(len(pose), -1, -1).unsqueeze(2)
        digits = torch.cat((roots, bones), 2).cumsum(2).flatten(1, 2)
        return torch.cat((pose.new_zeros(len(pose), 1, 3), digits * self.mirror), 1)


class _Constant:
    """Old MANO files may wrap numeric arrays as Chumpy constants."""

    def __setstate__(self, state):
        if "x" in state:
            self.array = np.asarray(state["x"])
        else:
            values = np.take(state["a"].array, state["idxs"])
            self.array = values.reshape(state.get("preferred_shape", values.shape))


class _LegacyFile(pickle.Unpickler):
    """Resolve the old Chumpy module name locally. Only open trusted files."""

    def find_class(self, module, name):
        if (module, name) in {("chumpy.ch", "Ch"), ("chumpy.reordering", "Select")}:
            return _Constant
        if (module, name) == ("scipy.sparse.csc", "csc_matrix"):
            module = "scipy.sparse"
        return super().find_class(module, name)


class Mano(nn.Module):
    """Thin adapter around a separately installed smplx.MANO model."""

    name = "mano"
    pose_dim = 30
    shape_dim = 10

    def __init__(
        self,
        path,
        *,
        joint_convention="mano",
        pose_dim=None,
        joint_regressor=None,
        tip_vertices=None,
    ):
        super().__init__()
        if joint_convention not in ("mano", "freihand"):
            raise ValueError("joint_convention must be 'mano' or 'freihand'")
        self.joint_convention = joint_convention
        if tip_vertices is not None:
            if joint_convention != "mano" or joint_regressor is not None:
                raise ValueError("tip_vertices requires native MANO joints")
            ids = list(tip_vertices)
            if (
                len(ids) != 5
                or any(
                    type(i) is not int and not isinstance(i, np.integer) for i in ids
                )
                or any(i < 0 or i >= 778 for i in ids)
                or len(set(ids)) != 5
            ):
                raise ValueError(
                    "Expected five distinct integer tip vertices in 0..777"
                )
            tip_vertices = torch.tensor(ids, dtype=torch.long)
        self.register_buffer("tip_vertices", tip_vertices)
        if joint_regressor is not None:
            if joint_convention != "mano":
                raise ValueError("A custom regressor replaces the built-in convention")
            reg = torch.as_tensor(
                joint_regressor, dtype=torch.float32, device="cpu"
            ).detach()
            if (
                reg.shape != (21, 778)
                or not reg.isfinite().all()
                or ((reg.sum(1) - 1).abs() > 1e-5).any()
            ):
                raise ValueError(
                    "Expected a finite [21,778] regressor with row sums of one"
                )
            self.joint_convention = "custom"
            self.register_buffer("regressor", reg.clone())
        if pose_dim is not None:
            if type(pose_dim) is not int or not 1 <= pose_dim <= 45:
                raise ValueError("pose_dim must be an integer in [1,45]")
            self.pose_dim = pose_dim
        path = Path(path)
        if path.stem not in ("MANO_RIGHT", "MANO_LEFT") or path.suffix not in (
            ".pkl",
            ".npz",
        ):
            raise ValueError(
                "Expected MANO_RIGHT or MANO_LEFT with a .pkl or .npz extension"
            )
        if not path.is_file():
            raise FileNotFoundError(path)
        self.side = path.stem.split("_")[1].lower()
        try:
            from smplx import MANO

            data = None
            if path.suffix == ".pkl":
                with path.open("rb") as stream:
                    fields = _LegacyFile(stream, encoding="latin1").load()
                data = SimpleNamespace(
                    **{
                        k: v.array if isinstance(v, _Constant) else v
                        for k, v in fields.items()
                    }
                )
            self.layer = MANO(
                str(path),
                ext=path.suffix[1:],
                num_pca_comps=self.pose_dim,
                data_struct=data,
                is_rhand=self.side == "right",
                use_pca=True,
                flat_hand_mean=False,
                create_transl=False,
                create_global_orient=False,
                create_hand_pose=False,
                create_betas=False,
            ).requires_grad_(False)
        except ImportError as e:
            raise ImportError(
                f"MANO loader needs {e.name}. See README for the optional backend and legacy models."
            ) from e

        # Indices in smplx's index/middle/pinky/ring/thumb order, then tips.
        self.order = [0]
        if self.pose_dim == 45:
            self.register_buffer(
                "initial_basis",
                torch.as_tensor(
                    self.layer.np_hand_components[:30], dtype=torch.float32
                ),
            )
        for finger, start in enumerate((13, 1, 4, 10, 7)):
            self.order.extend((start, start + 1, start + 2, 16 + finger))
        if self.joint_convention == "custom":
            self.order = list(range(21))
        if joint_convention == "freihand":
            tips = torch.eye(778)[[744, 320, 443, 555, 672]]
            self.register_buffer("regressor", torch.cat((self.layer.J_regressor, tips)))

    def geometry(self, pose, shape):
        result = self.layer(
            hand_pose=pose, betas=shape, global_orient=pose.new_zeros(len(pose), 3)
        )
        if self.joint_convention != "mano":
            joints = self.regressor @ result.vertices
        elif self.tip_vertices is not None:
            tips = result.vertices.index_select(1, self.tip_vertices)
            joints = torch.cat((result.joints, tips), 1)
        else:
            joints = self.layer.vertex_joint_selector(result.vertices, result.joints)
        wrist = joints[:, :1]
        return joints[:, self.order] - wrist, result.vertices - wrist

    def _joint_evaluator(self, *, with_frames=False):
        """Fold vertex regression into skinning for the many LM perturbations."""
        from smplx.lbs import batch_rigid_transform, batch_rodrigues

        layer = self.layer
        native = self.joint_convention == "mano"
        if with_frames and not native:
            raise ValueError("Local landmark frames require native MANO joints")
        if with_frames:
            # Wrist and finger bases follow the palm. Other landmarks follow
            # the preceding bone, including the distal frame for each tip.
            frames = [0]
            for start in (13, 1, 4, 10, 7):
                frames.extend((0, start, start + 1, start + 2))
        if native:
            tips = self.tip_vertices
            if tips is None:
                tips = layer.vertex_joint_selector.extra_joints_idxs
            reg = torch.eye(778, device=tips.device)[tips]
        else:
            reg = self.regressor
        # Each vertex is linear in [1, betas, vec(R - I)] before skinning.
        # Precompute its contribution per joint and bone, avoiding a batch
        # of 778-vertex meshes for every column of the Jacobian.
        basis = torch.cat(
            (
                layer.v_template[..., None],
                layer.shapedirs,
                layer.posedirs.T.reshape(778, 3, -1),
            ),
            2,
        )
        rest = (layer.J_regressor @ basis[:, :, :11].flatten(1)).reshape(48, 11).T
        weights = reg[..., None] * layer.lbs_weights
        projection = (
            (weights.mT @ basis.flatten(1)).reshape(-1, basis.size(2)).T.contiguous()
        )
        translations = reg @ layer.lbs_weights
        eye = torch.eye(3, device=basis.device)
        parents = layer.parents.cpu()  # smplx indexes a Python list with the parent IDs

        def joints(pose, shape):
            angles = pose @ layer.hand_components if layer.use_pca else pose
            r = batch_rodrigues((angles + layer.hand_mean).reshape(-1, 3)).reshape(
                -1, 15, 3, 3
            )
            coeff = torch.cat((torch.ones_like(shape[:, :1]), shape), 1)
            xyz, transforms = batch_rigid_transform(
                torch.cat((eye.expand(len(pose), 1, 3, 3), r), 1),
                (coeff @ rest).reshape(-1, 16, 3),
                parents,
            )
            features = torch.cat((coeff, (r - eye).flatten(1)), 1)
            bones = transforms[:, :, :3, :3].mT.reshape(-1, 48, 3)
            points = (features @ projection).reshape(-1, len(reg), 48) @ bones
            points = points + translations @ transforms[:, :, :3, 3]
            if native:
                points = torch.cat((xyz, points), 1)
            local = points[:, self.order] - points[:, :1]
            if with_frames:
                return local, transforms[:, frames, :3, :3]
            return local

        return joints

    def forward(self, pose, shape):
        return self.geometry(pose, shape)[0]
