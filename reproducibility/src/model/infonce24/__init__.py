"""InfoNCE-24: a contrastive fit of the projection.

It uses the same correspondences as the rCCA fit. For each modality, an affine
map takes the 3C-channel triplanar features to 24 channels, followed by l2
normalization: z_fixed = normalize(W_fixed f + b_fixed) for MR (or T1w) and
z_moving = normalize(W_moving f + b_moving) for CT (or T2w).

Both maps are trained jointly from scratch with the symmetric InfoNCE loss on
the paired fitting rows (``voxcor.pair_cells``). For each anchor, its partner
of the other modality is the positive. The other 2B - 2 embeddings of the
batch (both modalities) are the negatives.

Paper settings: Adam, 5000 steps, B = 4096 pairs, temperature 1, learning
rate 1e-3, no weight decay, no learning-rate schedule, float32, one seed.

The trained maps are applied plane by plane on the per-voxel triplanar
features (``voxcor.Triplanar.dense``). The bias is added after the three
planes are summed, and every voxel is then normalized to unit length.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from voxcor import Pair, Triplanar, foreground_mask, normalize, pair_cells

from .._common import check_modality

# ── Constants ──────────────────────────────────────────────────

SIDES = ("fixed", "moving")


# ── Training ───────────────────────────────────────────────────


class _Maps(torch.nn.Module):
    """The two affine maps, fixed side first.

    Both use PyTorch's default nn.Linear initialization.

    Args:
        c_in: input channels (3C).
        c_out: output channels.
    """

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.fixed = torch.nn.Linear(c_in, c_out)
        self.moving = torch.nn.Linear(c_in, c_out)


def infonce_loss(
    e_fixed: torch.Tensor,
    e_moving: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Symmetric InfoNCE over one batch of B unit-length pairs.

    Rows are anchors of one modality. The candidates are the partner set
    (row i's positive at column i) and the anchors' own set without the
    anchor itself.

    Args:
        e_fixed: (B, D) unit-length embeddings of the fixed side.
        e_moving: (B, D) unit-length embeddings of the moving side.
        temperature: divisor of the similarities.

    Returns:
        Scalar loss, the mean over both directions and all 2B anchors.
    """
    B = e_fixed.shape[0]
    eye = torch.eye(B, dtype=torch.bool, device=e_fixed.device)
    target = torch.arange(B, device=e_fixed.device)

    def direction(a: torch.Tensor, o: torch.Tensor) -> torch.Tensor:
        logits = torch.cat(
            [
                (a @ o.T) / temperature,
                ((a @ a.T) / temperature).masked_fill(eye, float("-inf")),
            ],
            1,
        )
        return F.cross_entropy(logits, target, reduction="none")

    return torch.cat(
        [direction(e_fixed, e_moving), direction(e_moving, e_fixed)]
    ).mean()


def _rng(seed: int, *key: int) -> np.random.Generator:
    """An independent seeded stream.

    The key is 0 for the initialization and (1, epoch) for the shuffle of each
    epoch.
    """
    return np.random.default_rng(np.random.SeedSequence(int(seed), spawn_key=key))


def train_maps(
    X_fixed: torch.Tensor,
    X_moving: torch.Tensor,
    *,
    dim: int = 24,
    steps: int = 5000,
    batch: int = 4096,
    lr: float = 1e-3,
    temperature: float = 1.0,
    seed: int = 0,
) -> Dict[str, torch.Tensor]:
    """Train the two maps on paired rows, on their device.

    Each epoch is a fresh seeded permutation of the N pairs, cut into
    consecutive batches. The last partial batch is dropped.

    Args:
        X_fixed: (N, 3C) fixed-side rows.
        X_moving: (N, 3C) moving-side rows, paired with ``X_fixed``.
        dim: output channels of each map.
        steps: number of Adam steps.
        batch: B, pairs per batch.
        lr: learning rate.
        temperature: InfoNCE temperature.
        seed: seed of the initialization and of the shuffles.

    Returns:
        float32 CPU tensors "W_fixed" (dim, 3C), "b_fixed" (dim,),
        "W_moving" (dim, 3C) and "b_moving" (dim,).
    """
    N = X_fixed.shape[0]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(_rng(seed, 0).integers(0, 2 ** 62)))
        maps = _Maps(X_fixed.shape[1], dim)
    maps = maps.to(X_fixed.device)
    opt = torch.optim.Adam(maps.parameters(), lr=lr, weight_decay=0.0)

    per_epoch = N // batch
    batches, epoch_now = None, -1
    for step in range(steps):
        epoch, b = divmod(step, per_epoch)
        if epoch != epoch_now:
            perm = _rng(seed, 1, epoch).permutation(N)
            batches, epoch_now = (
                perm[:per_epoch * batch].reshape(per_epoch, batch),
                epoch,
            )

        idx = torch.as_tensor(batches[b], device=X_fixed.device)
        e_fixed = F.normalize(maps.fixed(X_fixed[idx].to(torch.float32)), dim=-1)
        e_moving = F.normalize(maps.moving(X_moving[idx].to(torch.float32)), dim=-1)
        loss = infonce_loss(e_fixed, e_moving, temperature)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    get = lambda t: t.detach().to("cpu", torch.float32).contiguous()
    return {
        "W_fixed": get(maps.fixed.weight),
        "b_fixed": get(maps.fixed.bias),
        "W_moving": get(maps.moving.weight),
        "b_moving": get(maps.moving.bias),
    }


# ── Descriptor ─────────────────────────────────────────────────


class InfoNCE24:
    """InfoNCE-24 descriptor: ``desc(volume, modality) -> (24, X, Y, Z)``.

    The output has unit length per voxel. Without trained maps, only
    :meth:`fit` can be used.

    Args:
        triplanar: the VoxCor triplanar feature extractor.
        preset: VoxCor's intensity normalization.
        sides: maps each modality name to its side in the fit, e.g.
            {"MR": "fixed", "CT": "moving"}.
        maps: trained maps, their .npz file, or None.
    """

    channels = 24

    def __init__(
        self,
        triplanar: Triplanar,
        preset: str,
        sides: Dict[str, str],
        maps: Dict[str, torch.Tensor] | str | None = None,
    ):
        self.triplanar, self.preset, self.sides = triplanar, preset, dict(sides)
        if isinstance(maps, str):
            z = np.load(maps)
            maps = {
                k: torch.from_numpy(z[k])
                for k in ("W_fixed", "b_fixed", "W_moving", "b_moving")
            }
        self.maps = maps

    def fit(
        self,
        pairs: Sequence[Pair],
        seed: int = 0,
        **settings,
    ) -> Dict[str, torch.Tensor]:
        """Train on the fitting pairs with the rCCA fit's paired rows.

        The rows are the foreground cells of the fixed volume and the moving
        features read at their corresponding points. A pair without a mask
        uses VoxCor's foreground mask.

        Args:
            pairs: fitting pairs of normalized volumes, as for ``voxcor.fit``.
            seed: training seed.
            **settings: further keyword arguments of :func:`train_maps`.

        Returns:
            The trained maps (also stored as ``self.maps``).
        """
        X_f, X_m = [], []
        for p in pairs:
            m_f = p.fixed_mask if p.fixed_mask is not None else foreground_mask(p.fixed)
            m_m = (
                p.moving_mask
                if p.moving_mask is not None
                else foreground_mask(p.moving)
            )
            rows_f, rows_m = pair_cells(
                self.triplanar.cells(p.fixed, m_f),
                self.triplanar.cells(p.moving, m_m),
                p.displacement,
                m_m,
            )
            X_f.append(rows_f)
            X_m.append(rows_m)

        self.maps = train_maps(torch.cat(X_f), torch.cat(X_m), seed=seed, **settings)
        return self.maps

    def save(self, path: str) -> None:
        """Save the trained maps as an .npz archive.

        Args:
            path: written exactly as given, whatever its extension.
        """
        # Exactly this path, whatever its extension.
        with open(path, "wb") as f:
            np.savez(f, **{k: v.numpy() for k, v in self.maps.items()})

    def __call__(self, volume: np.ndarray, modality: str) -> np.ndarray:
        """Describe one volume.

        Args:
            volume: (X, Y, Z) raw volume.
            modality: modality name, a key of ``sides``.

        Returns:
            (24, X, Y, Z) float32 feature map, unit length per voxel.
        """
        if self.maps is None:
            raise RuntimeError(
                "InfoNCE-24 is not fitted (call fit() or pass trained maps)"
            )

        side = self.sides[check_modality(modality)]
        W, b = (
            self.maps[f"W_{side}"].to(torch.float32),
            self.maps[f"b_{side}"].to(torch.float32),
        )
        C = W.shape[1] // 3
        zero = torch.zeros(W.shape[0], dtype=torch.float32)

        z = self.triplanar.dense(
            normalize(volume, modality, self.preset),
            [(W[:, a * C:(a + 1) * C], zero) for a in range(3)],
        )
        z = z + b.to(z.device)
        z = z / z.norm(dim=-1, keepdim=True)
        return z.permute(3, 0, 1, 2).contiguous().cpu().numpy()
