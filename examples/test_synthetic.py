"""The small synthetic test: ``pytest examples``, on the CPU, with no weights, in under a minute."""
from __future__ import annotations

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import sys
for path in (ROOT,):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np
import torch

import voxcor
from synthetic import TinyEncoder, make_pair


def _setup():
    fixed, moving, u = make_pair()
    tri = voxcor.Triplanar(TinyEncoder(), scale=2, device="cpu")
    return fixed, moving, u, tri


def test_cells_shape_and_selection():
    fixed, _, _, tri = _setup()
    mask = np.zeros(fixed.shape, dtype=bool)
    mask[8:24, 8:24, 8:24] = True
    cells = tri.cells(fixed, mask)

    # 32 voxels x 2 / 4-pixel patches.
    assert cells.features.shape == (16, 16, 16, 3 * TinyEncoder.dim)
    assert 0 < int(cells.selected.sum()) < cells.selected.numel()

    # The centers of selected cells lie next to the mask.
    c = cells.centers()[cells.selected]
    assert float(c.min()) >= 7.0 and float(c.max()) <= 24.0


def test_plane_maps_equal_the_full_map():
    proj = voxcor.Projection(
        W={
            "fixed": torch.randn(48, 5, dtype=torch.float64),
            "moving": torch.randn(48, 5, dtype=torch.float64),
        },
        mu={
            "fixed": torch.randn(48, dtype=torch.float64),
            "moving": torch.randn(48, dtype=torch.float64),
        },
    )
    x = torch.randn(7, 48, dtype=torch.float64)
    maps = proj.plane_maps("fixed")
    summed = sum(x[:, a * 16:(a + 1) * 16].float() @ w.T + b for a, (w, b) in enumerate(maps))
    full = (x - proj.mu["fixed"]) @ proj.W["fixed"]
    assert torch.allclose(summed.double(), full, atol=1e-4)


def test_rcca_whitens_and_correlates():
    g = torch.Generator().manual_seed(1)
    # A shared latent signal.
    z = torch.randn(4000, 3, generator=g, dtype=torch.float64)
    X = (
        z @ torch.randn(3, 10, generator=g, dtype=torch.float64)
        + 0.1 * torch.randn(4000, 10, generator=g, dtype=torch.float64)
    )
    Y = (
        z @ torch.randn(3, 10, generator=g, dtype=torch.float64)
        + 0.1 * torch.randn(4000, 10, generator=g, dtype=torch.float64)
    )

    acc = voxcor.RCCA(10, device="cpu")
    for part in (slice(0, 2000), slice(2000, 4000)):
        acc.add_first(X[part], Y[part])
    for part in (slice(0, 2000), slice(2000, 4000)):
        acc.add_second(X[part], Y[part])
    proj = acc.solve(dim=3, shrink=1e-9)

    a = (X - proj.mu["fixed"]) @ proj.W["fixed"]
    b = (Y - proj.mu["moving"]) @ proj.W["moving"]
    corr = torch.diag(a.T @ b) / torch.sqrt(torch.diag(a.T @ a) * torch.diag(b.T @ b))
    assert bool((corr > 0.95).all())


def test_fit_transform_match_save_load(tmp_path):
    fixed, moving, u, tri = _setup()
    model = voxcor.VoxCor(tri.encoder, scale=2, dim=4, device="cpu")
    [(z_f, z_m)] = model.fit_transform([voxcor.Pair(fixed, moving, displacement=u)])
    assert z_f.shape == (4,) + fixed.shape and np.isfinite(z_f).all() and np.isfinite(z_m).all()

    path = tmp_path / "voxcor.pt"
    model.save_pt(str(path))
    again = voxcor.VoxCor.load_pt(str(path), tri.encoder, device="cpu")
    assert np.array_equal(again.transform(fixed, "fixed"), z_f)

    rng = np.random.default_rng(0)
    pts = rng.integers(10, 22, size=(20, 3))
    found = voxcor.match(z_f, z_m, pts, device="cpu")
    err = np.linalg.norm(found - (pts + u[0, 0, 0]), axis=1)
    # A tiny random encoder across two contrasts: far better than chance (a median of about
    # 16 voxels here).
    assert np.median(err) <= 4.0, err


def test_match_rounds_halves_up():
    """A query at x.5 is read at voxel floor(x + 0.5).

    So 2.5 goes to 3, not to 2 as round-half-to-even gives.
    """
    d = 4
    n = 6
    feats = np.zeros((d, n, n, n), dtype=np.float32)
    # Every voxel has its own features: its coordinates x, y, z.
    for i in range(n):
        feats[0, i] = i
        feats[1, :, i] = i
        feats[2, :, :, i] = i
    feats[3] = 1.0

    pts = np.array([[2.5, 3.5, 0.5], [1.49, 4.51, 2.0]])
    found = voxcor.match(feats, feats, pts, device="cpu")
    assert found.tolist() == [[3, 4, 1], [1, 5, 2]]
