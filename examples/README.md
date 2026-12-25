# Examples

`synthetic.py` makes a small synthetic pair. A random "anatomy" of Gaussian blobs is seen by two "modalities". The second is a monotone decreasing contrast of the first, shifted by whole voxels. The file also provides `TinyEncoder`, a fixed random two-layer patch network with 4-pixel patches that satisfies `voxcor.Encoder2D`. So the whole VoxCor path runs on a CPU in seconds, without downloading an encoder.

`test_synthetic.py` tests that path:

- cell extraction: the cell grid shape and the foreground selection
- the per-plane split of a fitted projection gives the same features as the full map
- the rCCA fit whitens each side and correlates the two
- fit, transform, `save_pt`, `load_pt` and nearest-neighbor matching recover the known shift
- query points are read at their nearest voxel, with halves rounded up

```bash
pytest examples
```

To use the real encoders, replace `TinyEncoder` with `voxcor.CuriaB` or `voxcor.DINOv3L`, as in the top-level README. Replace the synthetic volumes with intensity-normalized MR and CT volumes, or T1w and T2w volumes.
