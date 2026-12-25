# PCA-24

PCA-24 reduces the triplanar features of a VoxCor encoder to 24 channels by principal component analysis (Section 2.3). It uses the same encoder, fitting volumes and transform as the rCCA projection, but no correspondences. The basis is fitted on the foreground cells of every fitting volume, with both modalities pooled around one mean.

It needs only the encoders in `voxcor/`. Fit it with `scripts/fitting/fit.py`. The descriptor returns a `(24, X, Y, Z)` float32 map.
