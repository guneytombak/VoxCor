# InfoNCE-24

InfoNCE-24 fits the projection on the same correspondences as the rCCA fit, with a contrastive loss (Section 2.4). It learns one affine map per modality from the triplanar features to 24 channels, trained with the symmetric InfoNCE loss. Every output voxel has unit length.

It needs only the encoders in `voxcor/`. Fit it with `scripts/fitting/fit.py`. The training defaults are the paper's settings, and the `seed` of the fitting configuration sets the random state. The descriptor returns a `(24, X, Y, Z)` float32 map.
