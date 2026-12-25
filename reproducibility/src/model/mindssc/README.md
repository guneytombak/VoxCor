# MIND-SSC

MIND-SSC is the modality-independent neighborhood descriptor with self-similarity context (Section 3.2). It gives 12 channels per voxel. The code is the implementation in `voxcor/` (`voxcor.mask.mind_ssc`), so no external repository or checkpoint is needed.

The defaults are the paper's settings: radius 2 and dilation 2, on the volume without intensity normalization.
