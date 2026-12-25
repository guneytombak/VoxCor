# SAM 3

This is the encoder `sam3` (arXiv:2511.16719). The wrapper builds only SAM 3's image encoder, the ViT-L/14 trunk and the scale-1.0 level of its neck. It loads three modules of the clone under a private package name, so the rest of the `sam3` package is not imported.

| | |
| --- | --- |
| Repository | https://github.com/facebookresearch/sam3 |
| Commit | `main` @ `757bbb0206a0b68bee81b17d7eb4877177025b2f` |
| Checkpoint | `sam3.pt` (sha256 `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e`) from https://huggingface.co/facebook/sam3, where access must be requested |
| License | SAM License, code and weights |

```bash
git clone https://github.com/facebookresearch/sam3.git models/sam3
git -C models/sam3 checkout 757bbb0206a0b68bee81b17d7eb4877177025b2f
hf download facebook/sam3 sam3.pt --local-dir models/sam3/checkpoints
pip install timm==1.0.22
```

SAM 3 takes a fixed 1008 x 1008 input and gives a 72 x 72 grid of 256-channel features. Every slice is resized to that input, so there is no super-sampling factor. The encoder therefore brings its own triplanar sampling, `FixedTriplanar` in `triplanar.py`. It fits on a 72 x 72 x 72 grid of cells per volume.
