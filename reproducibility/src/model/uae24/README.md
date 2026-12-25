# UAE-24

UAE-24 takes the embeddings of UAE's CT-MR model, UAE-M (arXiv:2311.15111), and reduces them to 24 channels by a PCA over both modalities (Section 3.2, Appendix B.5). The repository's own builder and config build the network.

| | |
| --- | --- |
| Repository | https://github.com/alibaba-damo-academy/self-supervised-anatomical-embedding-v2 |
| Commit | `main` @ `035bbfc1816e40c122303a5e21accbdc35beac43` |
| Checkpoint | `checkpoints/CrossSAM_iter_20000_ct_mr_inter_1.pth` (sha256 `0e1f217a4e17c5be777527c62858b6973ed7bffc5888ce56f87ed66e4d84a878`) from the ModelScope repository `viggin/Self-supervised_Anatomical_Embeddings`, `master` at revision `0c6bacd06fb52fe119132b6867aab6b52ffe5ea9` |
| License | MIT |

```bash
git clone https://github.com/alibaba-damo-academy/self-supervised-anatomical-embedding-v2.git \
    models/uae/self-supervised-anatomical-embedding-v2
git -C models/uae/self-supervised-anatomical-embedding-v2 checkout 035bbfc1816e40c122303a5e21accbdc35beac43
curl -sSL "https://www.modelscope.cn/api/v1/models/viggin/Self-supervised_Anatomical_Embeddings/repo?Revision=master&FilePath=checkpoints/CrossSAM_iter_20000_ct_mr_inter_1.pth" \
    -o models/uae/CrossSAM_iter_20000_ct_mr_inter_1.pth
sha256sum models/uae/CrossSAM_iter_20000_ct_mr_inter_1.pth
```

### Environment

UAE's code needs its own older environment. This one works on Linux with a CPU:

```bash
conda create -y -p <env> -c conda-forge python=3.9 pip
<env>/bin/python -m pip install "numpy<1.24"
<env>/bin/python -m pip install "torch==1.9.0+cpu" "torchvision==0.10.0+cpu" \
    -f https://download.pytorch.org/whl/torch_stable.html
# OpenMMLab's CPU wheel for torch 1.9.0: mmcv_full-1.4.7-cp39-cp39-manylinux1_x86_64.whl
# (sha256 73cd0e87b7af1d2b0adf962dba8baec5df9963e8bc049fadf26580b2ffb6eed8)
<env>/bin/python -m pip install mmcv-full==1.4.7 \
    -f https://download.openmmlab.com/mmcv/dist/cpu/torch1.9.0/index.html
<env>/bin/python -m pip install "mmdet==2.20.0" "numpy<1.24" "torchio==0.18.86" SimpleITK nibabel matplotlib \
    scikit-image scipy pandas pyyaml
```

On the first build, mmcv downloads the ImageNet weights of ResNet-18 from https://download.pytorch.org/models/resnet18-f37072fd.pth. The UAE-M checkpoint then replaces them. To build without network access, place that file in `$TORCH_HOME/hub/checkpoints/` beforehand.

Run the `uae24` entries of a fitting configuration in this environment. The other entries are skipped there.

```bash
<env>/bin/python scripts/fitting/fit.py config/fitting/<cohort>.yaml
```

UAE resamples every volume to 2 mm. The abdominal model is also used on the brain volumes. The wrapper's defaults are the paper's settings.
