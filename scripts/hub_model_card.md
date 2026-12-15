---
license: mit
library_name: bevpredformer
tags:
- autonomous-driving
- bev
- instance-prediction
- motion-prediction
- nuscenes
- pytorch_model_hub_mixin
- model_hub_mixin
datasets:
- nuscenes
---

# $title

$description

This checkpoint is part of the paper
[BEVPredFormer: Spatio-Temporal Attention for BEV Instance Prediction in Autonomous Driving]($paper_url)
([Sensors](https://www.mdpi.com/1424-8220/26/22/7206)). Code: [$repo_url]($repo_url).

BEVPredFormer is a camera-only BEV instance prediction model: from a multi-camera sweep
(3 past frames, 6 cameras, nuScenes) it segments the vehicles in BEV and predicts their
future instances and flow (6 future frames). It combines an EfficientViT image encoder, an
attention-based (BEVFormer) 3D projection, a sparse UNet BEV encoder, a difference-guided
spatio-temporal transformer and multi-scale prediction heads.

## Checkpoint

- **Stage:** $stage
- **BEV range:** $setting
- **Input images:** 6 cameras resized to $final_dim (H x W)
$extra_details
## Results (nuScenes val)

$metrics

## Usage

The network uses custom CUDA operators (MultiScaleDeformableAttention and spconv), so it runs
inside the BEVPredFormer environment: clone the [repository]($repo_url) and follow its
installation (Docker + uv) instructions.

$usage

## Citation

```bibtex
@Article{bevpredformer2026,
    AUTHOR = {Antunes-García, Miguel and Montiel-Marín, Santiago and Sánchez-García, Fabio and Gutiérrez-Moreno, Rodrigo and Barea, Rafael and Bergasa, Luis M.},
    TITLE = {BEVPredFormer: Spatio-Temporal Attention for BEV Instance Prediction in Autonomous Driving},
    JOURNAL = {Sensors},
    VOLUME = {26},
    YEAR = {2026},
    NUMBER = {22},
    ARTICLE-NUMBER = {7206},
    URL = {https://www.mdpi.com/1424-8220/26/22/7206},
    ISSN = {1424-8220},
    DOI = {10.3390/s26227206}
}

@misc{antunesgarcía2026bevpredformerspatiotemporalattentionbev,
      title={BEVPredFormer: Spatio-temporal Attention for BEV Instance Prediction in Autonomous Driving},
      author={Miguel Antunes-García and Santiago Montiel-Marín and Fabio Sánchez-García and Rodrigo Gutiérrez-Moreno and Rafael Barea and Luis M. Bergasa},
      year={2026},
      eprint={2604.02930},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2604.02930},
}
```
