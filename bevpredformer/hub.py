"""
Hugging Face Hub wrapper for BEVPredFormer networks.

BEVPredFormerModel wraps the network built by Hydra (BEVPredFormerPredictor, or
BEVPredFormerSegmentor for the stage-1 backbones) and adds `from_pretrained` /
`save_pretrained` / `push_to_hub` through huggingface_hub's PyTorchModelHubMixin.
The resolved Hydra config of the network is stored in the repo's config.json, so the
model is rebuilt without Hydra composition:

    from bevpredformer.hub import BEVPredFormerModel
    model = BEVPredFormerModel.from_pretrained("miguelag99/BEVPredFormer-scale05").cuda().eval()
    out = model(imgs, rots, trans, intrins, bev_aug, egoTin_to_seq,
                future_egomotion=future_egomotion)

The network is stored under the `net` attribute, so the safetensors keys (`net.*`) are
the same as in the Lightning checkpoints of PredictionTrainer, and the Hub weights can
also be loaded by bevpredformer/{val,train}.py with ckpt.path=hf://<repo_id>.

The model needs the repo environment (custom CUDA ops: MultiScaleDeformableAttention
and spconv), see the README.
"""

from typing import Any, Dict, Optional

import hydra
from huggingface_hub import PyTorchModelHubMixin
from safetensors.torch import load_file
from torch import nn

REPO_URL = "https://github.com/miguelag99/BEVPredFormer"
PAPER_URL = "https://arxiv.org/abs/2604.02930"


class BEVPredFormerModel(
    nn.Module,
    PyTorchModelHubMixin,
    library_name="bevpredformer",
    repo_url=REPO_URL,
    paper_url=PAPER_URL,
    docs_url=REPO_URL,
    license="mit",
    tags=[
        "autonomous-driving",
        "bev",
        "instance-prediction",
        "motion-prediction",
        "nuscenes",
    ],
):
    """BEVPredFormer network with Hugging Face Hub support.

    Args:
        net: resolved Hydra config of the network (cfg.model.net, with `_target_`).
        grid: BEV grid of the data config (xbound, ybound, zbound, dbound).
        img_params: image pre-processing of the data config (final_dim, scale,
            crop_up_pct, cams...): the checkpoints differ in input resolution.
        temporal_kwargs: past/future sequence configuration of the model.
        postproc_kwargs: instance post-processing parameters (conf_threshold,
            nms_kernel_size) used to evaluate this checkpoint.
    """

    def __init__(
        self,
        net: Dict[str, Any],
        grid: Optional[Dict[str, Any]] = None,
        img_params: Optional[Dict[str, Any]] = None,
        temporal_kwargs: Optional[Dict[str, Any]] = None,
        postproc_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.net = hydra.utils.instantiate(net)
        self.grid = grid or {}
        self.img_params = img_params or {}
        self.temporal_kwargs = temporal_kwargs or {}
        self.postproc_kwargs = postproc_kwargs or {}

    def forward(self, *args, **kwargs):
        return self.net(*args, **kwargs)

    @classmethod
    def _load_as_safetensor(cls, model, model_file: str, map_location: str, strict: bool):
        # The stage-1 backbone repos only hold part of the network. safetensors'
        # load_model rejects such partial files when the missing part has BatchNorm
        # layers (it counts `num_batches_tracked` as missing, torch does not), so load
        # through torch's load_state_dict.
        model.load_state_dict(load_file(model_file, device=map_location), strict=strict)
        return model
