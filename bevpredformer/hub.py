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

import re
from typing import Any, Dict, Optional

import hydra
from huggingface_hub import PyTorchModelHubMixin
from safetensors.torch import load_file
from torch import nn

REPO_URL = "https://github.com/miguelag99/BEVPredFormer"
PAPER_URL = "https://arxiv.org/abs/2604.02930"

# config.json comes from the Hub repo, so it is untrusted: hydra.utils.instantiate would
# import and call whatever `_target_` names. Only these classes can be built from it.
# Before adding one, check that its constructor does not evaluate, import or unpickle
# anything taken from its arguments.
ALLOWED_TARGETS = frozenset(
    {
        "bevpredformer.models.autoencoder.SparseUNet",
        "bevpredformer.models.heads.MultiPyramidHead",
        "bevpredformer.models.img_encoder.AGPNeck",
        "bevpredformer.models.img_encoder.EfficientVit",
        "bevpredformer.models.img_encoder.neck.AlignRes",
        "bevpredformer.models.img_encoder.neck.PrepareChannel",
        "bevpredformer.models.layers.Latent2DQueryGenerator",
        "bevpredformer.models.predictor.BEVPredFormerPredictor",
        "bevpredformer.models.projector.BevFormerProjector",
        "bevpredformer.models.segmentor.BEVPredFormerSegmentor",
        "bevpredformer.models.temporal.DiffGuidedPredFormerTemporal",
        "bevpredformer.models.view_transform.attention.DefAttnVT",
    }
)

# Network configs only hold plain names (modes, model versions...). This leaves out
# OmegaConf interpolations (${...}), paths, URLs and timm's hf-hub:/local-dir: sources.
_PLAIN_NAME = re.compile(r"[\w.\-]*")


def _check_net_config(obj: Any, where: str = "net") -> None:
    """Raise ValueError if a network config could run anything but ALLOWED_TARGETS."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "_target_":
                if not isinstance(v, str) or v not in ALLOWED_TARGETS:
                    raise ValueError(
                        f"{where}._target_ is not an allowed BEVPredFormer class: {v!r}"
                    )
            elif not isinstance(k, str) or k.startswith("_"):
                raise ValueError(f"{where} has a key that is not allowed: {k!r}")
            else:
                _check_net_config(v, f"{where}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check_net_config(v, f"{where}[{i}]")
    elif isinstance(obj, str):
        if not _PLAIN_NAME.fullmatch(obj):
            raise ValueError(f"{where} is not a plain name: {obj!r}")
    elif obj is not None and not isinstance(obj, (bool, int, float)):
        raise ValueError(f"{where} has an unsupported type: {type(obj).__name__}")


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
            Every `_target_` must be in ALLOWED_TARGETS; ValueError otherwise.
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
        if not isinstance(net, dict) or "_target_" not in net:
            raise ValueError("net must be a dict with a `_target_`")
        _check_net_config(net)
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
