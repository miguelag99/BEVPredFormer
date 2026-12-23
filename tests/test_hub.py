import builtins
import json

import pyrootutils
import pytest
import torch
from omegaconf import OmegaConf
from safetensors.torch import save_file

from bevpredformer.hub import BEVPredFormerModel, _check_net_config
from bevpredformer.models.view_transform import DefAttnVT

# Puts the repo root on sys.path, for `scripts` and the resolvers of `hydra_plugins`.
pyrootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from scripts.export_to_hub import HUB_MODELS, compose_cfg  # noqa: E402

PREDICTOR = "bevpredformer.models.predictor.BEVPredFormerPredictor"


@pytest.fixture
def calls():
    """Records calls made by a payload that manages to run."""
    builtins._bevpredformer_calls = []
    yield builtins._bevpredformer_calls
    del builtins._bevpredformer_calls


@pytest.mark.parametrize(
    "net",
    [
        {"_target_": "builtins._bevpredformer_calls.append", "_args_": ["ran"]},
        {"_target_": PREDICTOR, "heads": {"_target_": "builtins._bevpredformer_calls.append"}},
        {"_target_": PREDICTOR, "heads": [{"a": [{"_target_": "os.getcwd"}]}]},
        {"_target_": PREDICTOR + "x"},
        {"_target_": "${oc.env:HOME}"},
        {"_target_": PREDICTOR, "_args_": [1]},
        {"_target_": PREDICTOR, "in_c": "${oc.env:HOME}"},
        {"_target_": "bevpredformer.models.img_encoder.EfficientVit", "version": "hf-hub:a/b"},
        {
            "_target_": "bevpredformer.models.view_transform.attention.DefAttnVT",
            "sa_mode": "_bevpredformer_calls.append('ran')",
        },
        {"no_target": 1},
        "os.getcwd",
    ],
)
def test_from_pretrained_rejects_untrusted_config(tmp_path, calls, net):
    # config.json is written by the author of the Hub repo: loading it must not run code.
    (tmp_path / "config.json").write_text(json.dumps({"net": net}))
    save_file({"x": torch.zeros(1)}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError):
        BEVPredFormerModel.from_pretrained(tmp_path)
    assert calls == []


def test_sa_mode_is_not_evaluated(calls):
    with pytest.raises(ValueError):
        DefAttnVT({}, {}, n_layers=1, sa_mode="_bevpredformer_calls.append('ran') or dict")
    assert calls == []


@pytest.mark.parametrize("name", list(HUB_MODELS))
def test_released_configs_are_allowed(name):
    # The configs exported by scripts/export_to_hub.py must keep loading.
    cfg = compose_cfg(["ckpt.path=null", *HUB_MODELS[name]["overrides"]])
    _check_net_config(OmegaConf.to_container(cfg.model.net, resolve=True))
