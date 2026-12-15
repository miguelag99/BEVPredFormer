"""
Export the released checkpoints to the Hugging Face Hub format and, optionally, push them.

For each model of HUB_MODELS this script:
  1. composes the Hydra task config the checkpoint is evaluated (or trained) with,
  2. builds bevpredformer.hub.BEVPredFormerModel from the resolved network config,
  3. loads the `net.*` weights of the Lightning checkpoint (strict for the prediction
     models; the stage-1 backbones only hold part of the network, see below),
  4. saves config.json + model.safetensors + README.md (model card) to
     logs/hub_export/<name>/,
  5. reloads it with BEVPredFormerModel.from_pretrained and checks every tensor against
     the checkpoint,
  6. with --push, uploads the folder to <namespace>/<name> and, with --collection,
     adds it to the BEVPredFormer collection (together with the paper).

The stage-1 backbones (BEVPredFormerSegmentor) were trained without some submodules of the
network built from the config (the temporal module, or the flow head). Their
model.safetensors only holds the checkpoint tensors; the untrained submodules are listed in
the model card and keep their random initialization after from_pretrained.

Usage (inside Docker container):
    uv run scripts/export_to_hub.py                                  # export + verify all
    uv run scripts/export_to_hub.py --models BEVPredFormer-scale05   # a single one
    uv run scripts/export_to_hub.py --push --collection              # also upload (needs HF_TOKEN)
"""

import argparse
import os
from pathlib import Path
from string import Template

import pyrootutils

ROOT = pyrootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from safetensors.torch import load_file, save_file

import bevpredformer.utils  # noqa: F401  (registers the OmegaConf resolvers of the configs)
from bevpredformer.hub import PAPER_URL, REPO_URL, BEVPredFormerModel

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

SCALE03 = "data/augs@data.img_params=scale_0_3"
SCALE1 = "data/augs@data.img_params=scale_1"
SHORT = "experiment=short_range"
SEGMENTOR = "model=BEVPredFormer"

# Submodules of the stage-1 backbones loaded to initialize (and freeze) the stage-2 training.
BACKBONE_KEYS = [
    "net.backbone",
    "net.neck",
    "net.view_transform",
    "net.decoder",
    "net.coord_selector",
    "net.query_gen",
]

# Metrics: nuScenes val, full precision, measured with bevpredformer/val.py on the exported
# weights (ckpt.path=logs/hub_export/<name>/model.safetensors).
HUB_MODELS = {
    "BEVPredFormer-scale05": dict(
        ckpt="checkpoints/effvit_SpUnet_2TripletTST_256_ps4_scale05.ckpt",
        kind="prediction",
        overrides=[],
        title="BEVPredFormer (long range, 448x800 images)",
        description="BEVPredFormer instance prediction model, the main configuration of the paper.",
        setting="long",
        metrics=dict(iou=43.50, vpq=36.17),
    ),
    "BEVPredFormer-scale03": dict(
        ckpt="checkpoints/effvit_SpUnet_2TripletTST_256_ps4_scale03.ckpt",
        kind="prediction",
        overrides=[SCALE03],
        title="BEVPredFormer (long range, 224x480 images)",
        description="BEVPredFormer instance prediction model with low resolution input images.",
        setting="long",
        metrics=dict(iou=40.96, vpq=34.12),
    ),
    "BEVPredFormer-scale05-short": dict(
        ckpt="checkpoints/effvit_SpUnet_2TripletTST_256_ps4_scale05_short_range.ckpt",
        kind="prediction",
        overrides=[SHORT],
        title="BEVPredFormer (short range, 448x800 images)",
        description="BEVPredFormer instance prediction model for the short range setting.",
        setting="short",
        metrics=dict(iou=64.10, vpq=55.46),
    ),
    "BEVPredFormer-Backbone-scale05": dict(
        ckpt="checkpoints/BEVPredformer_Backbone_effvitL2_05.ckpt",
        kind="backbone",
        overrides=[SEGMENTOR],
        title="BEVPredFormer stage-1 backbone (long range, 448x800 images)",
        description=(
            "Stage-1 BEV segmentation backbone of BEVPredFormer, used to initialize the "
            "prediction model (BEVPredFormer-scale05)."
        ),
        setting="long",
    ),
    "BEVPredFormer-Backbone-scale03": dict(
        ckpt="checkpoints/BEVPredformer_Backbone_effvitL2_03.ckpt",
        kind="backbone",
        overrides=[SEGMENTOR, SCALE03],
        title="BEVPredFormer stage-1 backbone (long range, 224x480 images)",
        description=(
            "Stage-1 BEV segmentation backbone of BEVPredFormer, used to initialize the "
            "prediction model (BEVPredFormer-scale03)."
        ),
        setting="long",
    ),
    "BEVPredFormer-Backbone-scale1": dict(
        ckpt="checkpoints/BEVPredformer_Backbone_effvitL2_1.ckpt",
        kind="backbone",
        overrides=[SEGMENTOR, SCALE1],
        title="BEVPredFormer stage-1 backbone (long range, 640x1600 images)",
        description=(
            "Stage-1 BEV segmentation backbone of BEVPredFormer with full resolution input "
            "images (input resolution study of the paper)."
        ),
        setting="long",
    ),
    "BEVPredFormer-Backbone-scale05-short": dict(
        ckpt="checkpoints/BEVPredformer_Backbone_effvitL2_05_short_range.ckpt",
        kind="backbone",
        overrides=[SEGMENTOR, SHORT],
        title="BEVPredFormer stage-1 backbone (short range, 448x800 images)",
        description=(
            "Stage-1 BEV segmentation backbone of BEVPredFormer, used to initialize the "
            "prediction model (BEVPredFormer-scale05-short)."
        ),
        setting="short",
    ),
}

SETTINGS = {
    "long": "100 m x 100 m BEV grid at 0.5 m/cell (200 x 200)",
    "short": "30 m x 30 m BEV grid at 0.15 m/cell (200 x 200)",
}

COLLECTION_TITLE = "BEVPredFormer"
# The Hub limits collection descriptions to 150 characters.
COLLECTION_DESC = (
    "BEVPredFormer (Sensors 2026): spatio-temporal attention for camera-only BEV instance "
    "prediction. nuScenes checkpoints."
)


def compose_cfg(overrides):
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
        return compose(config_name="val", overrides=overrides)


def _check_no_local_paths(obj, where="config"):
    """Refuse configs that would publish a local absolute path in config.json."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_no_local_paths(v, f"{where}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_no_local_paths(v, f"{where}[{i}]")
    elif isinstance(obj, str) and obj.startswith("/"):
        raise ValueError(f"{where} is a local path ({obj}), not publishable")


def build_init_kwargs(cfg):
    kwargs = dict(
        net=OmegaConf.to_container(cfg.model.net, resolve=True),
        grid=OmegaConf.to_container(cfg.data.grid, resolve=True),
        img_params=OmegaConf.to_container(cfg.data.img_params, resolve=True),
        temporal_kwargs=OmegaConf.to_container(cfg.model.temporal_kwargs, resolve=True),
        postproc_kwargs=OmegaConf.to_container(cfg.model.postproc_kwargs, resolve=True),
    )
    _check_no_local_paths(kwargs)
    return kwargs


def untrained_submodules(model_keys, missing):
    """Shortest key prefixes whose tensors are all missing from the checkpoint."""
    # torch never reports BatchNorm `num_batches_tracked` buffers as missing.
    model_keys = [k for k in model_keys if not k.endswith("num_batches_tracked")]
    missing = set(missing)
    groups = set()
    for k in missing:
        parts = k.split(".")
        for i in range(2, len(parts) + 1):
            prefix = ".".join(parts[:i])
            if all(m in missing for m in model_keys if m == prefix or m.startswith(prefix + ".")):
                groups.add(prefix)
                break
    return sorted(groups)


def _cli(overrides):
    return "".join(f" {o}" for o in overrides)


def render_card(spec, init_kwargs, repo_id, untrained):
    template = Template((ROOT / "scripts" / "hub_model_card.md").read_text())
    final_dim = "x".join(str(d) for d in init_kwargs["img_params"]["final_dim"])
    task_overrides = [o for o in spec["overrides"] if o != SEGMENTOR]

    if spec["kind"] == "prediction":
        stage = "stage-2 instance prediction model (full network)."
        post = init_kwargs["postproc_kwargs"]
        extra_details = (
            f"- **Instance post-processing:** NMS kernel {post.get('nms_kernel_size')}, "
            f"confidence threshold {post.get('conf_threshold')}\n"
            "  (stored in `config.json`, `postproc_kwargs`).\n"
        )
        m = spec["metrics"]
        if m is None:
            metrics = f"See the [paper]({PAPER_URL}) for the results."
        else:
            metrics = (
                "| Setting | IoU | VPQ |\n|---|:---:|:---:|\n"
                f"| {spec['setting'].capitalize()} range | {m['iou']:.2f} | {m['vpq']:.2f} |"
            )
        usage = (
            "Load the model in Python:\n\n"
            "```python\n"
            "from bevpredformer.hub import BEVPredFormerModel\n\n"
            f'model = BEVPredFormerModel.from_pretrained("{repo_id}").cuda().eval()\n'
            "out = model(imgs, rots, trans, intrins, bev_aug, egoTin_to_seq,\n"
            "            future_egomotion=future_egomotion)\n"
            '# out["bev"]: "binimg" (segmentation), "centerness", "offsets", "flow", each (B, T, C, H, W)\n'
            "```\n\n"
            "Evaluate it on nuScenes val with the repository scripts (weights downloaded from the Hub):\n\n"
            "```bash\n"
            f"uv run python bevpredformer/val.py ckpt.path=hf://{repo_id}{_cli(task_overrides)}\n"
            "```"
        )
    else:
        stage = (
            "stage-1 BEV segmentation backbone (present frame). It initializes the image "
            "encoder, view transform and BEV encoder of the stage-2 prediction model."
        )
        extra_details = (
            "- **Not trained in this checkpoint** (random initialization after "
            "`from_pretrained`): " + ", ".join(f"`{g}`" for g in untrained) + ".\n"
        )
        metrics = (
            "Stage-1 weights, not evaluated for instance prediction. "
            f"See the [paper]({PAPER_URL}) for the results of the prediction models."
        )
        load = ",".join(BACKBONE_KEYS)
        usage = (
            "Initialize (and freeze) the stage-2 prediction training with these weights:\n\n"
            "```bash\n"
            f"uv run python bevpredformer/train.py ckpt.path=hf://{repo_id}{_cli(task_overrides)} \\\n"
            f'    "ckpt.model.load=[{load}]" \\\n'
            f'    "ckpt.model.freeze=[{load}]"\n'
            "```\n\n"
            "Or load the segmentation network in Python:\n\n"
            "```python\n"
            "from bevpredformer.hub import BEVPredFormerModel\n\n"
            f'model = BEVPredFormerModel.from_pretrained("{repo_id}")\n'
            "```"
        )

    return template.substitute(
        title=spec["title"],
        description=spec["description"],
        repo_url=REPO_URL,
        paper_url=PAPER_URL,
        stage=stage,
        setting=SETTINGS[spec["setting"]],
        final_dim=final_dim,
        extra_details=extra_details,
        metrics=metrics,
        usage=usage,
    )


def export(name, spec, out_root, namespace):
    print(f"\n=== {name} ===")
    repo_id = f"{namespace}/{name}"
    cfg = compose_cfg([f"ckpt.path={spec['ckpt']}", *spec["overrides"]])
    init_kwargs = build_init_kwargs(cfg)

    model = BEVPredFormerModel(**init_kwargs)
    state_dict = torch.load(ROOT / spec["ckpt"], map_location="cpu")["state_dict"]
    net_sd = {k: v for k, v in state_dict.items() if k.startswith("net.")}
    dropped = sorted(k for k in state_dict if not k.startswith("net."))

    strict = spec["kind"] == "prediction"
    res = model.load_state_dict(net_sd, strict=strict)
    assert not res.unexpected_keys, f"Unexpected keys: {res.unexpected_keys[:5]}"
    untrained = untrained_submodules(list(model.state_dict()), res.missing_keys)
    print(f"Loaded {len(net_sd)} tensors; dropped non-network keys: {dropped}")
    if untrained:
        print(f"Untrained submodules (not in the checkpoint): {untrained}")

    out_dir = out_root / name
    model.save_pretrained(out_dir)
    if untrained:
        # Publish only the trained tensors of the checkpoint.
        save_file(
            {k: v.contiguous() for k, v in net_sd.items()},
            str(out_dir / "model.safetensors"),
            metadata={"format": "pt"},
        )
    (out_dir / "README.md").write_text(render_card(spec, init_kwargs, repo_id, untrained))

    assert set(load_file(str(out_dir / "model.safetensors"))) == set(net_sd), "Key mismatch in export"
    reloaded = BEVPredFormerModel.from_pretrained(out_dir)
    re_sd = reloaded.state_dict()
    if strict:
        assert set(re_sd) == set(net_sd), "Key mismatch after reload"
    for k, v in net_sd.items():
        assert torch.equal(re_sd[k], v), f"Tensor mismatch after reload: {k}"
    print(f"Verified {len(net_sd)} tensors -> {out_dir}")
    return repo_id, out_dir


def push(repo_id, out_dir, collection_slug):
    from huggingface_hub import HfApi, add_collection_item

    api = HfApi()
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        repo_id=repo_id, folder_path=out_dir, commit_message="Upload BEVPredFormer checkpoint"
    )
    print(f"Pushed https://huggingface.co/{repo_id}")
    if collection_slug:
        add_collection_item(collection_slug, item_id=repo_id, item_type="model", exists_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", nargs="+", default=list(HUB_MODELS), choices=list(HUB_MODELS))
    parser.add_argument("--namespace", default="miguelag99")
    parser.add_argument("--out", default=str(ROOT / "logs" / "hub_export"))
    parser.add_argument("--push", action="store_true", help="Upload to the Hub")
    parser.add_argument(
        "--collection", action="store_true", help="Add to the BEVPredFormer collection"
    )
    args = parser.parse_args()

    collection_slug = None
    if args.push and args.collection:
        from huggingface_hub import (
            add_collection_item,
            create_collection,
            update_collection_metadata,
        )

        collection = create_collection(
            title=COLLECTION_TITLE, description=COLLECTION_DESC, exists_ok=True
        )
        collection_slug = collection.slug
        update_collection_metadata(collection_slug, description=COLLECTION_DESC)
        add_collection_item(
            collection_slug, item_id="2604.02930", item_type="paper", exists_ok=True
        )
        print(f"Collection: https://huggingface.co/collections/{collection_slug}")

    for name in args.models:
        repo_id, out_dir = export(name, HUB_MODELS[name], Path(args.out), args.namespace)
        if args.push:
            push(repo_id, out_dir, collection_slug)


if __name__ == "__main__":
    main()
