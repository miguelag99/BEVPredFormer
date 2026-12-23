# BEVPredFormer Changelog

- **v2.1.0** (12-2026)
  - Checkpoints published on the Hugging Face Hub (safetensors), one repo per model, in the BEVPredFormer collection linked to the paper.
  - Added `bevpredformer.hub.BEVPredFormerModel` (`PyTorchModelHubMixin`): `from_pretrained` builds the
    network from the `config.json` of the Hub repo, without Hydra.
  - `ckpt.path` accepts `hf://<repo_id>[@<revision>]` and local `.safetensors` files.
  - Added `scripts/export_to_hub.py` to export, verify and upload the checkpoints.
  - Security: `BEVPredFormerModel.from_pretrained` only builds an allow-list of BEVPredFormer classes from
    the repo's `config.json`, and `sa_mode` / `attn_type` are no longer evaluated. Before, an untrusted Hub
    repo could run arbitrary code when loaded. Only installs from `main` were affected, no tagged release.
    Same issue as in TGRIP ([GHSA-wm87-3r8r-2fjp](https://github.com/miguelag99/TGRIP/security/advisories/GHSA-wm87-3r8r-2fjp)).
- **v2.0.0** (09-2026)
  - Upgrade to PyTorch 2.8 + CUDA 12.9, Lightning 2.5 and torchmetrics 1.8 (codebase synced with TGRIP).
  - Environment managed with uv (`pyproject.toml` + `uv.lock`); Docker image based on CUDA 12.9 / Ubuntu 24.04.
  - Multi-Scale Deformable Attention op with fp16/bf16 support (`trainer.precision=bf16-mixed`).
  - Removed unused sparse grid sample op (`ops/gs`) and `GridSampleVT`.
  - Default `min_visibility` set to 2 in data configs.
  - Instance post-processing from TGRIP: centerness added to the center scores, configurable `conf_threshold` and `nms_kernel_size` (`model.postproc_kwargs`).
  - VPQ is computed only over the valid (visible) region, as in TGRIP.
  - Model fixes from TGRIP: the view transform now rebinds its running query, so `n_layers` actually stacks. The released checkpoints only ever used their last layer, so the defaults move to `n_layers: 1`; convert existing checkpoints with `scripts/migrate_checkpoint.py`.
  - Dropped branches that never received a gradient (EfficientViT stage 4, sparse encoder projection shortcuts), so DDP no longer needs `find_unused_parameters`.
- **v1.1.0** (07-2025)
  - Multiple validation and plotting scripts.
  - Uploaded BEVPredFormer weights.
- **v1.0.0** (06-2025)
  - Initial release of BEVPredFormer.
