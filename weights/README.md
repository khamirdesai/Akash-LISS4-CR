# Model weights

**All weights are on Hugging Face: [`khamirdesai/Akash-LISS4-CR-models`](https://huggingface.co/khamirdesai/Akash-LISS4-CR-models)**,
in safetensors with a one-call loader. This folder keeps their provenance: `liss4_equal_budget/<model>.json` is each
fine-tune's training log and `SHA256SUMS.txt` the checksums of the original `.pt` files.
`load("liss4_equal_budget/<model>")` on the Hub gives the same networks, verified tensor for tensor and re-scored on the
benchmark to four decimals.

## `liss4_equal_budget/`: the equal-budget LISS-IV fine-tunes (Table 2, middle block)

Each of the four re-implemented methods (DSen2-CR, GLF-CR, UnCRtainTS, DiffCR; our re-implementations,
not the authors' code or weights) and our FusionNet backbone starts from its own SEN12MS-CR checkpoint
(archive `09_deliverables/main/runs__<model>__best.pt`) and is fine-tuned by `code/finetune_pre.py` for
1,000 iterations, batch 4, 128 px crops, AdamW at 1e-4 with cosine decay, on one pre-drawn sample stream,
with its own loss. `<model>.json` is each run's training log.

| File | Model | Table 2 PSNR | Size |
|---|---|---|---|
| `dsen2cr.pt` | DSen2-CR | 30.38 dB | 15 MB |
| `glfcr.pt` | GLF-CR | 30.71 dB | 30 MB |
| `uncrtaints.pt` | UnCRtainTS | 30.71 dB | 30 MB |
| `diffcr.pt` | DiffCR | 29.74 dB | 35 MB |
| `fusionnet.pt` | FusionNet (ours) | 31.20 dB | 265 MB |

Download from the Hub:

```python
from huggingface_hub import hf_hub_download
path = hf_hub_download("khamirdesai/Akash-LISS4-CR-models", "liss4_equal_budget/fusionnet.safetensors")
```

Load: `torch.load("<model>.pt", map_location="cpu", weights_only=True)` returns the state dict. The
networks are built exactly as `code/finetune_pre.py` builds them: the baselines by `build_model` in the
archive's `09_deliverables/main/sota_baselines.py`, FusionNet by the SEN12MS-CR trainer's own `crlib`
(`FusionNet(opt_ch=3, encoder="convnext_small", cloud_head=True)`).

## The release cascade and the other checkpoints

These are in the project archive on Hugging Face,
[`khamirdesai/Akash-LISS4-CR-archive`](https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR-archive):

| Checkpoint | Use |
|---|---|
| `05_isro_experiments/experiments/MODELS/stage1_cloud_R44_coarsesar.pt` | Release Stage 1 (FusionNet R44) |
| `05_isro_experiments/experiments/MODELS/stage2_dehaze_cloudguided.pt` | Release DehazeNet2 (3.41M parameters) |
| `05_isro_experiments/experiments/MODELS/baseline_R35.pt` | Warm-start (Table 2) |
| `05_isro_experiments/experiments/MODELS/stage1_cloud_R46_chroma10.pt` | Texture-tuned development checkpoint of Figures 1 and 8 |
| `09_deliverables/main/runs__{fusionnet,bridge,dsen2cr,glfcr,uncrtaints,diffcr}__best.pt` | SEN12MS-CR checkpoints (Table 3) |

Weights trained on LISS-IV data fall under `DATA_LICENSE.md` (non-commercial use, "Source: NRSC, ISRO/DOS").
