# Reproducing the OfficeHome LoRA experiments

Code and selected checkpoints for *Revisiting Mixture-of-LoRA Adapters for Domain Generalization: Top-2 Routing and Hierarchical Supervision* by Zhuangfei Gao and Michael Atteh.

| Adapter | Training target | Art | Clipart | Product | Real-World | Mean accuracy | Mean test CE |
|---|---|---:|---:|---:|---:|---:|---:|
| Single rank-8 LoRA | CE | 88.41% | 84.02% | 95.86% | 93.86% | **90.54%** | 0.359 |
| Single rank-8 LoRA | Hierarchical CE | 87.28% | 82.56% | 94.76% | 93.43% | **89.51%** | 0.603 |
| Cosine top-2, four rank-8 experts | CE | 89.24% | 83.19% | 96.00% | 93.86% | **90.57%** | 0.371 |
| Cosine top-2, four rank-8 experts | Hierarchical CE | 87.18% | 83.22% | 94.62% | 93.12% | **89.53%** | 0.602 |

All four conditions use seed 42, split trial seed 0, and the same frozen OpenCLIP ViT-B/16 classifier. Adapters sit in the combined QKV projection of blocks 10 and 11, using zero-based indices. Each fold trains on the 80% partition of the three source domains, selects a checkpoint using the equally weighted mean source-validation accuracy, and evaluates the held-out domain's 80% partition. Test accuracy and CE use the exact fine label. The mean gives equal weight to each domain.

The repository includes all 16 selected adapter checkpoints, the shared classifier with its precomputed text embeddings, and the archived split records. The two machine-readable result files contain per-fold metrics and checkpoint hashes. [Single LoRA](results/single_lora_frozen/summary.json) · [Cosine top-2](results/cosine_top2/submission_results.json)

## Set up

The recorded environment used Python 3.11.7, PyTorch 2.7.1 with CUDA 12.8, timm 0.8.19.dev0, and an NVIDIA RTX 5080 on Windows. Run these PowerShell commands from the repository root.

```powershell
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
```

1. Download Office-Home from its project page. Extract the images into `datasets/OfficeHomeDataset_10072016/` with `Art/`, `Clipart/`, `Product/`, and `Real_World/` as direct subdirectories. Preserve the original image names and class directories. [Office-Home download](https://www.hemanthdv.org/officeHomeDataset.html)
2. Save the pinned LAION-2B OpenCLIP weights as `base_models/open_clip_pytorch_model.bin`. The provided commands verify the SHA-256. An existing Hugging Face cache inside `base_models/hub/` also works. [Pinned OpenCLIP checkpoint](https://huggingface.co/laion/CLIP-ViT-B-16-laion2B-s34B-b88K/blob/7288da5a0d6f0b51c4a2b27c624837a9236d0112/open_clip_pytorch_model.bin)

```powershell
curl.exe -fL --retry 3 "https://huggingface.co/laion/CLIP-ViT-B-16-laion2B-s34B-b88K/resolve/7288da5a0d6f0b51c4a2b27c624837a9236d0112/open_clip_pytorch_model.bin" -o .\base_models\open_clip_pytorch_model.bin
if ((Get-FileHash .\base_models\open_clip_pytorch_model.bin -Algorithm SHA256).Hash -ne '1f16b1274ca25493b1f36225efe81d05f66a3f33c487acd1a07c5ba87920de6f') { throw 'OpenCLIP checkpoint SHA-256 mismatch' }
```

The dataset and backbone are local inputs. Use `--data-dir` and `--base-model-dir` if you store them elsewhere.

## Evaluate the included checkpoints

```powershell
& $py test.py all --device cuda
```

The command evaluates all 16 checkpoints and writes the fold and mean metrics to `evaluation/summary.json`. Use `single-frozen` or `cosine` to evaluate one pair. Add `--fold 0 --max-eval-batches 1 --output-dir evaluation/quick` for a partial check on Art.

## Train the paper experiments

```powershell
& $py train.py all --device cuda --output-dir runs/paper
& $py test.py all --device cuda --results-dir runs/paper --output-dir evaluation/retrained
```

Full training runs 5,001 updates per fold with Adam at a constant learning rate of 0.00005, using 32 images per source domain per update. Hierarchical CE assigns 20% of the target mass to the other labels in the true class's functional group. Both top-2 arms add the same balancing loss at weight 0.01. To check training on one fold with a few updates, run `train.py all --quick --device cuda`. Exact retraining can vary with the runtime and hardware.

## Upstream sources

The adapter experiment builds on Lee et al.'s Mixture-of-Adapters methodology. The OfficeHome split seeds and ordering follow DomainBed conventions. [Mixture-of-Adapters paper](https://openaccess.thecvf.com/content/WACV2025/html/Lee_Domain_Generalization_using_Large_Pretrained_Models_with_Mixture-of-Adapters_WACV_2025_paper.html) · [DomainBed](https://github.com/facebookresearch/DomainBed) · [Third-party license notice](THIRD_PARTY_NOTICES.md)
