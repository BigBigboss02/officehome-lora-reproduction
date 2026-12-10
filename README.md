# Reproducing the OfficeHome LoRA experiments

## Third-party notices

- **CLIP ViT-B/16.** The experiments use a frozen CLIP vision backbone based on the architecture by Radford et al. (ICML 2021), with LAION-2B weights trained using OpenCLIP. The model card lists an MIT license. [Original CLIP paper](https://proceedings.mlr.press/v139/radford21a.html) · [LAION OpenCLIP model card](https://huggingface.co/laion/CLIP-ViT-B-16-laion2B-s34B-b88K)
- **Office-Home.** Training and testing use the dataset introduced by Venkateswara et al. (CVPR 2017), curated by Jose Eusebio. The project page provides the dataset download, citation, and fair-use notice. [Office-Home project page](https://www.hemanthdv.org/officeHomeDataset.html)
- **DomainBed.** The split-seed and dataset conventions in `support/data.py` are adapted from DomainBed. [DomainBed repository](https://github.com/facebookresearch/DomainBed)

<details>
<summary>DomainBed MIT license notice</summary>

The MIT License

Copyright (c) Facebook, Inc. and its affiliates.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

</details>

## Experiment method

This repository reproduces *Revisiting Mixture-of-LoRA Adapters for Domain Generalization: Top-2 Routing and Hierarchical Supervision* by Zhuangfei Gao and Michael Atteh. The method was inspired by Lee et al.'s *Domain Generalization Using Large Pretrained Models With Mixture-of-Adapters* (WACV 2025). The experiments compare a single rank-8 LoRA adapter with a cosine top-2 mixture of four rank-8 LoRA experts, each trained with ordinary or hierarchical cross-entropy (CE). [Lee et al. paper](https://arxiv.org/abs/2310.11031)

## 1. Install the required Python packages

Install Python 3.11 and run the commands below from the repository root in the same PowerShell session. The recorded experiments used Python 3.11.7, PyTorch 2.7.1 with CUDA 12.8, timm 0.8.19.dev0, and an NVIDIA RTX 5080 on Windows.

```powershell
py -3.11 -m venv support/.venv
$py = '.\support\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
```

## 2. Prepare the dataset and base model

1. Download Office-Home and extract it into `datasets/OfficeHomeDataset_10072016/`. That directory should directly contain `Art/`, `Clipart/`, `Product/`, and `Real_World/`. Preserve the original class directories and image names. [Office-Home download](https://www.hemanthdv.org/officeHomeDataset.html#download)
2. Download the pinned OpenCLIP weights to `base_models/open_clip_pytorch_model.bin` and verify their SHA-256. An existing Hugging Face cache under `base_models/hub/` with the same weights also works. [Pinned OpenCLIP checkpoint](https://huggingface.co/laion/CLIP-ViT-B-16-laion2B-s34B-b88K/blob/7288da5a0d6f0b51c4a2b27c624837a9236d0112/open_clip_pytorch_model.bin)

   ```powershell
   curl.exe -fL --retry 3 "https://huggingface.co/laion/CLIP-ViT-B-16-laion2B-s34B-b88K/resolve/7288da5a0d6f0b51c4a2b27c624837a9236d0112/open_clip_pytorch_model.bin" -o .\base_models\open_clip_pytorch_model.bin
   if ($LASTEXITCODE -ne 0) { throw 'OpenCLIP checkpoint download failed' }
   if ((Get-FileHash .\base_models\open_clip_pytorch_model.bin -Algorithm SHA256).Hash -ne '1f16b1274ca25493b1f36225efe81d05f66a3f33c487acd1a07c5ba87920de6f') { throw 'OpenCLIP checkpoint SHA-256 mismatch' }
   ```

Both scripts accept `--data-dir` and `--base-model-dir` if you keep these inputs elsewhere.

## 3. Test the pretrained adapters

```powershell
& $py test.py all --device cuda
```

This evaluates all 16 included checkpoints. It writes per-fold and mean metrics to `evaluation/summary.json` and opens `evaluation/predictions.html` with sample test images, true labels, and predictions. Replace `all` with `single-frozen` or `cosine` to evaluate one adapter family. Add `--no-visualization` for a metrics-only run.

For a quick check, evaluate one batch from the Art fold for each of the four conditions.

```powershell
& $py test.py all --device cuda --fold 0 --max-eval-batches 1 --no-visualization --output-dir evaluation/quick
```

## 4. Train new adapters

Train all four conditions across the four held-out domains. Choose a fresh output directory for each run.

```powershell
& $py train.py all --device cuda --output-dir runs/paper
```

Test the checkpoints produced by that run.

```powershell
& $py test.py all --device cuda --results-dir runs/paper --output-dir evaluation/retrained
```

For a short training check on Art, run `& $py train.py all --quick --device cuda`.

Full training runs 5,001 updates per fold with Adam at a learning rate of 0.00005 and 32 images per source domain per update. Hierarchical CE assigns 20% of the target mass to the other labels in the true class's functional group. Both cosine top-2 conditions add a balancing loss at weight 0.01. Exact retraining can vary with the runtime and hardware.

## Reference results

All four conditions use seed 42, split trial seed 0, and the same frozen OpenCLIP ViT-B/16 classifier. Adapters sit in the combined QKV projection of blocks 10 and 11, using zero-based indices. Each fold trains on the 80% partition of the three source domains, selects a checkpoint using the equally weighted mean source-validation accuracy, and evaluates the held-out domain's 80% partition. Test accuracy and CE use the exact fine label. The mean gives equal weight to each domain.

| Adapter | Training target | Art | Clipart | Product | Real-World | Mean accuracy | Mean test CE |
|---|---|---:|---:|---:|---:|---:|---:|
| Single rank-8 LoRA | CE | 88.41% | 84.02% | 95.86% | 93.86% | **90.54%** | 0.359 |
| Single rank-8 LoRA | Hierarchical CE | 87.28% | 82.56% | 94.76% | 93.43% | **89.51%** | 0.603 |
| Cosine top-2, four rank-8 experts | CE | 89.24% | 83.19% | 96.00% | 93.86% | **90.57%** | 0.371 |
| Cosine top-2, four rank-8 experts | Hierarchical CE | 87.18% | 83.22% | 94.62% | 93.12% | **89.53%** | 0.602 |

The repository includes all 16 selected adapter checkpoints, the shared classifier with its precomputed text embeddings, and the archived split records. The result files contain per-fold metrics and checkpoint hashes. [Single LoRA results](results/single_lora_frozen/summary.json) · [Cosine top-2 results](results/cosine_top2/submission_results.json)
