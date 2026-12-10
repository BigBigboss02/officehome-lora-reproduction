# Reproducing the OfficeHome LoRA experiments

## Third-party notices

- **CLIP ViT-B/16.** The experiments use a frozen CLIP vision backbone based on the architecture by Radford et al. (ICML 2021), with LAION-2B weights trained using OpenCLIP. The model card lists an MIT license. [Original CLIP paper](https://proceedings.mlr.press/v139/radford21a.html) · [LAION OpenCLIP model card](https://huggingface.co/laion/CLIP-ViT-B-16-laion2B-s34B-b88K)
- **Office-Home.** Training and testing use the dataset introduced by Venkateswara et al. (CVPR 2017), curated by Jose Eusebio. The project page provides the dataset download, citation, and fair-use notice. [Office-Home project page](https://www.hemanthdv.org/officeHomeDataset.html)
- **DomainBed.** The split-seed and dataset conventions in `support/data.py` are adapted from DomainBed. [DomainBed repository](https://github.com/facebookresearch/DomainBed)
- **Lee et al. (WACV 2025).** Their *Mixture-of-Adapters* paper inspired the method used in these experiments. The experiments in this demonstrative repository are fully based on my own implementation. I used the authors’ code majorly during the early exploration stage of the project.  [Lee et al. paper](https://arxiv.org/abs/2310.11031)

<details>
<summary>DomainBed MIT license notice</summary>

The MIT License

Copyright (c) Facebook, Inc. and its affiliates.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

</details>

## Experiment method

This repository revised *Revisiting Mixture-of-LoRA Adapters for Domain Generalization: Top-2 Routing and Hierarchical Supervision* by Zhuangfei Gao. The method was inspired by Lee et al.'s *Domain Generalization Using Large Pretrained Models With Mixture-of-Adapters* (WACV 2025). The experiments compare a single rank-8 LoRA adapter with a cosine top-2 mixture of four rank-8 LoRA experts, each trained with ordinary or hierarchical cross-entropy (CE). [Lee et al. paper](https://arxiv.org/abs/2310.11031)

## 1. Install the required Python packages

Open the repository folder in VS Code, then select **Terminal → New Terminal** and use a PowerShell terminal. Run the commands from the repository root, where `train.py`, `test.py`, and `requirements.txt` are located. The recorded experiments used Python 3.11.7, PyTorch 2.7.1 with CUDA 12.8, timm 0.8.19.dev0, and an NVIDIA RTX 5080 on Windows.

With Python 3.11 installed, create the environment and install the packages.

```powershell
py -3.11 -m venv support/.venv
.\support\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If `py -3.11` cannot find your installation, use the full path to your Python 3.11 executable in the first command, for example `& 'C:\path\to\Python311\python.exe' -m venv support/.venv`. To reuse an existing Python 3.11 environment, use its `python.exe` path in the install, test, and train commands.

## 2. Prepare the dataset and base model

1. Download Office-Home and extract it into `datasets/OfficeHomeDataset_10072016/`. That directory should directly contain `Art/`, `Clipart/`, `Product/`, and `Real_World/`. Preserve the original class directories and image names. [Office-Home download](https://www.hemanthdv.org/officeHomeDataset.html#download)
2. Use Git and Git LFS to save the pinned OpenCLIP checkpoint as `base_models\open_clip_pytorch_model.bin`. Run `git lfs version` to confirm Git LFS is installed, then paste the block below into the VS Code PowerShell terminal. If you already have the verified file at that path, continue to step 3. [Git LFS](https://git-lfs.com/) · [Pinned OpenCLIP checkpoint](https://huggingface.co/laion/CLIP-ViT-B-16-laion2B-s34B-b88K/blob/7288da5a0d6f0b51c4a2b27c624837a9236d0112/open_clip_pytorch_model.bin)

   ```powershell
   $modelSource = Join-Path ([IO.Path]::GetTempPath()) ('officehome-openclip-' + [guid]::NewGuid().ToString('N'))
   git clone --no-checkout https://huggingface.co/laion/CLIP-ViT-B-16-laion2B-s34B-b88K $modelSource
   if ($LASTEXITCODE -ne 0) { throw 'OpenCLIP repository clone failed' }

   git -C $modelSource lfs install --local --skip-repo
   if ($LASTEXITCODE -ne 0) { throw 'Git LFS setup failed' }
   git -C $modelSource checkout 7288da5a0d6f0b51c4a2b27c624837a9236d0112 -- .gitattributes open_clip_pytorch_model.bin
   if ($LASTEXITCODE -ne 0) { throw 'OpenCLIP checkpoint download failed' }

   $downloadedModel = Join-Path $modelSource 'open_clip_pytorch_model.bin'
   $expectedHash = '1f16b1274ca25493b1f36225efe81d05f66a3f33c487acd1a07c5ba87920de6f'
   if ((Get-FileHash -LiteralPath $downloadedModel -Algorithm SHA256).Hash -ne $expectedHash) { throw 'OpenCLIP checkpoint SHA-256 mismatch' }
   Move-Item -LiteralPath $downloadedModel -Destination .\base_models\open_clip_pytorch_model.bin -ErrorAction Stop
   ```

   Git downloads the model file from the specified revision into a temporary folder. The last command moves the verified file into `base_models\`.

Both scripts accept `--data-dir` and `--base-model-dir` if you keep these inputs elsewhere.

## 3. Test the pretrained adapters

My 16 trained adapter checkpoints are saved in [`results/`](results/), and the results of my full test run are saved in [`evaluation/`](evaluation/).

The command below recomputes all four methods and overwrites matching reports in `evaluation/`. To verify from scratch, delete the saved reports first. To keep a separate run, add `--output-dir evaluation/reviewer-run`.

```powershell
.\support\.venv\Scripts\python.exe test.py all --device cuda --base-model-dir .\base_models\open_clip_pytorch_model.bin
```

See [summary.json](evaluation/summary.json) for the metrics and [summary.png](evaluation/summary.png) for the accuracy chart. Use `single-frozen` or `cosine` in place of `all` for one adapter family.

For a one-batch check on Art, run the following.

```powershell
.\support\.venv\Scripts\python.exe test.py all --device cuda --base-model-dir .\base_models\open_clip_pytorch_model.bin --fold 0 --max-eval-batches 1 --no-visualization --output-dir evaluation/quick
```

## 4. Train new adapters

**Allow roughly 25–30 hours on one NVIDIA RTX 5080 for the full training run across all four methods and four held-out domains. This estimate is based on recorded run timings and varies with data loading and validation.**

Train all four conditions across the four held-out domains. Choose a fresh output directory for each run.

```powershell
.\support\.venv\Scripts\python.exe train.py all --device cuda --output-dir runs/paper
```

Test the checkpoints produced by that run.

```powershell
.\support\.venv\Scripts\python.exe test.py all --device cuda --results-dir runs/paper --output-dir evaluation/retrained
```

For a short training check on Art, run `.\support\.venv\Scripts\python.exe train.py all --quick --device cuda`.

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
