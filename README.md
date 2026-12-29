# DFA-16: Recovering Detection Accuracy Lost to Underwater Image Enhancement

Official repository for the manuscript **"Recovering Detection Accuracy Lost to Underwater Image Enhancement with a Lightweight Feature Adapter"** by **Arnav Saxena** (`Centre of Artificial Intelligence and Machine Learning (CAIML), SKUAST-K`).

Pretrained underwater image enhancers are optimized for human perceptual appearance rather than downstream machine perception. Placing a frozen **Shallow-UWnet** enhancer (`219,456` parameters) ahead of a raw-trained **YOLOv8n** detector drops COCO-style average precision (AP) on **DUO** from **63.9 to 31.0**.

**DFA-16** is a **2,128-parameter** pointwise ($1 \times 1$) residual bottleneck adapter ($64 \to 16 \to 64$ with ReLU and zero-initialized output projection $W_2$) inserted via a forward hook immediately before Shallow-UWnet's final $64 \to 3$ output convolution:

$$F' = F + W_2\,\sigma(W_1 F)$$

Keeping both the upstream enhancer and downstream detector completely frozen, only DFA-16 is updated using the frozen detector's loss regularized by an $L_1$ pixel-fidelity penalty weighted by $\lambda$:

$$\mathcal{L}(\theta) = \mathcal{L}_{\mathrm{det}}\big(D(\hat{y}_\theta), Y\big) + \lambda\,\frac{1}{3HW}\big\|\hat{y}_\theta - y_{\mathrm{ref}}\big\|_1$$

---

## Architecture & Pipeline

![Overview of the DFA-16 pipeline and training flow](figs/fig_arch.png)

![Detailed schematic of the DFA-16 residual bottleneck block](figs/fig_adapter.png)

---

## Key Results

### 1. DUO Benchmark Recovery & Accuracy-Fidelity Trade-off ($\lambda$)

At $\lambda = 1$, DFA-16 restores YOLOv8n test accuracy on DUO (`1,111` test images) from **31.0 to 62.9 +/- 0.1 AP** across 3 seeds, finishing within **1.0 AP** of raw detection (`63.9`) and **+1.6 AP** above a $256 \times 256$ resize-only control (`61.2`).

![Effect of fidelity weight lambda on DUO test AP for YOLOv8n](figs/fig_lambda.png)

| Method | AP | AP50 | AP75 | Notes |
|---|---:|---:|---:|---|
| Raw images | 63.9 | 83.9 | 71.3 | Baseline (unmodified detector) |
| Resize-only control ($256 \times 256$) | 61.2 | 82.1 | 69.1 | Resampling control |
| CLAHE ($256 \times 256$) | 50.7 | 72.8 | 58.3 | Classical heuristic baseline |
| Gray-world ($256 \times 256$) | 34.5 | 50.6 | 39.5 | Classical heuristic baseline |
| Frozen Shallow-UWnet | 31.0 | 44.7 | 35.9 | Unadapted enhancer |
| **DFA-16, $\lambda=0$ (3 seeds)** | **63.2 +/- 0.1** | 83.4 +/- 0.1 | 70.9 +/- 0.0 | Unconstrained recovery |
| **DFA-16, $\lambda=1$ (3 seeds)** | **62.9 +/- 0.1** | 83.1 +/- 0.2 | 70.7 +/- 0.1 | Default accuracy-fidelity balance |
| DFA-16, $\lambda=3$ (3 seeds) | 62.1 +/- 0.1 | 82.4 +/- 0.0 | 70.2 +/- 0.2 | Stronger fidelity constraint |
| DFA-16, $\lambda=10$ (3 seeds) | 57.6 +/- 0.2 | 77.6 +/- 0.1 | 65.2 +/- 0.3 | Tight fidelity constraint |

### 2. Qualitative Detections

DFA-16 moderates the yellow-brown color cast introduced by the unadapted enhancer and restores bounding-box localization close to the raw feed.

![Qualitative YOLOv8n detections across raw, frozen enhancer, and DFA-16](figs/fig_qualitative.png)

### 3. Zero-Shot Cross-Detector Transfer (DUO Test, $\lambda=1$)

Without retraining, the **YOLOv8n-trained** DFA-16 adapter transfers directly to unseen YOLO detectors, recovering **19.9 to 30.0 AP**:

![Detection AP across four YOLO detectors under raw, frozen-enhancer, and zero-shot adapted inputs](figs/fig_transfer.png)

* **YOLOv8n:** `31.0 -> 62.9 +/- 0.1` (`+31.8` recovered vs. `63.9` raw)
* **YOLO11s:** `32.8 -> 62.9 +/- 0.1` (`+30.0` recovered vs. `64.4` raw)
* **YOLO11n:** `37.9 -> 57.8 +/- 0.1` (`+19.9` recovered vs. `58.6` raw)
* **YOLO26n:** `30.4 -> 57.8 +/- 0.1` (`+27.3` recovered vs. `58.9` raw)

### 4. Cross-Dataset Generalization (Deduplicated RUOD-4, 336 Test Images)

* **Zero-shot cross-dataset (DUO detector + DUO adapter):** `25.6 -> 37.2 AP` (recovering **11.6 of 12.3** lost AP vs. `37.9` raw).
* **In-domain RUOD-4 detector:** Both the in-domain RUOD-4 adapter and the original DUO-trained adapter match raw detection at **58.1 AP** (vs. `57.8` raw and `44.1` unadapted).

### 5. Component Complexity & Standalone Inference Speed (RTX 4060 Laptop GPU)

![Standalone mean inference latency per frame across four YOLO detectors](figs/fig_latency.png)

* **DFA-16 adapter:** **2,128** parameters, **0.27 GFLOPs** (at $256 \times 256$), **<= 1.1 ms** overhead.
* **Frozen Shallow-UWnet:** **219,456** parameters, **43.3 GFLOPs** (~83% of pipeline FLOPs), **+4.8 ms** latency.
* **Full pipeline (YOLOv8n + enhancer + DFA-16):** **30.2 ms/frame** (25.8 to 33.1 FPS across tested detectors).

---

## Repository Structure

| Path | Contents | Manuscript Mapping |
|---|---|---|
| `figs/` | All 6 publication figures (`fig_arch.png`, `fig_adapter.png`, `fig_lambda.png`, `fig_qualitative.png`, `fig_transfer.png`, `fig_latency.png`) | Figs. 1 to 6 |
| `notebooks/DFA16_master_notebook.ipynb` | End-to-end reproduction notebook with automated self-checks | Tables 2 to 10, Figs. 3 to 6 |
| `scripts/01` to `05` | Config, Shallow-UWnet & DFA-16 forward-hook wrapper, COCO eval (`faster-coco-eval`), training loop | Sections 3 & 4 |
| `scripts/06_table3_duo_test_AP_lambda_sweep.py` | DUO test baselines & $\lambda$ ablation | Table 2 & Fig. 3 |
| `scripts/07_table4_psnr_ssim_fid_kid.py` | PSNR, SSIM, FID, and KID vs. raw frames | Table 3 |
| `scripts/08_table5_uciqe_uiqm_no_reference.py` | UCIQE & UIQM-style (8x8 Sobel EME + 8x8 Michelson contrast) | Table 4 & Sec. 5.2.1 |
| `scripts/09_fig4_qualitative.py` | Qualitative detection grid overlays | Fig. 4 |
| `scripts/10_table6_cross_detector_transfer.py` | Zero-shot transfer across YOLO11s, YOLO11n, YOLO26n | Table 5 & Fig. 5 |
| `scripts/11_table7_adapter_trained_against_yolo11s.py` | Symmetry check with YOLO11s-trained adapter | Table 6 |
| `scripts/12_table10_ruod4_cross_dataset_and_bootstrap.py` | RUOD-4 cross-dataset & in-domain bootstrap eval | Table 9 |
| `scripts/13_table11_params_gflops_latency.py` | Parameter count, GFLOPs, and standalone GPU latency | Table 10 & Fig. 6 |
| `scripts/14_table12_ros2_latency_from_logs.py` & `ros2/` | Supplementary ROS 2 Humble runtime nodes (`perception_node.py`, `image_publisher.py`) & logged round timings | Supplementary runtime logs |
| `scripts/15_tables8_9_unfreezing_and_structural_ablations.py` | Detector unfreezing & adapter structural ablations | Tables 7 & 8 |
| `scripts/16_summary_of_self_checks.py` & `scripts/run_all_in_order.py` | Unified runner & verification summary | All tables |
| `requirements.txt` | Exact Python/PyTorch/Ultralytics dependencies | Section 4.3 |

---

## Setup & Reproduction

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Set your local dataset/asset paths in `scripts/01_config_paths_cache_paper_values.py` (or Cell 1 of `notebooks/DFA16_master_notebook.ipynb`):
   * `DUO_DIR`: DUO dataset in 4-class YOLO format (`images/{train,val,test}`, `labels/{train,val,test}`, `data.yaml`).
   * `SUWN_DIR`: Shallow-UWnet (`model.py` and `snapshots/model.ckpt`, from Naik et al., AAAI 2021 / [`mkartik/Shallow-UWnet`](https://github.com/mkartik/Shallow-UWnet)).
   * `RUOD4_DIR`: Filtered 4-class RUOD-4 dataset (required for Table 9).
3. Run the ordered pipeline:
   ```bash
   python scripts/run_all_in_order.py
   ```
   *(Set `QUICK = True` in config for a fast dry run; set `QUICK = False` for full benchmark evaluation. Missing raw detectors and DFA-16 checkpoints train automatically using the manuscript recipes.)*

*Note on assets:* Large datasets (DUO, RUOD) and `.pt`/`.ckpt` binary checkpoints are excluded via `.gitignore`; trained DFA-16 adapter weights (`feat_h16_s{seed}_lam{lam}.pt`) and perceptual-hash deduplication splits are available upon request.

## References
* **DUO:** Liu et al., *A dataset and benchmark of underwater object detection for robot picking*, IEEE ICMEW 2021 (`arXiv:2106.05681`).
* **Shallow-UWnet:** Naik, Swarnakar, and Mittal, *Shallow-UWnet: Compressed model for underwater image enhancement*, AAAI 2021 (`arXiv:2101.02073`).
* **RUOD:** Fu et al., *Rethinking general underwater object detection: Datasets, challenges, and solutions*, Neurocomputing 2023.
* **Detectors:** Ultralytics YOLOv8 / YOLO11 / YOLO26 (`ultralytics==8.4.202`).
