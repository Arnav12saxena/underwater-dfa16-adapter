# Recovering Detection Accuracy Lost to Underwater Image Enhancement with a Lightweight Feature Adapter (DFA-16)

Repository for the manuscript: **"Recovering Detection Accuracy Lost to Underwater Image Enhancement with a Lightweight Feature Adapter"** by **Arnav Saxena** (`Centre of Artificial Intelligence and Machine Learning, SKUAST-K`).

## Overview

Pretrained underwater image enhancement models are typically tuned for human perceptual quality rather than downstream machine perception. Placing a frozen **Shallow-UWnet** enhancer (219,456 parameters) upstream of a raw-trained **YOLOv8n** detector drops COCO-style AP on the **DUO** benchmark from **63.9 to 31.0**.

**DFA-16** is a **2,128-parameter** pointwise ($1\times 1$) residual bottleneck adapter ($64 \to 16 \to 64$ with ReLU and zero-initialized output projection) inserted via a forward hook before Shallow-UWnet's final $64 \to 3$ output convolution:

$$F' = F + W_2\,\sigma(W_1 F)$$

Keeping both the upstream enhancer and downstream detector completely frozen, only DFA-16 is trained using the frozen detector's loss regularized by an $L_1$ pixel-fidelity penalty weighted by $\lambda$:

$$\mathcal{L}(\theta) = \mathcal{L}_{\mathrm{det}}(D(\hat{y}_\theta), Y) + \lambda \frac{1}{3HW}\|\hat{y}_\theta - y_{\mathrm{ref}}\|_1$$

## Key Results

### 1. DUO Benchmark Recovery (YOLOv8n, COCO-style Test Evaluation)
| Method | AP | AP50 | AP75 | Notes |
|---|---:|---:|---:|---|
| Raw images | 63.9 | 83.9 | 71.3 | Baseline (unmodified detector) |
| Resize-only control (256x256) | 61.2 | 82.1 | 69.1 | Resampling control |
| CLAHE (256x256) | 50.7 | 72.8 | 58.3 | Heuristic baseline |
| Gray-world (256x256) | 34.5 | 50.6 | 39.5 | Heuristic baseline |
| Frozen Shallow-UWnet | 31.0 | 44.7 | 35.9 | Unadapted enhancer |
| **DFA-16, $\lambda=0$ (3 seeds)** | **63.2 +/- 0.1** | 83.4 +/- 0.1 | 70.9 +/- 0.0 | Unconstrained accuracy recovery |
| **DFA-16, $\lambda=1$ (3 seeds)** | **62.9 +/- 0.1** | 83.1 +/- 0.2 | 70.7 +/- 0.1 | Default accuracy-fidelity balance (+1.6 AP vs. resize-only) |
| DFA-16, $\lambda=3$ (3 seeds) | 62.1 +/- 0.1 | 82.4 +/- 0.0 | 70.2 +/- 0.2 | Higher fidelity constraint |
| DFA-16, $\lambda=10$ (3 seeds) | 57.6 +/- 0.2 | 77.6 +/- 0.1 | 65.2 +/- 0.3 | Tight fidelity constraint |

### 2. Zero-Shot Cross-Detector Transfer (DUO Test, YOLOv8n-Trained Adapter at $\lambda=1$)
Without retraining, the YOLOv8n-trained DFA-16 transfers directly to unseen YOLO detectors:
* **YOLOv8n:** `31.0 -> 62.9 +/- 0.1` (+31.8 AP recovered vs. 63.9 raw)
* **YOLO11s:** `32.8 -> 62.9 +/- 0.1` (+30.0 AP recovered vs. 64.4 raw)
* **YOLO11n:** `37.9 -> 57.8 +/- 0.1` (+19.9 AP recovered vs. 58.6 raw)
* **YOLO26n:** `30.4 -> 57.8 +/- 0.1` (+27.3 AP recovered vs. 58.9 raw)

### 3. Cross-Dataset Generalization (Deduplicated RUOD-4, 336 Test Images)
* **Zero-shot cross-dataset (DUO detector + DUO adapter):** `25.6 -> 37.2 AP` (recovering **11.6 of 12.3** lost AP vs. 37.9 raw).
* **In-domain RUOD-4 detector:** Both the in-domain RUOD-4 adapter and the DUO-trained adapter match raw detection at **58.1 AP** (vs. 57.8 raw and 44.1 unadapted).

### 4. Efficiency Breakdown (RTX 4060 Laptop GPU, YOLOv8n Pipeline)
* **DFA-16 adapter:** **2,128** parameters, **0.27 GFLOPs** (at 256x256), **<= 1.1 ms** latency overhead.
* **Frozen Shallow-UWnet:** **219,456** parameters, **43.3 GFLOPs** (~83% of pipeline FLOPs), **+4.8 ms** latency.
* **Full pipeline (detector + enhancer + DFA-16):** **30.2 ms/frame** (~33.1 FPS on YOLOv8n; 25.8 to 33.1 FPS across tested detectors).

## Repository Structure

| Path | Contents | Manuscript Mapping |
|---|---|---|
| `notebooks/DFA16_master_notebook.ipynb` | End-to-end master notebook with self-checks | Tables 2 to 10, Figs. 3 to 6 |
| `scripts/01` to `05` | Config, Shallow-UWnet & DFA-16 forward-hook pipeline, COCO evaluator, training loop (`L_det + lambda * L1`) | Section 3 & Section 4 |
| `scripts/06_table3_duo_test_AP_lambda_sweep.py` | DUO test baselines & $\lambda$ sweep | Table 2 & Fig. 3 |
| `scripts/07_table4_psnr_ssim_fid_kid.py` | PSNR, SSIM, FID, and KID vs. raw frames | Table 3 |
| `scripts/08_table5_uciqe_uiqm_no_reference.py` | UCIQE & UIQM-style no-reference metrics | Table 4 |
| `scripts/09_fig4_qualitative.py` | Qualitative detection grid overlays | Fig. 4 |
| `scripts/10_table6_cross_detector_transfer.py` | Zero-shot transfer to YOLO11s, YOLO11n, YOLO26n | Table 5 & Fig. 5 |
| `scripts/11_table7_adapter_trained_against_yolo11s.py` | Symmetry check with YOLO11s-trained adapter | Table 6 |
| `scripts/12_table10_ruod4_cross_dataset_and_bootstrap.py` | RUOD-4 cross-dataset & in-domain bootstrap eval | Table 9 |
| `scripts/13_table11_params_gflops_latency.py` | Parameter count, GFLOPs, and standalone GPU latency | Table 10 & Fig. 6 |
| `scripts/14_table12_ros2_latency_from_logs.py` & `ros2/` | Optional ROS 2 Humble nodes and logged round data | Supplementary deployment runtime |
| `scripts/15_tables8_9_unfreezing_and_structural_ablations.py` | Detector unfreezing & adapter structural ablations | Tables 7 & 8 |
| `scripts/16_summary_of_self_checks.py` & `scripts/run_all_in_order.py` | Unified runner and verification checks | All tables |
| `requirements.txt` | Exact Python/PyTorch/Ultralytics package versions | Section 4.3 |

## Setup & Reproduction

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Edit the paths in `scripts/01_config_paths_cache_paper_values.py` (or Cell 1 of `notebooks/DFA16_master_notebook.ipynb`):
   * `DUO_DIR`: DUO dataset in 4-class YOLO format (`images/{train,val,test}`, `labels/{train,val,test}`, `data.yaml`).
   * `SUWN_DIR`: Shallow-UWnet (`model.py` and `snapshots/model.ckpt`, from Naik et al., AAAI 2021 / `mkartik/Shallow-UWnet`).
   * `RUOD4_DIR`: Filtered 4-class RUOD-4 split (needed for Table 9).
3. Run `python scripts/run_all_in_order.py` (set `QUICK = False` for full evaluation; trained adapters and detectors are trained automatically if missing).

*Note on assets:* Large datasets (DUO, RUOD) and pretrained checkpoints (`detectors/`, `adapters/`) are omitted from git history; trained DFA-16 adapter weights (`feat_h16_s{seed}_lam{lam}.pt`) and perceptual-hash deduplication lists can be added upon upload or provided upon request.
