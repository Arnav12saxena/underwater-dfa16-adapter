# Adapter-Based Efficient Underwater Image Enhancement for Object Detection

**Status:** Evaluation in progress (2026 to present, IIT Mandi)

## Overview

This repository accompanies ongoing research on lightweight adapter-based underwater image enhancement designed for downstream object detection. A frozen lightweight enhancement backbone (MFMN/CAViT) is paired with a small trainable adapter optimized with a detection-aware objective.

## Experimental Setup

- **Enhancement training:** UIEB
- **Generalization evaluation:** EUVP
- **Downstream detection benchmark:** YOLO fine-tuned on DUO (7,782 images, 4 classes)

## Current Status

Code cleanup and full mAP comparison tables are currently in progress and will be pushed once evaluation is finalized.
