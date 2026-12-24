# Assignment 1: AI Technical Roadmap Survey — Zero- and Few-Shot Industrial Defect Detection

**Status:** Draft. Sections 1–4 are written. Section 3 includes the FB-CLIP reproduction (matches the paper) and a FoundAD reproduction that did not match, which is reported as such. Section 4 is framed as a proposal and still needs confirmation against Pegatron's actual lines.

**AI tools used:** Claude Code (coding assistant, file and shell automation), WebSearch (literature lookup), gdown and curl (downloads). All tools are free-tier usage as stated in the assignment rules. See the presentation for the full tool list and how each was used.

---

## 1. Problems, methods and contributions of the reviewed papers

Industrial inspection needs defect detection when labeled defects are scarce, and sometimes when no defect-free samples are available for a new product. Two recent CVPR/ICLR papers cover the two ends of this spectrum.

### 1.1 FB-CLIP (CVPR 2026) — zero-shot, no normal or defect samples for the target

Hu et al. (arXiv:2603.19608) address zero-shot anomaly detection with a frozen CLIP ViT-L/14@336 backbone. They argue that CLIP responds strongly to both foreground and background, so anomaly signals are entangled with background context, and that text prompts are too coarse. Their contributions are:

- **MSTFF (Multi-Strategy Text Feature Fusion):** combines the End-of-Text embedding, a global-pooled text embedding, and an attention-weighted token embedding (weights λ = 1.0, 0.5, 0.5).
- **MVFBE (Multi-View Foreground-Background Enhancement):** softly separates foreground from background along identity, semantic and spatial views, using a mask built from four cues (local saliency, center distance, CLS inconsistency, temporal variation).
- **Background suppression** and **SCR (Semantic Consistency Regularization):** aligns image features to normal and abnormal text prototypes and enlarges the margin between them.

The paper reports zero-shot results on 7 industrial and 9 medical datasets (per the paper’s Table 1). Its own limitation section reports 215 ms inference time, which is slower than AF-CLIP.

### 1.2 FoundAD (ICLR 2026) — few-shot, 1 to 4 normal images

Zhai et al. (arXiv:2510.01934) observe that the L2 distance between a foundation encoder's embedding of an image and the embedding of its defect-free version grows with the anomaly area. They exploit this with a **manifold projector**:

1. Synthesize anomalies on normal training images with a CutPaste-style augmentation restricted to foreground regions (σ = 0.5).
2. Train a 6-layer ViT projector that maps the features of the synthetic-anomaly image back to the features of the normal image, using only L2 loss.
3. At test time, score each patch by the distance between its feature and its projected feature, and take the mean of the top-K patch scores as the image score (K = 10 for MVTec-AD, 6 for VisA).

The backbone is DINOv3 ViT-B/16 (Siméoni et al., 2025). The method uses no text prompts. The authors report 1-shot VisA results of I-AUROC 92.6, P-AUROC 99.7 and PRO 98.0, and 1-shot MVTec-AD results of I-AUROC 96.1, P-AUROC 96.8 and PRO 92.8. These are the paper's numbers and we have not reproduced them (see Section 3.4).

### 1.3 Survey of the wider line of work (2023–2026)

| Year | Venue | Method | Core idea | Setting |
|---|---|---|---|---|
| 2023 | CVPR | WinCLIP | Sliding-window CLIP patch–text matching | Zero/few-shot |
| 2023 | CVPR | VAND | Vision-only zero-shot with text | Zero-shot |
| 2024 | ICLR | AnomalyCLIP | Object-agnostic learnable prompts | Zero-shot |
| 2024 | ECCV | AdaCLIP | Hybrid learnable prompts | Zero-shot |
| 2024 | ICLR | MuSc* | Mutual scoring of unlabeled images, training-free | Zero-shot |
| 2024 | arXiv | AnomalyDINO* | Patch-level DINOv2 kNN scoring | One-shot |
| 2025 | CVPR | AA-CLIP | Adapting CLIP for anomaly-aware features | Zero-shot |
| 2025 | MM | AF-CLIP | Neighborhood aggregation in CLIP features | Zero-shot |
| 2025 | ICCV | FAPrompt | Foreground-aware prompting | Zero-shot |
| 2025 | arXiv | PatchEAD* | Patch-only few-shot detector | Few-shot |
| 2025 | ICLR | MMAD (benchmark)* | Multimodal LLM evaluation on industrial anomaly questions | Benchmark |
| 2026 | CVPR | FB-CLIP | Foreground–background disentanglement | Zero-shot |
| 2026 | ICLR | FoundAD | Feature manifold projection | Few-shot |

\* Venue or number confirmed only from a secondary source (search snippet). The rest are taken from the comparison table in the FB-CLIP paper or the FoundAD paper.

MMAD (arXiv:2410.09453) contributes a benchmark of 39,672 questions over 8,366 industrial images, covering seven subtasks. Its results show that commercial multimodal LLMs perform best but still weakly on fine-grained industrial knowledge and on comparing multiple images.

---

## 2. Technical roadmap

The field has moved along three axes: from **text-driven** zero-shot (2023–2025) to **vision-only** foundation features (2024–2026), and from **image-level scores** to **patch-level manifold or memory scoring**. The roadmap below follows those axes.

**Stage 0 — Cold start (no normal images):** CLIP-based zero-shot methods (WinCLIP, AnomalyCLIP, AdaCLIP, AA-CLIP, FB-CLIP). Useful when a product has never been imaged. Limitation: accuracy depends on how well the text and visual domains transfer, and CLIP features struggle with fine structure.

**Stage 1 — First normal samples (1–4 images):** Foundation-feature methods (AnomalyDINO, FoundAD, PatchEAD). Patch-level scoring against a few normal references is cheap and often outperforms zero-shot CLIP on localization. Limitation: sensitive to pose and illumination shift between the reference and the test images.

**Stage 2 — Production (hundreds of normal images, a few defects):** Full supervised or semi-supervised models, with the few-shot model as a baseline and a fallback.

**Stage 3 — Explanation and triage:** Multimodal LLMs (MMAD benchmark) to describe a defect in words and route it to a human. These are useful for operator support but not yet reliable enough to make pass/fail decisions alone.

Our project follows Stages 0 → 1 with a fallback to a classical memory-bank baseline (PatchCore), and leaves Stages 2 and 3 as future work.

---

## 3. Comparison with traditional techniques

### 3.1 Traditional baselines

Classical methods such as SPADE and PatchCore need many normal images per category. In the multi-class, few-shot setting reported by the FoundAD paper (Table 1, citing IIPAD), they degrade sharply: PatchCore reaches 63.7 I-AUROC on MVTec-AD and 58.9 on VisA at 1-shot. These numbers are quoted from the paper, not reproduced by us.

### 3.2 What the newer methods change

- **Zero-shot CLIP methods** remove the need for any normal image but are bounded by CLIP's pixel-level resolution. FB-CLIP's paper reports pixel-level VisA AUROC 96.3 and PRO 91.4.
- **Foundation-feature few-shot methods** (FoundAD) use one to four normal images and reach VisA pixel AUROC 99.7 at 1-shot, per the paper.

These are the authors' numbers under their own protocols. They are not directly comparable to each other or to our PoC, because the protocols differ (shot count, K, input resolution and the PRO integration limit).

### 3.3 PoC results

We ran the official FB-CLIP test script on VisA with the released MVTec-trained weights (zero-shot: no VisA data used for training), at 518 × 518 with the authors' settings (depth 9, n_ctx 12, t_n_ctx 4, σ = 4, Gaussian filtering).

| Metric | Ours (mean of 12 classes) | Paper (VisA, Table 1) |
|---|---|---|
| Image AUROC | 89.5 | 89.5 |
| Image AP | 90.7 | 90.7 |
| Pixel AUROC | 96.3 | 96.3 |
| Pixel AUPRO | 91.3 | 91.4 |

Per-class results:

| Class | Pixel AUROC | Pixel AUPRO | Image AUROC | Image AP |
|---|---|---|---|---|
| candle | 98.8 | 95.9 | 92.1 | 93.5 |
| capsules | 97.3 | 91.1 | 94.2 | 97.1 |
| cashew | 96.5 | 97.1 | 94.3 | 97.5 |
| chewinggum | 99.5 | 94.0 | 98.6 | 99.4 |
| fryum | 96.1 | 94.0 | 97.0 | 98.7 |
| macaroni1 | 99.5 | 96.8 | 89.6 | 90.6 |
| macaroni2 | 98.7 | 90.8 | 76.0 | 76.5 |
| pcb1 | 93.6 | 86.3 | 83.4 | 83.4 |
| pcb2 | 92.6 | 80.9 | 81.3 | 80.5 |
| pcb3 | 89.5 | 81.7 | 70.9 | 74.7 |
| pcb4 | 95.5 | 90.7 | 96.8 | 96.8 |
| pipe_fryum | 98.2 | 96.2 | 99.4 | 99.7 |

The aggregate matches the paper to within 0.1 points on every metric we compare, which indicates the released weights and the official script reproduce as reported. Per-class variance is large: PCB boards (pcb1–3) and macaroni2 are the hardest for image-level detection, and the PCB classes are the closest analogue to Pegatron's electronics inspection. Speed on our RTX 4090 is 93.7 ms per image at batch size 8 (10.7 FPS, peak GPU memory 9.2 GB). The paper reports 215 ms on an RTX 3090, so the timing gap is hardware-dependent and not a like-for-like speedup.

### 3.4 FoundAD reproduction — not reproduced

We ran the official FoundAD 1-shot VisA checkpoint with inference only, using the official projector and scoring code. The one change is that the Meta `torch.hub` DINOv3 loader, which requires gated weights, was replaced with timm's `vit_base_patch16_dinov3.lvd1689m`, which carries the same LVD-1689M weights but a different implementation.

Results from this setup were far below the paper's numbers (mean I-AUROC about 55 across 12 VisA classes, unstable pixel metrics). We tried alternative block indices (8, 10) and disabling the final norm on two classes (`candle`, `pcb1`). None approached the paper. The most likely cause is a difference between the timm and Meta DINOv3 feature implementations, but we have not verified this. **We therefore do not use these numbers for any comparison.** Resolving this would require the official DINOv3 loader or its authors' feature dump.

---

## 4. Application to industrial scenarios at Pegatron

Pegatron's electronics assembly lines launch new products often, and each new board or housing has no defect history at launch. The methods above map onto this lifecycle:

1. **Day 0 (no normal images yet):** Use a zero-shot CLIP method (FB-CLIP) to flag suspicious regions on first production runs and to seed a review queue. Accept its lower precision and route all flagged parts to human inspection.
2. **Day 1–7 (a few hundred good parts captured):** Switch to a few-shot patch-level method (FoundAD or AnomalyDINO, or PatchCore if the memory bank is affordable). Calibrate the decision threshold on held-out good parts rather than per-image min-max normalization, which forces the best-scoring region in every image to look anomalous.
3. **Steady state:** Retrain a supervised or semi-supervised model as defect labels accumulate, keeping the few-shot model as a fallback for new variants.

Two practical points from our PoC work apply directly. First, the FoundAD public demo normalizes each image's heatmap by its own min and max, so good parts still show red regions. A production system needs a fixed threshold calibrated on good parts. Second, FB-CLIP's MVTec-trained weights transfer to VisA only through its zero-shot protocol, so the evaluation must always use a dataset not seen in training.

Expected value: fewer escapes during new-product ramp-up, and an earlier signal for operators, without collecting defect images first.

---

## References

- Hu et al., *FB-CLIP: Fine-Grained Zero-Shot Anomaly Detection with Foreground-Background Disentanglement*, CVPR 2026. arXiv:2603.19608.
- Zhai et al., *Foundation Visual Encoders Are Secretly Few-Shot Anomaly Detectors*, ICLR 2026. arXiv:2510.01934. Code: github.com/ymxlzgy/FoundAD (MIT).
- Siméoni et al., *DINOv3*, 2025.
- Jiang et al., *MMAD: A Comprehensive Benchmark for Multimodal Large Language Models in Industrial Anomaly Detection*, ICLR 2025. arXiv:2410.09453.
- Jeong et al., *WinCLIP*, CVPR 2023. Zhou et al., *AnomalyCLIP*, ICLR 2024. Roth et al., *PatchCore*, CVPR 2022. Li et al., *CutPaste*, CVPR 2021.
- Additional works cited in the table (AdaCLIP, AA-CLIP, AF-CLIP, FAPrompt, VAND, AnomalyDINO, MuSc, PatchEAD) are as listed in the FB-CLIP and FoundAD comparison tables or secondary sources marked in Section 1.3. Full bibliographic details to be verified before submission.
