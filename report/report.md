# Assignment 1: AI Technical Roadmap Survey — Zero- and Few-Shot Industrial Defect Detection

**Status:** Draft. Sections 1–4 are written. Section 3 includes the FB-CLIP reproduction (matches the paper). Section 4 is based on Pegatron's public business profile (third-party sources, not company filings) and still needs checking against internal inspection data.

**AI tools used:** Claude Code (coding assistant, file and shell automation) running Claude Haiku 5.5 on the author's free-tier plan; WebSearch (literature lookup); gdown and curl (downloads). See the presentation for the full tool list and how each was used.

---

## 1. Problems, methods and contributions of the reviewed papers

Industrial inspection needs defect detection when labeled defects are scarce, and sometimes when no defect-free samples are available for a new product. Two recent CVPR/ICLR papers cover the two ends of this spectrum.

### 1.1 FB-CLIP (CVPR 2026) — zero-shot, no normal or defect samples for the target

Hu et al. (arXiv:2603.19608) address zero-shot anomaly detection with a frozen CLIP ViT-L/14@336 backbone. They argue that CLIP responds strongly to both foreground and background, so anomaly signals are entangled with background context, and that text prompts are too coarse. Their main finding is that CLIP responds strongly to foreground and background alike, so anomaly signals are entangled with background context. Their main contributions are:

- **MSTFF (Multi-Strategy Text Feature Fusion):** combines the End-of-Text embedding, a global-pooled text embedding, and an attention-weighted token embedding (weights λ = 1.0, 0.5, 0.5).
- **MVFBE (Multi-View Foreground-Background Enhancement):** softly separates foreground from background along identity, semantic and spatial views, using a mask built from four cues (local saliency, center distance, CLS inconsistency, temporal variation).
- **Background suppression** and **SCR (Semantic Consistency Regularization):** aligns image features to normal and abnormal text prototypes and enlarges the margin between them.

- **Overall comparison (paper's numbers):** zero-shot on VisA, image AUROC 89.5, AP 90.7, pixel AUROC 96.3, AUPRO 91.4. The paper reports a top-two rank on 14 of 18 metrics across the industrial and medical datasets in its Table 1. Its limitation section reports 215 ms inference time, which is slower than AF-CLIP.

### 1.2 FoundAD (ICLR 2026) — few-shot, 1 to 4 normal images

Zhai et al. (arXiv:2510.01934) build on the observation that the L2 distance between a foundation encoder's embedding of an image and the embedding of its defect-free version grows with the anomaly area. The paper states three contributions:

- **Correlation finding:** for foundation visual encoders, embedding distance correlates with the amount of anomalous area in an image.
- **Manifold projector:** a lightweight nonlinear projector, trained with minimal normal images, maps features of an anomalous image back toward the normal manifold; the distance before and after projection serves as the anomaly score.
- **Experimental validation:** the pipeline is competitive in the multi-class, few-shot setting on MVTec-AD and VisA.

The backbone is DINOv3 ViT-B/16 (Siméoni et al., 2025), and the method uses no text prompts.

- **Overall comparison (paper's numbers; not reproduced in our own runs):** 1-shot VisA I-AUROC 92.6, P-AUROC 99.7, PRO 98.0; 1-shot MVTec-AD I-AUROC 96.1, P-AUROC 96.8, PRO 92.8.

### 1.3 Survey of the wider line of work (2023–2026)

| Year | Venue | Method | Core idea | Setting |
|---|---|---|---|---|
| 2023 | CVPR | WinCLIP | Sliding-window CLIP patch–text matching | Zero/few-shot |
| 2023 | CVPR (VAND workshop) | VAND | Visual anomaly and novelty detection challenge | Zero/few-shot |
| 2024 | ICLR | AnomalyCLIP | Object-agnostic learnable prompts | Zero-shot |
| 2024 | ECCV | AdaCLIP | Hybrid (static + dynamic) learnable prompts | Zero-shot |
| 2024 | ICLR | MuSc | Mutual scoring of unlabeled images, training-free | Zero-shot |
| 2024 | arXiv | AnomalyDINO | Patch-level DINOv2 nearest-neighbour scoring | One-shot |
| 2025 | CVPR | AA-CLIP | Anomaly-aware text anchors plus residual adapters | Zero-shot |
| 2025 | MM | AF-CLIP | Anomaly-focused CLIP adaptation with learnable prompts | Zero-shot |
| 2025 | ICCV | FAPrompt | Fine-grained abnormality prompt learning | Zero-shot |
| 2025 | arXiv | PatchEAD | Patch-only, unified visual prompting framework | Few-shot |
| 2025 | ICLR | MMAD (benchmark) | Multimodal LLM evaluation on industrial anomaly questions | Benchmark |
| 2026 | CVPR | FB-CLIP | Foreground–background disentanglement | Zero-shot |
| 2026 | ICLR | FoundAD | Feature manifold projection | Few-shot |

The venue of MMAD (ICLR 2025) was re-checked against the ICLR proceedings in this audit. The other venues were recorded when the reference list was compiled and were not re-verified here; VAND is unverified (see References). Method descriptions for AA-CLIP, AF-CLIP and FAPrompt were corrected after checking the original papers; an earlier draft had mislabelled them.

MMAD (arXiv:2410.09453) contributes a benchmark of 39,672 questions over 8,366 industrial images, covering seven subtasks. Its results show that commercial multimodal LLMs perform best but still weakly on fine-grained industrial knowledge and on comparing multiple images.

---

## 2. Technical roadmap

The field has moved along three axes: from **text-driven** zero-shot (2023–2025) to **vision-only** foundation features (2024–2026), and from **image-level scores** to **patch-level manifold or memory scoring**. The roadmap below follows those axes.

**Stage 0 — Cold start (no normal images):** CLIP-based zero-shot methods (WinCLIP, AnomalyCLIP, AdaCLIP, AA-CLIP, FB-CLIP). Useful when a product has never been imaged. Limitation: accuracy depends on how well the text and visual domains transfer, and CLIP features struggle with fine structure.

**Stage 1 — First normal samples (1–4 images):** Foundation-feature methods (AnomalyDINO, FoundAD, PatchEAD). Patch-level scoring against a few normal references is cheap. In our one-seed VisA run, PatchCore with one reference per class matched zero-shot CLIP on pixel AUROC, but not on AUPRO or image-level scores (Section 3.4). Limitation: sensitive to pose and illumination shift between the reference and the test images.

**Stage 2 — Production (hundreds of normal images, a few defects):** Full supervised or semi-supervised models, with the few-shot model as a baseline and a fallback.

**Stage 3 — Explanation and triage:** Multimodal LLMs (MMAD benchmark) to describe a defect in words and route it to a human. These are useful for operator support but not yet reliable enough to make pass/fail decisions alone.

Our own PoC runs cover Stage 0 (FB-CLIP, matching the paper's VisA numbers) and Stage 1 (FoundAD, not reproduced). Stages 2 and 3 are future work.

---

## 3. Comparison with traditional techniques

### 3.1 Traditional baselines

Classical methods such as SPADE and PatchCore need many normal images per category. In the multi-class, few-shot setting reported by the FoundAD paper (Table 1, citing IIPAD), they degrade sharply: PatchCore reaches 63.7 I-AUROC on MVTec-AD and 58.9 on VisA at 1-shot. These numbers are quoted from the paper, not reproduced by us. Our own 1-shot PatchCore run with a per-class memory bank (Section 3.4) uses a different protocol and gives different values.

### 3.2 What the newer methods change

- **Zero-shot CLIP methods** remove the need for any normal image but, in our reading, are limited by CLIP's input resolution for fine defects (not measured in this report). FB-CLIP's paper reports pixel-level VisA AUROC 96.3 and PRO 91.4.
- **Foundation-feature few-shot methods** (FoundAD) use one to four normal images and reach VisA pixel AUROC 99.7 at 1-shot, per the paper.

These are the authors' numbers under their own protocols. They are not directly comparable to each other or to our PoC, because the protocols differ (shot count, K, input resolution and the PRO integration limit).

### 3.3 PoC results (our own runs from downloaded code)

Everything in this subsection was produced by us by running the authors' released code and weights. None of these numbers are taken from the paper, except where the table says so.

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

### 3.4 Traditional baseline: PatchCore, 1-shot (our own run, from downloaded code)

We ran PatchCore (Roth et al., CVPR 2022) on the same VisA test set as Section 3.3. It uses FB-CLIP's dataset loader, 518 × 518 geometry, Gaussian smoothing with σ = 4, and the same metric code. The model is the only intended difference. The backbone is ImageNet-pretrained WideResNet-50-2 (torchvision weights), using layer2 and layer3 features, 3 × 3 local averaging, and 1024 dimensions. Each class has its own memory bank built from one randomly chosen normal training image, drawn with seed 111. ImageNet mean and standard deviation are used for input normalisation, because that is what the backbone was pretrained with. Coreset subsampling is not needed at one reference image. Only one seed was run.

| Metric (VisA mean, 12 classes) | PatchCore 1-shot (ours) | FB-CLIP zero-shot (ours, 3.3) | FB-CLIP zero-shot (paper) |
|---|---|---|---|
| Image AUROC | 80.4 | 89.5 | 89.5 |
| Image AP | 83.7 | 90.7 | 90.7 |
| Pixel AUROC | 96.2 | 96.3 | 96.3 |
| Pixel AUPRO | 83.4 | 91.3 | 91.4 |
| ms per image (batch 8, RTX 4090) | 5.7 | 93.7 | 215 (paper's hardware) |

Per-class results for PatchCore (our own run):

| Class | Pixel AUROC | Pixel AUPRO | Image AUROC | Image AP |
|---|---|---|---|---|
| candle | 99.0 | 97.3 | 91.8 | 91.3 |
| capsules | 95.9 | 83.0 | 78.1 | 85.6 |
| cashew | 94.7 | 94.7 | 94.7 | 97.5 |
| chewinggum | 98.9 | 83.9 | 97.5 | 98.9 |
| fryum | 88.8 | 74.7 | 82.9 | 91.2 |
| macaroni1 | 97.6 | 82.9 | 72.9 | 74.9 |
| macaroni2 | 92.8 | 72.1 | 57.0 | 55.6 |
| pcb1 | 97.1 | 65.8 | 40.8 | 52.6 |
| pcb2 | 97.8 | 89.0 | 87.0 | 89.6 |
| pcb3 | 97.5 | 85.0 | 67.3 | 71.9 |
| pcb4 | 94.9 | 76.2 | 97.3 | 96.4 |
| pipe_fryum | 98.9 | 96.0 | 98.1 | 99.1 |

Observations from this run:

- PatchCore with one reference image matches FB-CLIP on pixel AUROC (96.2 against 96.3). It is clearly lower on AUPRO (83.4 against 91.3) and on image-level scores (AUROC 80.4 against 89.5).
- The per-class spread is large. macaroni2 (image AUROC 57.0) and pcb1 (40.8) are the weakest. Because one reference image is used, and only one seed was run, these numbers depend on which image was chosen. We did not measure that variance.
- The two methods use different data. FB-CLIP uses no VisA images, only MVTec-trained weights. PatchCore uses one normal VisA image per class. The comparison is therefore between a zero-shot model and a 1-shot model, and should be read with that in mind.
- The PatchCore numbers quoted from the FoundAD paper in Section 3.1 (63.7 MVTec, 58.9 VisA) come from a multi-class, one-model protocol. Our per-class memory bank is a different protocol, so the two sets of numbers are not comparable.

---

## 4. Application to industrial scenarios at Pegatron

### 4.1 Background

- **Products:** notebooks and desktops, motherboards, smartphones, networking and broadband devices.
- **Growth areas:** servers and automotive electronics. Digitimes reports this strategy aims to reduce reliance on iPhone assembly.
- **2025 server platforms:** AS205-2T1, AS400-2A1.
- **Footprint:** plants in China, Mexico, Czech Republic, Vietnam, Indonesia, India, Malaysia, Taiwan and the US (at least nine locations).
- **Source quality:** press and aggregator profiles; not checked against company filings.

### 4.2 Proposals

**(1) Server platform boards (AS205-2T1, AS400-2A1): a new defect type appears.** Suppose a defect type appears on a server board line that has no labeled examples yet. FB-CLIP does not learn the defect class: it scores each image against normal and abnormal text prototypes, so the screen can start the same day with no training and no collection step. Use it as follows.

1. **Score incoming images.** Run the released FB-CLIP on each board image at 518 × 518 with the authors' settings from Section 3.3. Each image receives an anomaly score and a pixel heatmap.
2. **Set image-level thresholds.** The model outputs scores, not decisions. Choose thresholds on a small set of confirmed good boards from the same line (pilot or early production units), and check them on a small labeled set of good and defective boards. These sets are used for calibration and evaluation only, not for training.
3. **Route flagged boards to human review.** An inspector checks each flagged board and uses the heatmap to find the region. The screen is a pre-filter; it does not make the final pass/fail decision.
4. **Record every outcome.** Save each human decision with its image and score. Confirmed defects form the labeled set that a few-shot method (for example FoundAD or AnomalyDINO) would need, if the team later moves beyond zero-shot once a faithful implementation is verified.

Points to watch:

- **The threshold decides the result as much as the model does.** A threshold set on too few good boards gives frequent false alarms or misses. Measure the false-alarm rate on good boards from each line before use.
- **PCB-type boards are the weakest case.** In our PoC run, image AUROC on pcb1–3 is 70.9–83.4, so a new defect on a board may be missed. Keep human review on every board, not only on the flagged ones.
- **Use fixed thresholds.** Do not normalize each heatmap by its own min–max, because that shows red regions on good parts.
- **Do not fine-tune on Pegatron data within this method.** Fine-tuning turns the approach into supervised or few-shot learning and changes what the results mean. If it is needed, report it as a different method.
- **Match the input setup.** Resolution, crop and preprocessing must match Section 3.3, or results cannot be compared with the PoC.
- **Check speed and memory against the line.** In our run, inference took 93.7 ms per image on an RTX 4090 (10.7 FPS) with 9.2 GB of GPU memory at batch size 8. Compare this with the line's cycle time and the hardware available at the site. The paper's 215 ms figure is from an RTX 3090 and is not directly comparable.
- **Expect domain shift.** The released weights were trained on MVTec, and our VisA results are zero-shot. Pegatron's boards are a further shift, so measure performance on them instead of assuming the VisA numbers carry over.
- **Confirm the weights' licence.** The code is listed as MIT in the references, but this report does not establish the licence of the released weights. Confirm it before industrial use.

**(2) Automotive electronics.** Automotive electronics is a stated growth area, and PCBs are the hardest class in our PoC run. VisA contains no automotive product, so the PoC numbers do not transfer directly. Before any use, evaluate on Pegatron's own board images. FB-CLIP's pixel AUPRO (91.3 on our VisA run) suggests using it as a localization aid: it highlights where a defect may be, while the accept/reject decision is made on calibrated thresholds.

**(3) Multi-site rollout.** With plants in at least nine locations, one site's good-part images may not match another's lighting or fixtures. This is our inference, not the result of a site survey. Thresholds should therefore be calibrated per line, using that line's good parts. A per-image min–max heatmap would show red regions even on good parts, so fixed thresholds are needed rather than per-image normalization.

### 4.3 Limits

- This report does not know Pegatron's inspection lines, defect rates or current systems; these need internal data.
- Our own runs did not reproduce FoundAD's numbers, so FoundAD is not recommended for deployment until a faithful implementation is verified.

---

## References

- Cao, Y., Zhang, J., Frittoli, L., Cheng, Y., Shen, W., and Boracchi, G. (2024). AdaCLIP: Adapting CLIP with hybrid learnable prompts for zero-shot anomaly detection. In *Proc. ECCV 2024*. arXiv:2407.15795.
- Ma, W., Zhang, X., Yao, Q., Tang, F., Wu, C., Li, Y., Yan, R., Jiang, Z., and Zhou, S. K. (2025). AA-CLIP: Enhancing zero-shot anomaly detection via anomaly-aware CLIP. In *Proc. CVPR 2025*, pp. 4744–4754. arXiv:2503.06661.
- Damm, S., Laszkiewicz, M., Lederer, J., and Fischer, A. (2024). AnomalyDINO: Boosting patch-based few-shot anomaly detection with DINOv2. arXiv:2405.14529.
- Fang, Q., Lv, W., and Su, Q. (2025). AF-CLIP: Zero-shot anomaly detection via anomaly-focused CLIP adaptation. In *Proc. ACM MM 2025*, pp. 4846–4855. arXiv:2507.19949.
- Hu, M., Huo, Y., Dou, M., Yin, J., Zhao, P., Wang, Y., Hu, C., Hu, B., and Wang, Q. (2026). FB-CLIP: Fine-grained zero-shot anomaly detection with foreground-background disentanglement. In *Proc. CVPR 2026*, pp. 35659–35669. arXiv:2603.19608. Code: github.com/Xi-Mu-Yu/FB-CLIP (MIT).
- Jeong, J., Zou, Y., Kim, T., Zhang, D., Ravichandran, A., and Dabeer, O. (2023). WinCLIP: Zero-/few-shot anomaly classification and segmentation. In *Proc. CVPR 2023*. arXiv:2303.14814.
- Jiang, X., Li, J., Deng, H., Liu, Y., Gao, B.-B., Zhou, Y., Li, J., Wang, C., and Zheng, F. (2025). MMAD: A comprehensive benchmark for multimodal large language models in industrial anomaly detection. In *Proc. ICLR 2025*. arXiv:2410.09453.
- Li, C.-L., Sohn, K., Yoon, J., and Pfister, T. (2021). CutPaste: Self-supervised learning for anomaly detection and localization. In *Proc. CVPR 2021*. arXiv:2104.04015.
- Li, X., Huang, Z., Xue, F., and Zhou, Y. (2024). MuSc: Zero-shot industrial anomaly classification and segmentation with mutual scoring of the unlabeled images. In *Proc. ICLR 2024*. arXiv:2401.16753. Code: github.com/xrli-U/MuSc.
- Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., and Sutskever, I. (2021). Learning transferable visual models from natural language supervision. In *Proc. ICML 2021*. arXiv:2103.00020.
- Roth, K., Pemula, L., Zepeda, J., Schölkopf, B., Brox, T., and Gehler, P. (2022). Towards total recall in industrial anomaly detection. In *Proc. CVPR 2022*. arXiv:2106.08265.
- Siméoni, O., Vo, H. V., Seitzer, M., Baldassarre, F., Oquab, M., Jose, C., et al. (2025). DINOv3. arXiv:2508.10104.
- Huang, P.-H., Li, J.-L., Huang, P.-H., Chang, M.-C., and Chen, W.-C. (2025). PatchEAD: Unifying industrial visual prompting frameworks for patch-exclusive anomaly detection. arXiv:2509.25856.
- Visual Anomaly and Novelty Detection (VAND) challenge, CVPR 2023 Workshop. Overview page: openaccess.thecvf.com/CVPR2023_workshops/VAND. **Unverified:** we could not locate a single citable paper with confirmed authors for the VAND entry in Section 1.3. Either cite the specific challenge report or drop the row before submission.
- Zhai, G., Zhou, Y., Deng, X., Heckler, L., Navab, N., and Busam, B. (2026). Foundation visual encoders are secretly few-shot anomaly detectors. In *Proc. ICLR 2026*. arXiv:2510.01934. Code: github.com/ymxlzgy/FoundAD (MIT).
- Zhou, Q., Pang, G., Tian, Y., He, S., and Chen, J. (2024). AnomalyCLIP: Object-agnostic prompt learning for zero-shot anomaly detection. In *Proc. ICLR 2024*. arXiv:2310.18961.
- Zhu, J., Ong, Y.-S., Shen, C., and Pang, G. (2025). Fine-grained abnormality prompt learning for zero-shot anomaly detection. In *Proc. ICCV 2025*, pp. 22241–22251. arXiv:2410.10289. Code: github.com/mala-lab/FAPrompt.

**Company sources for Section 4** (accessed 2026-12-24; third-party or press sources, not Pegatron filings):

- Digitimes (2025). Pegatron automotive electronics and servers growth outlook, reducing iPhone dependence. https://apps.digitimes.com/news/a20251113PD205/pegatron-automotive-electronics-iphone-servers-growth.html
- craft.co. Pegatron company profile (products, facilities, founding year). https://craft.co/pegatron
