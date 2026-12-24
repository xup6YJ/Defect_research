# Assignment 1: AI Technical Roadmap Survey — Zero- and Few-Shot Industrial Defect Detection

**AI tools used:** Claude Code (coding assistant, file and shell automation) running Claude Haiku 5.5 on the author's free-tier plan; WebSearch (literature lookup); gdown and curl (downloads). See the presentation for the full tool list and how each was used.

**Contents**

**1. Problems, methods and contributions of the reviewed papers**  
&emsp;1.1 FB-CLIP (CVPR 2026)  
&emsp;1.2 FoundAD (ICLR 2026)  
&emsp;1.3 Survey of the wider line of work (2023–2026)

**2. Technical roadmap**

**3. Comparison with traditional techniques**  
&emsp;3.1 Traditional baselines  
&emsp;3.2 What the newer methods change  
&emsp;3.3 Comparison on VisA: FB-CLIP vs. PatchCore

**4. Application to industrial scenarios at Pegatron**  
&emsp;4.1 Background  
&emsp;4.2 Proposal  
&emsp;4.3 Cautions

**References**

---

## 1. Problems, methods and contributions of the reviewed papers

Industrial inspection needs defect detection when labeled defects are scarce, and sometimes when no defect-free samples are available for a new product. Two recent CVPR/ICLR papers cover the two ends of this spectrum.

### 1.1 FB-CLIP (CVPR 2026) — zero-shot, no normal or defect samples for the target

Hu et al. [1] address zero-shot anomaly detection with a frozen CLIP ViT-L/14@336 backbone [2]. They argue that CLIP responds strongly to both foreground and background, so anomaly signals are entangled with background context, and that text prompts are too coarse. Their main finding is that CLIP responds strongly to foreground and background alike, so anomaly signals are entangled with background context. Their main contributions are:

- **MSTFF (Multi-Strategy Text Feature Fusion):** combines the End-of-Text embedding, a global-pooled text embedding, and an attention-weighted token embedding (weights λ = 1.0, 0.5, 0.5).
- **MVFBE (Multi-View Foreground-Background Enhancement):** softly separates foreground from background along identity, semantic and spatial views, using a mask built from four cues (local saliency, center distance, CLS inconsistency, temporal variation).
- **Background suppression** and **SCR (Semantic Consistency Regularization):** aligns image features to normal and abnormal text prototypes and enlarges the margin between them.

- **Overall comparison (paper's numbers):** zero-shot on VisA, image AUROC 89.5, AP 90.7, pixel AUROC 96.3, AUPRO 91.4. The paper reports a top-two rank on 14 of 18 metrics across the industrial and medical datasets in its Table 1. Its limitation section reports 215 ms inference time, which is slower than AF-CLIP.

### 1.2 FoundAD (ICLR 2026) — few-shot, 1 to 4 normal images

Zhai et al. [3] build on the observation that the L2 distance between a foundation encoder's embedding of an image and the embedding of its defect-free version grows with the anomaly area. The paper states three contributions:

- **Correlation finding:** for foundation visual encoders, embedding distance correlates with the amount of anomalous area in an image.
- **Manifold projector:** a lightweight nonlinear projector, trained with minimal normal images, maps features of an anomalous image back toward the normal manifold; the distance before and after projection serves as the anomaly score.
- **Experimental validation:** the pipeline is competitive in the multi-class, few-shot setting on MVTec-AD and VisA.

The backbone is DINOv3 ViT-B/16 [4], and the method uses no text prompts.

- **Overall comparison (paper's numbers; not reproduced in our own runs):** 1-shot VisA I-AUROC 92.6, P-AUROC 99.7, PRO 98.0; 1-shot MVTec-AD I-AUROC 96.1, P-AUROC 96.8, PRO 92.8.

### 1.3 Survey of the wider line of work (2023–2026)

| Year | Venue | Method | Core idea | Setting |
|---|---|---|---|---|
| 2023 | CVPR | WinCLIP [5] | Sliding-window CLIP patch–text matching | Zero/few-shot |
| 2023 | CVPR (VAND workshop) | VAND [6] | Visual anomaly and novelty detection challenge | Zero/few-shot |
| 2024 | ICLR | AnomalyCLIP [7] | Object-agnostic learnable prompts | Zero-shot |
| 2024 | ECCV | AdaCLIP [8] | Hybrid (static + dynamic) learnable prompts | Zero-shot |
| 2024 | ICLR | MuSc [9] | Mutual scoring of unlabeled images, training-free | Zero-shot |
| 2025 | WACV | AnomalyDINO [10] | Patch-level DINOv2 nearest-neighbour scoring | One-shot |
| 2025 | CVPR | AA-CLIP [11] | Anomaly-aware text anchors plus residual adapters | Zero-shot |
| 2025 | ACM MM | AF-CLIP [12] | Anomaly-focused CLIP adaptation with learnable prompts | Zero-shot |
| 2025 | ICCV | FAPrompt [13] | Fine-grained abnormality prompt learning | Zero-shot |
| 2026 | WACV | PatchEAD [14] | Patch-only, unified visual prompting framework | Few-shot |
| 2025 | ICLR | MMAD [15] (benchmark) | Multimodal LLM evaluation on industrial anomaly questions | Benchmark |
| 2026 | CVPR | FB-CLIP [1] | Foreground–background disentanglement | Zero-shot |
| 2026 | ICLR | FoundAD [3] | Feature manifold projection | Few-shot |

MMAD [15] contributes a benchmark of 39,672 questions over 8,366 industrial images, covering seven subtasks. Its results show that commercial multimodal LLMs perform best but still weakly on fine-grained industrial knowledge and on comparing multiple images.

---

## 2. Technical roadmap

The field has moved along three axes: from **text-driven** zero-shot methods (2023–2025) to **vision-only** foundation features (2024–2026), and from **image-level scores** to **patch-level manifold or memory scoring**. The roadmap below orders methods by how many normal images a team has on hand. Each method lists its venue and year, and each row states a limitation drawn from its paper (section numbers refer to the paper).

| Stage | Method (venue, year) | Core idea | **Limitation** |
|---|---|---|---|
| **0 — Cold start** (no normal images) | WinCLIP (CVPR 2023) [5] | CLIP patch–text matching over sliding windows | Low-shot segmentation is unsolved: best F1-max under 60% despite pixel AUROC above 95%; logical anomalies may need normal references; tiny defects need finer local detail (Conclusion) |
| | AnomalyCLIP (ICLR 2024) [7] | Object-agnostic learnable prompts | Lower results on medical data, partly attributed to the auxiliary data used for prompt learning (Sec. 4.2) |
| | AdaCLIP (ECCV 2024) [8] | Hybrid static and dynamic learnable prompts | May fail on test data far from the auxiliary training data; more prompt parameters overfit (Sec. 5–6) |
| | AA-CLIP (CVPR 2025) [11] | Anomaly-aware text anchors plus residual adapters | Signs of overfitting in full-shot training, suggesting adaptation saturates (Sec. 5) |
| | FB-CLIP (CVPR 2026) [1] | Foreground–background disentanglement | 3.3 GB memory and 215 ms inference; over-responds to PCB material and colour changes; misses subtle pin defects (Appendix H) |
| **1 — First normal samples** (1–4 images) | AnomalyDINO (WACV 2025) [10] | DINOv2 patch nearest-neighbour scoring | Designed for low-level anomalies: chance level (AUROC 50.2) on the semantic "cable swap" case; results depend on the reference image; rotation augmentation hurts some categories (Appendix B–C) |
| | FoundAD (ICLR 2026) [3] | DINOv3 features with a projector to the normal manifold | Fails when object orientation differs from training, since there is no alignment; projector sees only normal data; not generative, so masks cannot be completed (Sec. 3.4, reported failure cases) |
| | PatchEAD (WACV 2026) [14] | Patch-only visual prompting, no text | May miss non-visual anomalies; small regions give patch features hard to separate from normal ones; one attention-mask threshold for all objects (Sec. 4.5, 5) |
| | PatchCore (CVPR 2022) [17] | Memory bank of mid-level patch features | Applicability depends on how well pretrained features transfer to the target data (Sec. 5) |
| **2 — Production** (hundreds of normal images, few defects) | CutPaste (CVPR 2021) [22] | Self-supervised training on normal images with synthetic cut-and-paste defects | Synthetic defects are only a rough proxy for real ones; failure cases are not exhaustive; small learning rates converge slowly and early stopping is hard (Sec. 5.4, App. A.3, B.1) |
| **3 — Explanation and triage** | MMAD benchmark (ICLR 2025) [15] | Multiple-choice evaluation of multimodal LLMs on industrial anomaly questions | Models are weak on fine-grained industrial knowledge and multi-image reasoning; annotations need human supervision; only one commercial model was tested because of cost (Sec. 4.3, App. A.5) |

Stage 3 is a benchmark rather than a deployable method. It shows that current models are useful for operator support, not for pass/fail decisions.

---

## 3. Comparison with traditional techniques

### 3.1 Traditional baselines

Classical methods such as SPADE [16] and PatchCore [17] need many normal images per category. In the multi-class, few-shot setting reported by the FoundAD paper (Table 1 of [3], citing IIPAD [18]), they degrade sharply: PatchCore reaches 63.7 I-AUROC on MVTec-AD and 58.9 on VisA at 1-shot. These numbers are quoted from the paper, not reproduced by us. Our own 1-shot PatchCore run with a per-class memory bank (Section 3.3) uses a different protocol and gives different values.

### 3.2 What the newer methods change

- **Zero-shot CLIP methods** remove the need for any normal image but, in our reading, are limited by CLIP's input resolution for fine defects (not measured in this report). FB-CLIP's paper reports pixel-level VisA AUROC 96.3 and AUPRO 91.4.
- **Foundation-feature few-shot methods** (FoundAD) use one to four normal images and reach VisA pixel AUROC 99.7 at 1-shot, per the paper.

These are the authors' numbers under their own protocols. They are not directly comparable to each other or to our PoC, because the protocols differ (shot count, K, input resolution and the PRO integration limit).

### 3.3 Comparison on VisA: FB-CLIP vs. PatchCore (our own runs from downloaded code)

Both methods were run on the same VisA test set, with the same FB-CLIP dataset loader, 518 × 518 geometry, Gaussian smoothing (σ = 4) and metric code. All numbers in this subsection are our own runs, not the paper's.

- **FB-CLIP (zero-shot) [1]:** the official test script and released MVTec-trained weights. No VisA images are used.
- **PatchCore (1-shot):** ImageNet WideResNet-50-2 features [19] (layer2 + layer3, 3 × 3 local averaging, 1024-d). Each class has one memory bank (as in [17]), built from one normal VisA training image chosen with seed 111. ImageNet normalisation is used because that is what the backbone was trained with. This is the only intended difference from FB-CLIP's setup.

<table>
<thead>
<tr><th rowspan="2">Class</th><th colspan="4">FB-CLIP, zero-shot (ours)</th><th colspan="4">PatchCore, 1-shot (ours)</th></tr>
<tr><th>Pixel AUROC</th><th>Pixel AUPRO</th><th>Image AUROC</th><th>Image AP</th><th>Pixel AUROC</th><th>Pixel AUPRO</th><th>Image AUROC</th><th>Image AP</th></tr>
</thead><tbody>
<tr><td>candle</td><td>98.8</td><td>95.9</td><td>92.1</td><td>93.5</td><td>99.0</td><td>97.3</td><td>91.8</td><td>91.3</td></tr>
<tr><td>capsules</td><td>97.3</td><td>91.1</td><td>94.2</td><td>97.1</td><td>95.9</td><td>83.0</td><td>78.1</td><td>85.6</td></tr>
<tr><td>cashew</td><td>96.5</td><td>97.1</td><td>94.3</td><td>97.5</td><td>94.7</td><td>94.7</td><td>94.7</td><td>97.5</td></tr>
<tr><td>chewinggum</td><td>99.5</td><td>94.0</td><td>98.6</td><td>99.4</td><td>98.9</td><td>83.9</td><td>97.5</td><td>98.9</td></tr>
<tr><td>fryum</td><td>96.1</td><td>94.0</td><td>97.0</td><td>98.7</td><td>88.8</td><td>74.7</td><td>82.9</td><td>91.2</td></tr>
<tr><td>macaroni1</td><td>99.5</td><td>96.8</td><td>89.6</td><td>90.6</td><td>97.6</td><td>82.9</td><td>72.9</td><td>74.9</td></tr>
<tr><td>macaroni2</td><td>98.7</td><td>90.8</td><td>76.0</td><td>76.5</td><td>92.8</td><td>72.1</td><td>57.0</td><td>55.6</td></tr>
<tr><td>pcb1</td><td>93.6</td><td>86.3</td><td>83.4</td><td>83.4</td><td>97.1</td><td>65.8</td><td>40.8</td><td>52.6</td></tr>
<tr><td>pcb2</td><td>92.6</td><td>80.9</td><td>81.3</td><td>80.5</td><td>97.8</td><td>89.0</td><td>87.0</td><td>89.6</td></tr>
<tr><td>pcb3</td><td>89.5</td><td>81.7</td><td>70.9</td><td>74.7</td><td>97.5</td><td>85.0</td><td>67.3</td><td>71.9</td></tr>
<tr><td>pcb4</td><td>95.5</td><td>90.7</td><td>96.8</td><td>96.8</td><td>94.9</td><td>76.2</td><td>97.3</td><td>96.4</td></tr>
<tr><td>pipe_fryum</td><td>98.2</td><td>96.2</td><td>99.4</td><td>99.7</td><td>98.9</td><td>96.0</td><td>98.1</td><td>99.1</td></tr>
<tr><td><b>Mean</b></td><td><b>96.3</b></td><td><b>91.3</b></td><td><b>89.5</b></td><td><b>90.7</b></td><td><b>96.2</b></td><td><b>83.4</b></td><td><b>80.4</b></td><td><b>83.7</b></td></tr>
</tbody></table>

Key points:

- **Our FB-CLIP run matches the paper** to within 0.1 points on every VisA mean metric (paper: image AUROC 89.5, AP 90.7, pixel AUROC 96.3, AUPRO 91.4).
- **Localisation:** PatchCore with one reference image matches FB-CLIP on pixel AUROC (96.2 vs. 96.3). It is clearly lower on AUPRO (83.4 vs. 91.3).
- **Image level:** PatchCore is lower on AUROC (80.4 vs. 89.5) and AP (83.7 vs. 90.7).
- **Hard classes:** for both methods, the PCB classes (pcb1–3) and macaroni2 are the weakest at image level. The PCB classes are the closest analogue to Pegatron's electronics inspection. PatchCore's pcb1 image AUROC of 40.8 may depend on which reference image was chosen (not measured).
- **Speed:** FB-CLIP takes 93.7 ms per image on our RTX 4090 (batch 8), and PatchCore takes 5.7 ms. The paper reports 215 ms for FB-CLIP on different hardware, so the timing comparison is not like-for-like.
- **Caveats:** one seed, one reference image per class, so the PatchCore numbers have unmeasured variance. The FoundAD paper's PatchCore numbers (63.7 MVTec, 58.9 VisA, Section 3.1) use a multi-class, one-model protocol, so they are not comparable to these per-class results.

---

## 4. Application to industrial scenarios at Pegatron

### 4.1 Background

- **Products:** notebooks and desktops, motherboards, smartphones, networking and broadband devices.
- **Growth areas:** servers and automotive electronics. Digitimes [20] reports this strategy aims to reduce reliance on iPhone assembly.
- **2025 server platforms:** AS205-2T1, AS400-2A1.
- **Footprint:** plants in China, Mexico, Czech Republic, Vietnam, Indonesia, India, Malaysia, Taiwan and the US (at least nine locations).
- **Source quality:** press and aggregator profiles [20], [21]; not checked against company filings.

### 4.2 Proposal

**Server platform boards (AS205-2T1, AS400-2A1): new board designs with no labeled defects yet.** New server platforms are new board designs, so their defect types may have no labeled examples at launch (our inference; Pegatron's line data was not checked). FB-CLIP does not learn the defect class: it scores each image against normal and abnormal text prototypes, so the model itself needs no training on Pegatron data. The decision threshold, however, is calibrated on a small set of good boards from the line (step 2 below), so a small amount of target data is still needed before use. Use it as follows.

1. **Score incoming images.** Run the released FB-CLIP on each board image at 518 × 518 with the authors' settings from Section 3.3. Each image receives an anomaly score and a pixel heatmap.
2. **Set image-level thresholds.** The model outputs scores, not decisions. Choose thresholds on a small set of confirmed good boards from the same line (pilot or early production units), and check them on a small labeled set of good and defective boards. These sets are used for calibration and evaluation only, not for training.
3. **Route flagged boards to human review.** An inspector checks each flagged board and uses the heatmap to find the region. The screen is a pre-filter; it does not make the final pass/fail decision.
4. **Record every outcome.** Save each human decision with its image and score. Confirmed defects form the labeled set that a few-shot method (for example FoundAD [3] or AnomalyDINO [10]) would need, if the team later moves beyond zero-shot once a faithful implementation is verified.

### 4.3 Cautions

- **The threshold decides the result as much as the model does.** A threshold set on too few good boards gives frequent false alarms or misses. Measure the false-alarm rate on good boards from each line before use.
- **PCB-type boards are the weakest case.** In our PoC run, image AUROC on pcb1–3 is 70.9–83.4, so a new defect on a board may be missed. Keep human review on every board, not only on the flagged ones.
- **Automotive electronics.** Automotive electronics is a stated growth area, and PCBs are the hardest class in our PoC run. VisA contains no automotive product, so the PoC numbers do not transfer directly. Evaluate on Pegatron's own board images before any use. FB-CLIP's pixel AUPRO (91.3 on our VisA run) supports only a localization aid; accept/reject decisions use calibrated thresholds.
- **Check speed and memory against the line.** In our run, inference took 93.7 ms per image on an RTX 4090 (10.7 FPS) with 9.2 GB of GPU memory at batch size 8. Compare this with the line's cycle time and the hardware available at the site. The paper's 215 ms figure is from an RTX 3090 and is not directly comparable.
- **Expect domain shift.** The released weights were trained on MVTec, and our VisA results are zero-shot. Pegatron's boards are a further shift, so measure performance on them instead of assuming the VisA numbers carry over.
- **Confirm the weights' licence.** The code is listed as MIT in [3], but this report does not establish the licence of the released weights. Confirm it before industrial use.

---

## References

1. Hu, M., Huo, Y., Dou, M., Yin, J., Zhao, P., Wang, Y., Hu, C., Hu, B., and Wang, Q. (2026). FB-CLIP: Fine-Grained Zero-Shot Anomaly Detection with Foreground-Background Disentanglement. In *Proc. CVPR 2026*, pp. 35659–35669. arXiv:2603.19608. Code: github.com/Xi-Mu-Yu/FB-CLIP.
2. Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., and Sutskever, I. (2021). Learning transferable visual models from natural language supervision. In *Proc. ICML 2021*. arXiv:2103.00020.
3. Zhai, G., Zhou, Y., Deng, X., Heckler, L., Navab, N., and Busam, B. (2026). Foundation visual encoders are secretly few-shot anomaly detectors. In *Proc. ICLR 2026*. arXiv:2510.01934. Code: github.com/ymxlzgy/FoundAD (MIT).
4. Siméoni, O., et al. (2025). DINOv3. arXiv:2508.10104.
5. Jeong, J., Zou, Y., Kim, T., Zhang, D., Ravichandran, A., and Dabeer, O. (2023). WinCLIP: Zero-/few-shot anomaly classification and segmentation. In *Proc. CVPR 2023*, pp. 19606–19616. arXiv:2303.14814.
6. Visual Anomaly and Novelty Detection (VAND) 2023 Workshop and Challenge, held with CVPR 2023. Workshop page: openaccess.thecvf.com/CVPR2023_workshops/VAND. Challenge page: sites.google.com/view/vand-cvpr23/challenge. We did not locate a single organizer-authored paper for this entry, so it is cited through these pages.
7. Zhou, Q., Pang, G., Tian, Y., He, S., and Chen, J. (2024). AnomalyCLIP: Object-agnostic prompt learning for zero-shot anomaly detection. In *Proc. ICLR 2024*. arXiv:2310.18961. Code: github.com/zqhang/AnomalyCLIP.
8. Cao, Y., Zhang, J., Frittoli, L., Cheng, Y., Shen, W., and Boracchi, G. (2024). AdaCLIP: Adapting CLIP with hybrid learnable prompts for zero-shot anomaly detection. In *Proc. ECCV 2024*. arXiv:2407.15795.
9. Li, X., Huang, Z., Xue, F., and Zhou, Y. (2024). MuSc: Zero-shot industrial anomaly classification and segmentation with mutual scoring of the unlabeled images. In *Proc. ICLR 2024*. arXiv:2401.16753. Code: github.com/xrli-U/MuSc.
10. Damm, S., Laszkiewicz, M., Lederer, J., and Fischer, A. (2025). AnomalyDINO: Boosting patch-based few-shot anomaly detection with DINOv2. In *Proc. WACV 2025*. arXiv:2405.14529.
11. Ma, W., Zhang, X., Yao, Q., Tang, F., Wu, C., Li, Y., Yan, R., Jiang, Z., and Zhou, S. K. (2025). AA-CLIP: Enhancing zero-shot anomaly detection via anomaly-aware CLIP. In *Proc. CVPR 2025*, pp. 4744–4754. arXiv:2503.06661.
12. Fang, Q., Lv, W., and Su, Q. (2025). AF-CLIP: Zero-shot anomaly detection via anomaly-focused CLIP adaptation. In *Proc. ACM MM 2025*, pp. 4846–4855. arXiv:2507.19949.
13. Zhu, J., Ong, Y.-S., Shen, C., and Pang, G. (2025). Fine-grained abnormality prompt learning for zero-shot anomaly detection. In *Proc. ICCV 2025*, pp. 22241–22251. arXiv:2410.10289. Code: github.com/mala-lab/FAPrompt.
14. Huang, P.-H., Li, J.-L., Huang, P.-H., Chang, M.-C., and Chen, W.-C. (2026). PatchEAD: Unifying industrial visual prompting frameworks for patch-exclusive anomaly detection. In *Proc. WACV 2026*. arXiv:2509.25856.
15. Jiang, X., Li, J., Deng, H., Liu, Y., Gao, B.-B., Zhou, Y., Li, J., Wang, C., and Zheng, F. (2025). MMAD: A comprehensive benchmark for multimodal large language models in industrial anomaly detection. In *Proc. ICLR 2025*. arXiv:2410.09453. Code: github.com/jam-cc/MMAD.
16. Cohen, N., and Hoshen, Y. (2020). Sub-image anomaly detection with deep pyramid correspondences. arXiv:2005.02357.
17. Roth, K., Pemula, L., Zepeda, J., Schölkopf, B., Brox, T., and Gehler, P. (2022). Towards total recall in industrial anomaly detection. In *Proc. CVPR 2022*. arXiv:2106.08265.
18. Lv, W., Su, Q., and Xu, W. (2025). One-for-all few-shot anomaly detection via instance-induced prompt learning (IIPAD). In *Proc. ICLR 2025*.
19. Zagoruyko, S., and Komodakis, N. (2016). Wide residual networks. In *Proc. BMVC 2016*. arXiv:1605.07146.
20. Digitimes (2025). Pegatron automotive electronics and servers growth outlook, reducing iPhone dependence. https://apps.digitimes.com/news/a20251113PD205/pegatron-automotive-electronics-iphone-servers-growth.html (accessed 2026-12-24). Press source, not a Pegatron filing.
21. craft.co. Pegatron company profile (products, facilities, founding year). https://craft.co/pegatron (accessed 2026-12-24). Aggregator profile, not a Pegatron filing.
22. Li, C.-L., Sohn, K., Yoon, J., and Pfister, T. (2021). CutPaste: Self-supervised learning for anomaly detection and localization. In *Proc. CVPR 2021*, pp. 9664–9674. arXiv:2104.04015.
