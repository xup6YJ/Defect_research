# Defect_research

Zero- and few-shot industrial defect detection: a survey of two recent papers and a set of
reproduction experiments on VisA. This repository holds the assignment report, the presentation,
a Chinese explainer of the two papers, and the PoC scripts.

Papers covered:

- **FB-CLIP** (CVPR 2026, zero-shot), arXiv:2603.19608
- **FoundAD** (ICLR 2026, few-shot), arXiv:2510.01934

## Repository layout

```
Defect_research/
├── report/
│   ├── report.md          Assignment report (English), source of the PDF
│   └── report.pdf         Rendered report, 4–5 pages, page-numbered
├── presentation/
│   ├── slides.html        Slide deck source
│   └── slides.pdf         Rendered slides
├── notes/
│   └── paper_explainer_zh.md   Chinese explainer of both papers (public)
├── poc/
│   ├── prepare_visa.py    Builds the VisA layout used by FB-CLIP and our scripts
│   ├── patchcore_eval.py  PatchCore 1-shot baseline on VisA (our own run)
│   ├── foundad_eval.py    FoundAD inference-only evaluation on VisA (our own run)
│   ├── data/              (ignored) VisA layout created by prepare_visa.py
│   ├── external/          (ignored) cloned FB-CLIP and FoundAD repositories
│   └── results/           (ignored) outputs of the scripts
├── Claude.md              Project instructions and report format rules
├── .gitignore
└── README.md
```

Ignored by design (see `.gitignore`): datasets, cloned external repositories, checkpoints
(`*.pth`, `*.pt`, `*.safetensors`), the local Python environment, and `poc/results/`. The report
states every number that comes from these outputs.

## Reproducing the experiments

Paths below are relative to `poc/`. The VisA raw release (`VisA_20220922`) is not included and must
be downloaded separately.

1. **Build the VisA layout.** Point the script at the raw release (the folder containing
   `split_csv/1cls.csv`):

   ```bash
   python prepare_visa.py <raw_VisA_dir> data/visa
   ```

2. **FB-CLIP (zero-shot).** Clone the official repository into `external/FB-CLIP` and place the
   released MVTec-trained checkpoint there. Run its test script on `data/visa` with the settings in
   report section 3.3. The script's defaults match that setup: image size 518, Gaussian σ = 4,
   batch size 8, seed 111, depth 9, n_ctx 12, t_n_ctx 4. Check the arguments in
   `external/FB-CLIP/test_realAD_by_class.py` and the VisA run in `results/` before reusing them.

3. **PatchCore (1-shot baseline).** The script reuses FB-CLIP's dataset loader, mask transform and
   metric code from `external/FB-CLIP`, so step 2 must come first. It needs the raw VisA directory for
   the 1-shot reference images:

   ```bash
   python patchcore_eval.py --raw <raw_VisA_dir>
   ```

   Output: `results/patchcore_visa_1shot/results.json`. The reference image per class is chosen
   with seed 111, one seed only.

4. **FoundAD (few-shot).** Clone the FoundAD repository, obtain its VisA 1-shot checkpoint, and run
   inference only. The script uses the official projector and scoring code and a timm DINOv3 backbone
   in place of the gated `torch.hub` loader:

   ```bash
   python foundad_eval.py --foundad_src <FoundAD_repo> --ckpt <visa_1shot.pth> \
       --data data/visa --dinov3 <dinov3 model> --out results/foundad
   ```

   Our run did not reproduce the paper's VisA numbers. The report documents this as a finding.

Timing numbers in the report come from a single NVIDIA RTX 4090 (report section 3.3).

## Rendering the report

`report/report.pdf` is produced from `report/report.md`: the markdown is converted to HTML with the
Python `markdown` package (tables enabled), and headless Chrome prints the HTML to PDF with a
page-number footer.

## AI tools

The assignment was done with free AI tools only: Claude Code running Claude Haiku 5.5 on a free-tier
plan, WebSearch for literature checks, and command-line downloads (gdown, curl).

## Licence and caveats

- The FoundAD code is listed as MIT in the report's references. The licence of the released weights
  for either paper is not established here and should be checked before any industrial use.
- Company information in report section 4 comes from press and aggregator sites, not Pegatron filings.
