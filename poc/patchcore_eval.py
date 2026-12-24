#!/usr/bin/env python3
"""PatchCore (Roth et al., CVPR 2022) 1-shot baseline on VisA, for comparison with FB-CLIP (report section 3.3).

Everything that is not the model follows FB-CLIP's 3.3 run:
  * test set, labels and masks: FB-CLIP's dataset loader (dataset.py) on poc/data/visa
  * image geometry: bicubic resize to 518 x 518 + center crop (FB-CLIP get_transform)
  * mask geometry and binarisation: FB-CLIP get_transform target transform, mask > 0.5
  * pixel maps: bilinear upsampling to 518 x 518, Gaussian filter sigma = 4
  * metrics: FB-CLIP metrics.py (image AUROC/AP, pixel AUROC, AUPRO with its cal_pro_score)
The only model-dependent input change is the normalisation constants: WideResNet-50 was
pretrained with ImageNet statistics, so ImageNet mean/std are used instead of CLIP's.

The one normal reference per class (1-shot) is drawn from the VisA train split with a fixed seed.
This is our own run from downloaded code and weights (torchvision ImageNet WRN-50-2).
"""
import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from scipy.ndimage import gaussian_filter
from torchvision import transforms as T

HERE = Path(__file__).resolve().parent
FBCLIP_DIR = HERE / "external" / "FB-CLIP"
sys.path.insert(0, str(FBCLIP_DIR))
from dataset import Dataset, generate_class_info  # noqa: E402
from utils import get_transform  # noqa: E402
from metrics import image_level_metrics, pixel_level_metrics  # noqa: E402

IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)


class PatchFeatures(torch.nn.Module):
    """PatchCore feature extractor: WRN-50-2 layer2 + layer3, 3x3 local average, 1024-d."""

    def __init__(self, out_dim=1024):
        super().__init__()
        self.net = torchvision.models.wide_resnet50_2(
            weights=torchvision.models.Wide_ResNet50_2_Weights.IMAGENET1K_V1).eval()
        self.out_dim = out_dim

    @torch.no_grad()
    def forward(self, x):
        m = self.net
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        x = m.layer1(x)
        f2 = m.layer2(x)
        f3 = m.layer3(f2)
        f2 = F.avg_pool2d(f2, 3, 1, 1)
        f3 = F.avg_pool2d(f3, 3, 1, 1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([f2, f3], dim=1)                       # B, 1536, H, W
        B, C, H, W = f.shape
        f = f.permute(0, 2, 3, 1).reshape(B * H * W, 1, C)
        f = F.adaptive_avg_pool1d(f, self.out_dim).reshape(B, H * W, self.out_dim)
        return f, (H, W)


def pick_references(raw, classes, seed):
    """One random normal training image per class (1-shot), fixed by seed."""
    rows = list(csv.DictReader(open(raw / "split_csv" / "1cls.csv")))
    rng = random.Random(seed)
    refs = {}
    for cls in classes:
        pool = sorted(r["image"] for r in rows
                      if r["object"] == cls and r["split"] == "train" and r["label"] == "normal")
        refs[cls] = rng.choice(pool)
    return refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data" / "visa"))
    ap.add_argument("--raw", default="/media/bspubuntu/4TBWDNAS/pega/assets_local/visa")
    ap.add_argument("--out", default=str(HERE / "results" / "patchcore_visa_1shot"))
    ap.add_argument("--image_size", type=int, default=518)
    ap.add_argument("--sigma", type=float, default=4)
    ap.add_argument("--test_batch_size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=111)
    ap.add_argument("--classes", nargs="*", default=None)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    classes = args.classes or generate_class_info("visa")[0]
    raw = Path(args.raw)

    # Preprocessing identical to FB-CLIP geometry; ImageNet normalisation for the backbone.
    fb_pre, fb_mask_tf = get_transform(args)
    img_tf = T.Compose([
        T.Resize((args.image_size, args.image_size), interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(args.image_size),
        T.ToTensor(),
        T.Normalize(IMNET_MEAN, IMNET_STD),
    ])

    refs = pick_references(raw, classes, args.seed)
    model = PatchFeatures().to(dev)

    def load_ref(rel):
        img = Image.open(raw / rel).convert("RGB")
        return img_tf(img).unsqueeze(0).to(dev)

    ds = Dataset(root=args.data, transform=img_tf, target_transform=fb_mask_tf,
                 dataset_name="visa", mode="test")

    results_per_class = {}
    print(f"{'class':<12}{'PixAUROC':>10}{'PixAUPRO':>10}{'ImgAUROC':>10}{'ImgAP':>10}{'ms/img':>9}")
    for cls in classes:
        # 1) memory bank from the single reference image
        with torch.no_grad():
            ref_feat, (H, W) = model(load_ref(refs[cls]))
        bank = ref_feat.reshape(-1, ref_feat.shape[-1])       # (H*W, 1024)

        idx = [i for i, d in enumerate(ds.data_all) if d["cls_name"] == cls]
        loader = torch.utils.data.DataLoader(
            torch.utils.data.Subset(ds, idx), batch_size=args.test_batch_size,
            shuffle=False, num_workers=2, pin_memory=True)

        res = {"gt_sp": [], "pr_sp": [], "imgs_masks": [], "anomaly_maps": []}
        t_total, n_img = 0.0, 0
        for batch in loader:
            x = batch["img"].to(dev)
            mask = batch["img_mask"].clone()
            mask[mask > 0.5] = 1
            mask[mask <= 0.5] = 0
            res["imgs_masks"].append(mask.byte())
            res["gt_sp"].extend(torch.as_tensor(batch["anomaly"]).cpu())

            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            with torch.no_grad():
                feat, _ = model(x)                             # B, H*W, 1024
                dist = torch.cdist(feat, bank.unsqueeze(0).expand(feat.shape[0], -1, -1))
                patch_score = dist.min(dim=-1).values.reshape(-1, 1, H, W)
                amap = F.interpolate(patch_score, size=(args.image_size, args.image_size),
                                     mode="bilinear", align_corners=False).cpu().numpy()
            if dev == "cuda":
                torch.cuda.synchronize()
            t_total += time.time() - t0
            n_img += x.shape[0]

            maps = []
            for a in amap:
                a = gaussian_filter(a[0], sigma=args.sigma)     # FB-CLIP: Gaussian smoothing
                maps.append(a)
            maps = np.stack(maps)[:, None]                     # B,1,518,518
            res["anomaly_maps"].append(torch.from_numpy(maps).float())
            res["pr_sp"].extend(list(maps.reshape(maps.shape[0], -1).max(axis=1)))

        res["imgs_masks"] = torch.cat(res["imgs_masks"]).numpy()
        res["anomaly_maps"] = torch.cat(res["anomaly_maps"]).numpy()
        res["gt_sp"] = [int(v) for v in res["gt_sp"]]
        res["pr_sp"] = [float(v) for v in res["pr_sp"]]

        obj = {cls: res}
        m = {
            "pixel_auroc": float(pixel_level_metrics(obj, cls, "pixel-auroc")),
            "pixel_aupro": float(pixel_level_metrics(obj, cls, "pixel-aupro")),
            "image_auroc": float(image_level_metrics(obj, cls, "image-auroc")),
            "image_ap": float(image_level_metrics(obj, cls, "image-ap")),
            "ms_per_image": 1000 * t_total / max(n_img, 1),
            "n_test": len(idx),
            "reference": refs[cls],
        }
        results_per_class[cls] = m
        print(f"{cls:<12}{m['pixel_auroc']*100:>10.1f}{m['pixel_aupro']*100:>10.1f}"
              f"{m['image_auroc']*100:>10.1f}{m['image_ap']*100:>10.1f}{m['ms_per_image']:>9.1f}",
              flush=True)

    keys = ["pixel_auroc", "pixel_aupro", "image_auroc", "image_ap", "ms_per_image"]
    mean = {k: float(np.mean([results_per_class[c][k] for c in classes])) for k in keys}
    print(f"{'MEAN':<12}{mean['pixel_auroc']*100:>10.1f}{mean['pixel_aupro']*100:>10.1f}"
          f"{mean['image_auroc']*100:>10.1f}{mean['image_ap']*100:>10.1f}{mean['ms_per_image']:>9.1f}")

    summary = {
        "method": "PatchCore (WRN-50-2 layer2+3, 3x3 avg, 1024-d, no coreset; 1-shot)",
        "note": "Our own run from downloaded code and torchvision ImageNet weights.",
        "image_size": args.image_size, "sigma": args.sigma, "seed": args.seed,
        "per_class": results_per_class, "mean": mean,
    }
    (out / "results.json").write_text(json.dumps(summary, indent=2))
    print(f"saved {out / 'results.json'}")


if __name__ == "__main__":
    main()
