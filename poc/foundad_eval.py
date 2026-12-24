"""FoundAD (ICLR 2026) inference-only evaluation on VisA with the released 1-shot checkpoint.

No training. Uses the official projector + predictor code from ymxlzgy/FoundAD,
but swaps the Meta torch.hub DINOv3 loader (gated weights) for timm's
vit_base_patch16_dinov3.lvd1689m, which is ungated and carries the same LVD-1689M weights.
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F, timm
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score

FOUNDAD_SRC = Path(sys.argv[sys.argv.index("--foundad_src") + 1]) if "--foundad_src" in sys.argv else None
sys.path.insert(0, str(FOUNDAD_SRC))
import src.dinov2.models.vision_transformer as vit          # noqa: E402  official predictor code
from src.utils.metrics import calculate_pro                  # noqa: E402  official PRO implementation

p = argparse.ArgumentParser()
p.add_argument("--foundad_src", required=True)
p.add_argument("--ckpt", required=True)
p.add_argument("--data", required=True)
p.add_argument("--dinov3", required=True)
p.add_argument("--out", required=True)
p.add_argument("--K", type=int, default=6)        # K_top_visa from official config
p.add_argument("--size", type=int, default=512)   # crop_size from official config
p.add_argument("--n_layer", type=int, default=3)
p.add_argument("--block", type=int, default=None, help="override block index (debug)")
p.add_argument("--no_norm", action="store_true", help="debug: skip final norm")
p.add_argument("--classes", nargs="*", default=None)
args = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"

# ---- encoder: timm DINOv3 ViT-B/16, same as official get_intermediate_layers(n=3)[0]
enc = timm.create_model("vit_base_patch16_dinov3.lvd1689m", pretrained=False, img_size=args.size,
                        pretrained_cfg_overlay=dict(file=args.dinov3)).eval().to(dev)
n_prefix = enc.num_prefix_tokens  # cls + 4 registers, dropped as in official code
block_idx = args.block if args.block is not None else len(enc.blocks) - args.n_layer  # official: first of last n blocks

# ---- projector (predictor) from the official checkpoint
ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
num_patches = enc.patch_embed.num_patches
pred = vit.vit_predictor(num_patches=num_patches, embed_dim=768, predictor_embed_dim=384, depth=6,
                         if_pe=False, feat_normed=False).eval().to(dev)
pred.load_state_dict(ck["predictor"])
assert ck.get("projector") in (None, {}, []), "unexpected projector entry for dinov3 config"

@torch.inference_mode()
def features(x):
    feats = enc.forward_intermediates(x, indices=[block_idx], norm=not args.no_norm, output_fmt="NLC",
                                      intermediates_only=True)[0]
    # timm may or may not strip the cls/register prefix for NLC output; keep patch tokens only
    if feats.shape[1] == num_patches + n_prefix:
        feats = feats[:, n_prefix:, :]
    assert feats.shape[1] == num_patches, feats.shape
    return feats  # [B, P, 768]

mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
def load(path, mask=False):
    if mask:  # VisA masks are stored as 0/1, not 0/255; resize nearest and threshold >0
        im = Image.open(path).convert("L").resize((args.size, args.size), Image.NEAREST)
        return torch.from_numpy((np.array(im) > 0).astype(np.float32))[None, None]
    im = Image.open(path).convert("RGB").resize((args.size, args.size), Image.BILINEAR)
    t = torch.from_numpy(np.array(im)).float() / 255.0
    return t[None, None] if mask else t.permute(2, 0, 1)[None]

meta = json.load(open(Path(args.data) / "meta.json"))["test"]
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
summary = {}
torch.set_grad_enabled(False)
for cls, items in meta.items():
    if args.classes and cls not in args.classes:
        continue
    t0 = time.time()
    img_scores, labels, pix_maps, masks = [], [], [], []
    for it in items:
        x = ((load(Path(args.data) / it["img_path"]).to(dev) - mean) / std)
        f = features(x)
        l = F.mse_loss(f, pred(f), reduction="none").mean(dim=2)            # [1, P]
        img_scores.append(torch.topk(l, args.K, dim=1).values.mean().item())
        h = w = int(math.sqrt(l.size(1)))
        pix = F.interpolate(l.view(1, 1, h, w), size=(args.size, args.size), mode="bilinear", align_corners=False)
        pix_maps.append(pix[0, 0].cpu().numpy())
        m = (load(Path(args.data) / it["mask_path"], mask=True)[0, 0].numpy() > 0) if it["mask_path"] else np.zeros((args.size, args.size), bool)
        masks.append(m); labels.append(it["anomaly"])
    pix_maps = np.stack(pix_maps); masks = np.stack(masks).astype(np.int32)
    pix_norm = (pix_maps - pix_maps.min()) / (pix_maps.max() - pix_maps.min() + 1e-8)
    s = np.array(img_scores); y = np.array(labels)
    r = dict(I_AUROC=roc_auc_score(y, s), I_AP=average_precision_score(y, s),
             P_AUROC=roc_auc_score(masks.ravel(), pix_norm.ravel()),
             PRO=calculate_pro(masks, pix_norm, max_steps=200, expect_fpr=0.3))
    summary[cls] = {k: round(float(v) * 100, 2) for k, v in r.items()}
    print(f"{cls:12s} " + " ".join(f"{k}={v:6.2f}" for k, v in summary[cls].items()) + f"  ({time.time()-t0:.0f}s)", flush=True)
mean_row = {k: round(float(np.mean([summary[c][k] for c in summary if c != "MEAN"])), 2) for k in next(iter(summary.values()))}
summary["MEAN"] = mean_row
print("MEAN         " + " ".join(f"{k}={v:6.2f}" for k, v in mean_row.items()))
json.dump(summary, open(out / "foundad_visa_1shot.json", "w"), indent=1)
