"""Build a RealNet/AnomalyCLIP-style VisA layout from the raw VisA_20220922 release.

Output (symlinks, no copies):
  <out>/<cls>/test/ok/*.JPG            normal test images
  <out>/<cls>/test/bad/NNNN.JPG        anomalous test images
  <out>/<cls>/ground_truth/bad/NNNN.png masks, name-aligned with test/bad
  <out>/meta.json                      AnomalyCLIP-style index (used by FB-CLIP)
"""
import csv, json, os, sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = list(csv.DictReader(open(src / "split_csv" / "1cls.csv")))
counters = {}
meta = {"train": {}, "test": {}}
for r in rows:
    cls, split, label, img, mask = r["object"], r["split"], r["label"], r["image"], r["mask"]
    if split != "test":
        continue
    meta["test"].setdefault(cls, [])
    anomaly = 0 if label == "normal" else 1
    kind = "ok" if anomaly == 0 else "bad"
    i = counters.get((cls, kind), 0); counters[(cls, kind)] = i + 1
    name = f"{i:04d}"
    img_dst = out / cls / "test" / kind / f"{name}{Path(img).suffix}"
    img_dst.parent.mkdir(parents=True, exist_ok=True)
    if not img_dst.exists():
        os.symlink(src / img, img_dst)
    mask_rel = ""
    if anomaly == 1:
        m_dst = out / cls / "ground_truth" / "bad" / f"{name}.png"
        m_dst.parent.mkdir(parents=True, exist_ok=True)
        if not m_dst.exists():
            os.symlink(src / mask, m_dst)
        mask_rel = str(Path(cls, "ground_truth", "bad", f"{name}.png"))
    meta["test"][cls].append(dict(img_path=str(Path(cls, "test", kind, f"{name}{Path(img).suffix}")),
                                  mask_path=mask_rel, cls_name=cls, specie_name="", anomaly=anomaly))
json.dump(meta, open(out / "meta.json", "w"), indent=1)
for cls, items in meta["test"].items():
    n_bad = sum(x["anomaly"] for x in items)
    print(f"{cls:12s} test={len(items):4d} anomaly={n_bad:4d}")
