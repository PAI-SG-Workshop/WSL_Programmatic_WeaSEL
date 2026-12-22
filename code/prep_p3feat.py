"""prep_p3feat.py - Crop36 -> frozen ResNet-18 (ImageNet) 512-d global features: data/crop36_r18.npz. 1-2 min GPU.

    python p3/prep_p3feat.py
Input of the CPU collection (clustering and dimensionality reduction). Same 64 px crops and 128 px RGB
preprocessing as the Phase 1 anomaly jobs; feature = global average pool after layer4.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import DATA, Run, common  # noqa: E402


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, meta = common.load_crops(dev)
    r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1).to(dev).eval()
    r.fc = torch.nn.Identity()
    m = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    s = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = {}
    with torch.no_grad():
        for split in ("train", "test"):
            x, y = data[split]
            fs = []
            for i in range(0, len(x), 512):
                b = F.interpolate((x[i:i + 512] + 1) / 2, size=128, mode="bilinear", align_corners=False)
                fs.append(r((b.repeat(1, 3, 1, 1) - m) / s).float().cpu())
            out[f"f_{split}"] = torch.cat(fs).numpy().astype(np.float32)
            out[f"y_{split}"] = y.cpu().numpy()
    np.savez_compressed(DATA / "crop36_r18.npz", classes=np.array(meta["classes"]), **out)
    # runq treats a dependency as passed only if it wrote a pass result -> record the prep step as one
    Run("prep_p3feat", "PREP", "prep", 30).finish("pass", "features written", "crops", len(out["f_train"]) +
                                                  len(out["f_test"]), notes="Crop36 ResNet-18 512-d features")
    print(f"PREP: OK train {out['f_train'].shape} test {out['f_test'].shape} -> {DATA / 'crop36_r18.npz'}")


if __name__ == "__main__":
    main()
