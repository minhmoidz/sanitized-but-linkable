"""Link sanitized chest radiographs to earlier radiographs of the same patients.

    python score.py nih      /path/to/ChestX-ray14/images
    python score.py chexpert /path/to/CheXpert-v1.0
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import Resize

from models import Inverter, Verifier, load, sanitizer

DATA = Path(__file__).parent / "data"
VERIFIERS = ("reference", "independent")
ATTACKS = {
    "raw": (None,),
    "direct": ("prichexy_net", "blur_2"),
    "inverted": ("prichexy_net", "blur_2", "blur_1.5", "blur_1"),
    "inverted_wide": ("privacy_net", "blur_2"),
}


def read_pairs(file):
    """One pair per line: query, reference."""
    return [line.split() for line in (DATA / file).read_text().splitlines()]


def read_image(path):
    """Grayscale, center crop to a square, 256 x 256."""
    image = Image.open(path).convert("L")
    width, height = image.size
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    return np.asarray(Resize((256, 256))(image.crop((left, top, left + side, top + side))))


def load_dataset(name, root):
    """Images of the queries and of the references, each with the rows of the positive pairs and of the gallery.

    The gallery has one query and one reference per patient; all its pairs of different patients are negatives.
    """
    gallery = read_pairs(f"{name}_gallery.txt")
    positives = read_pairs("nih_positives.txt") if name == "nih" else gallery
    sides = []
    for side in (0, 1):
        files = sorted({pair[side] for pair in positives + gallery})
        row = {file: i for i, file in enumerate(files)}
        images = np.stack([read_image(root / file) for file in files])
        sides.append((images, [row[p[side]] for p in positives], [row[p[side]] for p in gallery]))
    return sides


def recipient_view(attack, name, file, weights, device):
    """What the recipient scores: the raw query, its 8-bit release, or the release after an inverter."""
    if attack == "raw":
        return torch.nn.Identity()
    sanitize = sanitizer(name, weights, device)

    def release(x):
        return (sanitize(x).clamp(0, 1) * 255).round() / 255

    if attack == "direct":
        return release
    kind, channels = ("wide", 64) if attack == "inverted_wide" else ("standard", 32)
    invert = load(Inverter(channels), weights / "inverters" / kind / file, device)
    return lambda x: invert(release(x))


@torch.no_grad()
def embed(verifier, images, view, device):
    out = []
    for batch in np.array_split(images, max(1, len(images) // 32)):
        x = torch.from_numpy(batch).unsqueeze(1).float().to(device) / 255
        out.append(verifier(view(x)).double().cpu())
    return torch.cat(out).numpy()


def metrics(positives, negatives):
    """AUC, and the percentage of positives above the threshold at 1% and 0.1% false-positive rate."""
    negatives = np.sort(negatives)
    below = np.searchsorted(negatives, positives, "left") + np.searchsorted(negatives, positives, "right")
    auc = below.mean() / 2 / len(negatives)
    tpr = [(positives > negatives[-1 - int(fpr * len(negatives))]).mean() for fpr in (0.01, 0.001)]
    return 100 * np.array([auc, *tpr])


def score(verifier, view, dataset, device):
    (q_images, q_pos, q_gal), (r_images, r_pos, r_gal) = dataset
    q = embed(verifier, q_images, view, device)
    r = embed(verifier, r_images, torch.nn.Identity(), device)
    w = verifier.fc_end.weight[0].detach().double().cpu().numpy()      # the bias does not change the ranking
    positives = np.abs(q[q_pos] - r[r_pos]) @ w
    gallery = np.stack([np.abs(e - r[r_gal]) @ w for e in q[q_gal]])
    return metrics(positives, gallery[~np.eye(len(gallery), dtype=bool)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=("nih", "chexpert"))
    parser.add_argument("images", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--only", default="", help="score only the rows whose name contains this text")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = load_dataset(args.dataset, args.images)
    print(f"{'attack/verifier/sanitizer':42}{'AUC':>8}{'TPR@1%':>9}{'TPR@0.1%':>10}")
    rows = [(attack, family, name) for attack, names in ATTACKS.items() for family in VERIFIERS for name in names]
    for attack, family, name in rows:
        label = "/".join(filter(None, (attack, family, name)))
        if args.only not in label:
            continue
        runs = []
        for k in range(3):
            file = f"{name}_run{k}.pth" if name else f"run{k}.pth"
            verifier = load(Verifier(), args.weights / "verifiers" / family / attack / file, device)
            view = recipient_view(attack, name, file, args.weights, device)
            runs.append(score(verifier, view, dataset, device))
        auc, tpr1, tpr01 = np.mean(runs, axis=0)
        print(f"{label:42}{auc:8.2f}{tpr1:9.2f}{tpr01:10.2f}", flush=True)


if __name__ == "__main__":
    main()
