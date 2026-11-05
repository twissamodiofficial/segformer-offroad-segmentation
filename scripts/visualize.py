"""Draw random validation frames with the model's prediction next to the ground truth.

  .venv/bin/python -m scripts.visualize --checkpoint checkpoints/b0_main/best.pt --n 6 --seed 0

Each row: photo | ground truth | prediction | errors (grey right, white wrong, black unlabelled).
Only the validation split can be drawn: the test split stays unseen until the final evaluation.
The same --seed always picks the same frames, so a figure can be reproduced or compared across models.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file; no window needed (works on the cluster too)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from src.data.dataset import IMAGENET_MEAN, IMAGENET_STD, GooseSegmentationDataset  # noqa: E402
from src.eval.evaluate import logits_to_labels  # noqa: E402
from src.eval.metrics import SegmentationMetrics  # noqa: E402
from src.eval.visualize import CLASS_COLORS_HEX, error_map, overlay  # noqa: E402
from src.labels import CLASS_NAMES, NUM_CLASSES  # noqa: E402
from src.models.segformer import SegformerLogits  # noqa: E402
from src.train.config import MODEL_CHECKPOINTS  # noqa: E402


def to_photo(image: torch.Tensor) -> np.ndarray:
    """Undo the dataset's normalisation: (3, h, w) float -> (h, w, 3) uint8 for display."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    photo = (image * std + mean).clamp(0, 1)
    return (photo * 255).round().byte().permute(1, 2, 0).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="best.pt written by scripts/train.py")
    parser.add_argument("--model", default="b0", choices=list(MODEL_CHECKPOINTS), help="size the checkpoint was trained as")
    parser.add_argument("--n", type=int, default=6, help="number of random frames")
    parser.add_argument("--seed", type=int, default=0, help="same seed, same frames")
    parser.add_argument("--out", default=None, help="PNG path (default: results/figures/<run>_val_seed<seed>.png)")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    out = Path(args.out) if args.out else Path("results/figures") / f"{checkpoint_path.parent.name}_val_seed{args.seed}.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    model = SegformerLogits(MODEL_CHECKPOINTS[args.model])
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu")["model"])
    model.eval()

    dataset = GooseSegmentationDataset("val", return_full_mask=True)
    indices = np.random.default_rng(args.seed).choice(len(dataset), size=min(args.n, len(dataset)), replace=False)
    print("val frame indices:", indices.tolist())

    figure, axes = plt.subplots(len(indices), 4, figsize=(19, 2.4 * len(indices) + 0.8), squeeze=False)
    for column, title in enumerate(("Photo", "Ground truth", "Prediction", "Errors")):
        axes[0, column].set_title(title)

    for row, index in enumerate(indices):
        image, full_mask, scene = dataset[int(index)]
        with torch.no_grad():
            logits = model(image[None])
        # For display everything is at the photo's (half) size, so the full-size mask is shrunk with
        # nearest-neighbour (never bilinear: it would invent labels like 3.5). The official scores
        # in results/ use the full-size mask; this is only for looking.
        height_width = tuple(image.shape[-2:])
        prediction = logits_to_labels(logits, size=height_width)[0]
        truth = F.interpolate(full_mask[None, None].float(), size=height_width, mode="nearest")[0, 0].long()

        metrics = SegmentationMetrics(NUM_CLASSES)
        metrics.update(prediction[None], truth[None])
        scores = metrics.compute()
        # Per-frame numbers, not a per-frame mean IoU: that mean gives a 20-pixel class the same weight as
        # a 250,000-pixel one, so a frame that looks perfect can score 0.4. Instead list each class's IoU
        # next to its share of the frame, so a 0.00 on a tiny class is visibly a tiny class.
        labelled_pixels = int(scores["support"].sum())
        lines = [f"{scene}", f"#{index}", f"pixel accuracy {scores['pixel_accuracy']:.1%}", ""]
        for name, iou, pixels in zip(CLASS_NAMES, scores["iou"].tolist(), scores["support"].tolist()):
            if pixels > 0:  # a class absent from this frame has no IoU
                lines.append(f"{name:<21} IoU {iou:.2f}  {pixels / labelled_pixels:6.2%}")

        photo, truth_np, prediction_np = to_photo(image), truth.numpy(), prediction.numpy()
        panels = (photo, overlay(photo, truth_np), overlay(photo, prediction_np), error_map(prediction_np, truth_np))
        for column, panel in enumerate(panels):
            axes[row, column].imshow(panel)
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
        axes[row, 0].set_ylabel("\n".join(lines), rotation=0, ha="right", va="center", fontsize=7,
                                fontfamily="monospace", labelpad=8)

    legend = [Patch(color=color, label=name) for color, name in zip(CLASS_COLORS_HEX, CLASS_NAMES)]
    legend += [Patch(color="#555555", label="correct"), Patch(color="#ffffff", ec="#999999", label="wrong"),
               Patch(color="#000000", label="unlabelled")]
    figure.legend(handles=legend, loc="lower center", ncol=6, frameon=False, fontsize=9)
    figure.tight_layout(rect=(0.04, 0.05, 1, 1))
    figure.savefig(out, dpi=110)
    print("saved", out)


if __name__ == "__main__":
    main()
