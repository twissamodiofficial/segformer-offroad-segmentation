"""Confusion matrices of a trained model on the VALIDATION split (for error analysis).

  python -m scripts.confusion_matrix --checkpoint checkpoints/b2_dice/best.pt --model b2

One pass over every validation frame, scored at full mask size like evaluate(). Saves:
  <prefix>.json   overall and per-scene 8x8 pixel counts (row = true class, column = predicted class)
  <prefix>.npz    one 8x8 table per frame, with each frame's scene and image name, so frames can be ranked
                  afterwards (see scripts/visualize.py --worst) without running the model again
  <prefix>.png    heatmap of the overall matrix, each row as a share of that class's pixels
  <prefix>_per_scene.png   the same heatmap for every scene
The test split is deliberately not an option here: error analysis is for understanding, and anything
we change because of it must be judged on validation.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file; works without a display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

from src.data.dataset import GooseSegmentationDataset  # noqa: E402
from src.eval.error_analysis import frame_confusion, row_normalised, top_confusions  # noqa: E402
from src.eval.evaluate import logits_to_labels  # noqa: E402
from src.eval.metrics import SegmentationMetrics  # noqa: E402
from src.labels import CLASS_NAMES, NUM_CLASSES  # noqa: E402
from src.models.segformer import SegformerLogits  # noqa: E402
from src.train.config import MODEL_CHECKPOINTS  # noqa: E402


def score_confusion(model, dataset, device, batch_size=4, num_workers=0):
    """The loop of evaluate(), but also keeping one confusion table per frame.

    Returns (metrics, frame_tables, scenes): the overall metrics object, an array of shape
    (frames, classes, classes), and each frame's scene name, all in dataset order.
    """
    model.eval()
    metrics = SegmentationMetrics(NUM_CLASSES)
    frame_tables, scenes = [], []
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    with torch.no_grad():
        for images, full_masks, batch_scenes in loader:
            logits = model(images.to(device))
            predictions = logits_to_labels(logits, size=tuple(full_masks.shape[-2:])).cpu()
            metrics.update(predictions, full_masks)
            for prediction, target, scene in zip(predictions, full_masks, batch_scenes):
                frame_tables.append(frame_confusion(prediction, target, NUM_CLASSES))
                scenes.append(scene)
    return metrics, np.stack(frame_tables), scenes


def draw_matrix(axis, confusion: np.ndarray, title: str, row_labels: bool = True):
    """One heatmap: each row is a true class shown as shares (so the diagonal is the share found)."""
    shares = row_normalised(confusion)
    image = axis.imshow(shares, cmap="Blues", vmin=0, vmax=1)  # one hue: light = few pixels, dark = many
    axis.set_xticks(range(NUM_CLASSES), CLASS_NAMES, rotation=40, ha="right")
    if row_labels:
        totals = confusion.sum(axis=1)
        axis.set_yticks(range(NUM_CLASSES), [f"{name}  ({total / 1e6:,.2f}M px)" for name, total in zip(CLASS_NAMES, totals)])
        axis.set_ylabel("true class")
    else:
        axis.set_yticks([])
    axis.set_xlabel("predicted class")
    axis.set_title(title)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if shares[i, j] >= 0.005:  # tiny cells stay blank so the picture stays readable
                axis.text(j, i, f"{shares[i, j]:.1%}", ha="center", va="center", fontsize=8,
                          color="white" if shares[i, j] > 0.5 else "#222222")
    return image


def save_overall_figure(confusion: np.ndarray, path: Path, title: str) -> None:
    figure, axis = plt.subplots(figsize=(9.5, 8))
    image = draw_matrix(axis, confusion, title)
    figure.colorbar(image, ax=axis, fraction=0.046, label="share of the true class's pixels")
    figure.tight_layout()
    figure.savefig(path, dpi=130, bbox_inches="tight")  # tight: long class names must not be cut off
    plt.close(figure)


def save_per_scene_figure(per_scene: dict, path: Path) -> None:
    figure, axes = plt.subplots(1, len(per_scene), figsize=(7.2 * len(per_scene), 7.5), squeeze=False)
    for axis, (scene, confusion) in zip(axes[0], per_scene.items()):
        image = draw_matrix(axis, confusion, scene, row_labels=axis is axes[0, 0])
    figure.colorbar(image, ax=axes.ravel().tolist(), fraction=0.02, label="share of the true class's pixels")
    figure.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(figure)


def print_top(confusion: np.ndarray, heading: str, k: int) -> None:
    print(f"\n{heading}")
    for true, predicted, share, pixels in top_confusions(confusion, CLASS_NAMES, k=k, by="share"):
        print(f"  {true:<22} -> {predicted:<22} {share:6.1%}  ({pixels / 1e6:,.2f}M px)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="best.pt written by scripts/train.py")
    parser.add_argument("--model", default="b0", choices=list(MODEL_CHECKPOINTS), help="size the checkpoint was trained as")
    parser.add_argument("--limit", type=int, default=None, help="only the first N frames (smoke test; output is named *_first<N>)")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--out-prefix", default=None,
                        help="output path without extension (default: results/confusion_<run>_val)")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    run = checkpoint_path.parent.name
    suffix = f"_first{args.limit}" if args.limit else ""
    prefix = Path(args.out_prefix) if args.out_prefix else Path("results") / f"confusion_{run}_val{suffix}"
    prefix.parent.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SegformerLogits(MODEL_CHECKPOINTS[args.model])
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu")["model"])
    model.to(device)

    full_dataset = GooseSegmentationDataset("val", return_full_mask=True)
    dataset = Subset(full_dataset, range(args.limit)) if args.limit else full_dataset
    print(f"device {device}; scoring {len(dataset)} validation frames", flush=True)

    metrics, frame_tables, scenes = score_confusion(model, dataset, device, num_workers=args.num_workers)
    confusion = metrics.confusion_matrix().numpy()
    # The per-frame tables must add up to the overall matrix: a cheap check that nothing was lost.
    if not np.array_equal(frame_tables.sum(axis=0), confusion):
        raise RuntimeError("the per-frame confusion tables do not add up to the overall matrix")
    print(f"mean IoU from this pass: {metrics.compute()['mean_iou']:.4f} (compare with the run's results JSON)")

    scene_array = np.array(scenes)
    per_scene = {scene: frame_tables[scene_array == scene].sum(axis=0) for scene in sorted(set(scenes))}
    image_names = [full_dataset.rows[i]["image_path"] for i in range(len(dataset))]

    record = {
        "checkpoint": str(checkpoint_path),
        "split": "val",
        "frames": len(dataset),
        "class_names": list(CLASS_NAMES),
        "confusion_pixels": confusion.tolist(),  # row = true class, column = predicted class
        "per_scene_confusion_pixels": {scene: table.tolist() for scene, table in per_scene.items()},
        "mean_iou": metrics.compute()["mean_iou"],
    }
    prefix.with_suffix(".json").write_text(json.dumps(record, indent=2))
    # Frame position = index in the validation dataset, the same index scripts/visualize.py uses.
    np.savez_compressed(prefix.with_suffix(".npz"), frame_confusion=frame_tables, scenes=scene_array,
                        image_names=np.array(image_names), class_names=np.array(CLASS_NAMES))
    save_overall_figure(confusion, prefix.with_suffix(".png"), f"{run}: validation confusion matrix ({len(dataset)} frames)")
    per_scene_path = prefix.with_name(prefix.name + "_per_scene.png")
    save_per_scene_figure(per_scene, per_scene_path)

    print_top(confusion, "Biggest mistakes overall, by share of the true class:", 8)
    print("\nBiggest mistakes by pixel count:")
    for true, predicted, share, pixels in top_confusions(confusion, CLASS_NAMES, k=8, by="count"):
        print(f"  {true:<22} -> {predicted:<22} {pixels / 1e6:8,.2f}M px  ({share:.1%} of {true})")
    for scene, table in per_scene.items():
        print_top(table, f"Scene {scene}: top 3 by share", 3)
    print("\nsaved", prefix.with_suffix(".json"), prefix.with_suffix(".npz"), prefix.with_suffix(".png"), per_scene_path)


if __name__ == "__main__":
    main()
