"""Score a baseline on one split and save the result under results/.

Run from the repo root:  .venv/bin/python -m scripts.eval_baseline constant --split val
Use --limit N to try it on the first N frames only (nothing is saved then).
"""

import argparse
import datetime
import json
import time
from pathlib import Path

import torch
from torch.utils.data import Subset

from src.data.dataset import GooseSegmentationDataset
from src.eval.evaluate import evaluate
from src.models.baselines import ConstantClass, PositionPrior
from src.models.segformer import SegformerLogits

CLASS_NAMES = ["artificial_structures", "artificial_ground", "natural_ground", "obstacle",
               "vehicle", "vegetation", "human", "sky"]  # training labels 0..7


def to_plain(scores: dict) -> dict:
    """Tensors -> lists/numbers so the scores can be written as JSON."""
    return {key: value.tolist() if hasattr(value, "tolist") else value for key, value in scores.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", choices=["constant", "position_prior", "segformer_untrained"])
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    dataset = GooseSegmentationDataset(args.split, return_full_mask=True)
    if args.limit:
        dataset = Subset(dataset, range(args.limit))

    if args.baseline == "constant":
        # Most common training class: vegetation (44% of train pixels), label 5.
        model = ConstantClass(class_index=CLASS_NAMES.index("vegetation"))
        settings = "every pixel = vegetation"
    elif args.baseline == "segformer_untrained":
        torch.manual_seed(0)  # the head is random, so fix the seed to make the result repeatable
        model = SegformerLogits("nvidia/mit-b0", num_classes=len(CLASS_NAMES))
        settings = "nvidia/mit-b0 pretrained encoder, randomly initialised decode head, seed 0"
    else:
        # Fitted on the train split only; masks are read without their images.
        train = GooseSegmentationDataset("train", augment=False)
        start = time.time()
        model = PositionPrior.fit(train.half_mask(i) for i in range(len(train)))
        print(f"fitted on {len(train)} train frames in {time.time() - start:.0f}s")
        settings = "most common training class at each pixel position (500x1024 table)"

    start = time.time()
    result = evaluate(model, dataset)
    seconds = time.time() - start
    print(f"{len(dataset)} frames in {seconds:.1f}s ({seconds / len(dataset):.2f}s per frame)")

    overall = result["overall"]
    print(f"mean IoU {overall['mean_iou']:.4f}  mean Dice {overall['mean_dice']:.4f}  "
          f"pixel accuracy {overall['pixel_accuracy']:.4f}")
    for name, iou in zip(CLASS_NAMES, overall["iou"].tolist()):
        print(f"  {name:22s} IoU {iou:.4f}")

    if args.limit:
        return
    record = {
        "model": f"baseline: {args.baseline}",
        "settings": settings,
        "split": args.split,
        "frames": len(dataset),
        "date": datetime.date.today().isoformat(),
        "class_names": CLASS_NAMES,
        "overall": to_plain(overall),
        "per_scene": {scene: to_plain(scores) for scene, scores in result["per_scene"].items()},
    }
    out = Path("results") / f"baseline_{args.baseline}_{args.split}.json"
    out.write_text(json.dumps(record, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
