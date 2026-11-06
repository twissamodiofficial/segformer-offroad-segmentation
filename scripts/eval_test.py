"""Score a finished run's best checkpoint on the TEST split. Do this once, at the very end.

  python -m scripts.eval_test --run b2_dice --final

The test split exists to estimate how the chosen model does on data it never influenced. Every look
at it that leads to a change (a different model, step, or setting) turns it into one more tuning
set. So this script:
  - needs --final, to make running it a deliberate act;
  - refuses to overwrite an existing results/test_<run>.json, so a second run cannot quietly
    replace the first result.
Pick the run using validation scores only, before running this. Whatever it prints is reported as is.
"""

import argparse
import dataclasses
import datetime
import json
from pathlib import Path

import torch

from src.data.dataset import GooseSegmentationDataset
from src.eval.evaluate import evaluate
from src.eval.report import to_plain
from src.labels import CLASS_NAMES, NUM_CLASSES
from src.models.segformer import SegformerLogits
from src.train.config import MODEL_CHECKPOINTS, load_config


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="config module name in configs/train/, e.g. b2_dice")
    parser.add_argument("--final", action="store_true", help="required: confirms this is the one final test evaluation")
    parser.add_argument("--out-dir", default="results", help="where test_<run>.json is written")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.final:
        raise SystemExit("Refusing to run: this scores the TEST split. Pass --final if this is the one final evaluation.")

    # Cheap checks first, so a refusal costs nothing: the config is only a small Python file.
    config = load_config(f"configs.train.{args.run}")
    out = Path(args.out_dir) / f"test_{config.run_name}.json"
    if out.exists():
        raise SystemExit(f"{out} already exists. The test split is evaluated once per run; not overwriting it.")

    checkpoint_path = Path(config.checkpoint_root) / config.run_name / "best.pt"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    best = torch.load(checkpoint_path, map_location="cpu")  # the checkpoint chosen by validation mIoU
    model = SegformerLogits(MODEL_CHECKPOINTS[config.model])
    model.load_state_dict(best["model"])
    model.to(device)

    dataset = GooseSegmentationDataset("test", return_full_mask=True)
    if len(dataset) == 0:
        raise SystemExit("The manifest has no test frames.")
    print(f"device {device}; {config.run_name} best checkpoint from step {best['step']}; {len(dataset)} test frames", flush=True)

    # Same function and settings that scored validation, so the two splits are directly comparable.
    result = evaluate(model, dataset, device, num_workers=config.num_workers, num_classes=NUM_CLASSES)

    record = {
        "model": f"SegFormer-{config.model.upper()} fine-tuned ({MODEL_CHECKPOINTS[config.model]})",
        "settings": dataclasses.asdict(config),
        "best_step": best["step"],
        "val_mean_iou_of_this_checkpoint": best["best_miou"],  # for comparison with the test number
        "split": "test",
        "frames": len(dataset),
        "date": datetime.date.today().isoformat(),
        "class_names": list(CLASS_NAMES),
        "overall": to_plain(result["overall"]),
        "per_scene": {scene: to_plain(scores) for scene, scores in result["per_scene"].items()},
    }
    # Mode "x" fails if the file appeared in the meantime, a second guard against overwriting.
    with open(out, "x") as handle:
        json.dump(record, handle, indent=2)

    overall = result["overall"]
    print(f"TEST  mean IoU {overall['mean_iou']:.4f}  mean Dice {overall['mean_dice']:.4f}  "
          f"pixel accuracy {overall['pixel_accuracy']:.4f}   (val mean IoU of this checkpoint: {best['best_miou']:.4f})")
    for name, iou in zip(CLASS_NAMES, overall["iou"].tolist()):
        print(f"  {name:<22} IoU {iou:.4f}")
    print("saved", out)


if __name__ == "__main__":
    main()
