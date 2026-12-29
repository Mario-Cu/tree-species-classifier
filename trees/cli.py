"""Everything the project does, as commands. See the Makefile for the usual order."""

import argparse
import json
from pathlib import Path

PHOTOS = Path("photos")
WEIGHTS = Path("weights")
MODEL = Path("demo/model.onnx")


def main() -> None:
    parser = argparse.ArgumentParser(prog="trees", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("collect", help="rebuild data/photos.csv from iNaturalist (36 GB read)")
    fetch = commands.add_parser("download", help="fetch the photos on the list")
    fetch.add_argument("split", nargs="?", choices=("train", "valid", "test"))
    commands.add_parser("summary", help="photos per species")
    one = commands.add_parser("train", help="train one recipe")
    one.add_argument("recipe")
    commands.add_parser("export", help="choose by validation and convert for the browser")
    test = commands.add_parser("evaluate", help="measure demo/model.onnx on the test photos")
    test.add_argument("--json", type=Path, help="also save the numbers here")
    args = parser.parse_args()

    # PyTorch is only needed to train and export, so each command imports its own part.
    if args.command == "collect":
        from trees import data

        data.collect()
    elif args.command == "download":
        from trees import data

        data.download(PHOTOS, args.split)
    elif args.command == "summary":
        from trees import data

        print(data.summary())
    elif args.command == "train":
        from trees import train, weights

        score = train.train(
            args.recipe, PHOTOS, weights.download(WEIGHTS), WEIGHTS / f"{args.recipe}.pt"
        )
        print(f"{args.recipe}: {score:.1%} of the validation photos")
    elif args.command == "export":
        export()
    elif args.command == "evaluate":
        evaluate(args.json)


def export() -> None:
    import torch

    from trees.evaluate import photos
    from trees.export import export as convert
    from trees.model import TreeNet

    runs = [json.loads(p.read_text()) for p in sorted(WEIGHTS.glob("*.json"))]
    best = max(runs, key=lambda run: run["valid"])
    net = TreeNet()
    net.load_state_dict(torch.load(WEIGHTS / f"{best['recipe']}.pt", weights_only=True))
    files, _ = photos(PHOTOS / "train")
    convert(net, best["size"], files[:: max(1, len(files) // 200)], MODEL)
    print(f"{best['recipe']}, {best['size']} px, {MODEL.stat().st_size / 1e6:.0f} MB")


def evaluate(target: Path | None) -> None:
    from trees.evaluate import by_species, photos, predictor, report, scores

    predict, size = predictor(MODEL)
    files, truth = photos(PHOTOS / "test")
    result = report(truth, scores(predict, files, size))
    low, high = result["interval_95"]
    print(
        f"{result['right']} of {result['photos']} test photos right: {result['accuracy']:.1%} "
        f"(95 % interval: {low:.1%} to {high:.1%})"
    )
    print(by_species(result))
    if target:
        target.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
