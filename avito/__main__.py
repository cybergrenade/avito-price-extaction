"""Run the final Avito ensemble on CPU."""
import argparse
from pathlib import Path
from time import perf_counter

from . import ensemble, tabular
from .data import NONE, read_split, save, score

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
THRESHOLD = 0.4068471290299011


def predict(rows, threads=6):

    layout, text = tabular.matrix(rows)
    if not len(layout["owners"]):
        return [NONE] * len(rows)
    print("CatBoost", flush=True)

    sources = [tabular.predict(layout, text, WEIGHTS / "tabular")]
    from . import rubert
    rubert.torch.set_num_threads(threads)
    for name in ("tiny_binary", "tiny_listwise", "base_listwise"):
        sources.append(rubert.predict(rows, layout, WEIGHTS / name))

    return ensemble.predict(layout, sources, WEIGHTS / "stack", len(rows), THRESHOLD)


def main():

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Folder containing test.csv or val.csv")
    parser.add_argument("--out", type=Path, default=Path("answer.csv"))
    parser.add_argument("--validate", action="store_true", help="Score val.csv instead of writing test predictions")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()

    if args.threads < 1:
        parser.error("--threads must be positive")

    if not args.validate and args.out.exists():
        parser.error("Output already exists. Choose another --out path.")

    start = perf_counter()
    rows = read_split(args.data, "val" if args.validate else "test")
    predictions = predict(rows, args.threads)
    
    if args.validate:
        print(score(rows, predictions))
    else:
        save(rows, predictions, args.out)
    print(f"Elapsed {perf_counter()-start:.1f} s")


if __name__ == "__main__":
    main()
