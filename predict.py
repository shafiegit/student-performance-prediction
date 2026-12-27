"""Command-line inference shares the app's validation and preprocessing."""
from argparse import ArgumentParser
import joblib
from src.data import MODELS
from src.model import profile, score


def main():
    parser = ArgumentParser(description="Predict the UCI final grade proxy out of 100")
    for field in ["hours", "attendance", "sessions", "first", "second"]:
        parser.add_argument("--" + field, required=True, type=float)
    try:
        x = profile(**vars(parser.parse_args()))
    except ValueError as exc:
        parser.error(str(exc))
    model = joblib.load(MODELS / "linear_regression.joblib")
    print(f"Estimated final course grade: {score(model, x)[0]:.1f}/100")


if __name__ == "__main__":
    main()
