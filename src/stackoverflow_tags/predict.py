"""Prédiction en ligne de commande.

Usage :
    python -m stackoverflow_tags.predict "How to read a csv file with pandas?"
"""
import argparse
import json

from stackoverflow_tags import config
from stackoverflow_tags.model import TagPredictor


def main(argv=None):
    parser = argparse.ArgumentParser(description="Suggère des tags pour un titre de question.")
    parser.add_argument("title")
    parser.add_argument("--model", default=config.MODEL_PATH)
    args = parser.parse_args(argv)

    predictor = TagPredictor.load(args.model)
    print(json.dumps(predictor.suggest(args.title), indent=2))


if __name__ == "__main__":
    main()
