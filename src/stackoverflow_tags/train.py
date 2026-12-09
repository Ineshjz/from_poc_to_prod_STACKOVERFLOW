"""Entraînement du modèle de production.

Usage :
    python -m stackoverflow_tags.train                       # recherche de C et du seuil
    python -m stackoverflow_tags.train --C 0.25 --threshold 0.625   # paramètres fixés
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.preprocessing import MultiLabelBinarizer

from stackoverflow_tags import config
from stackoverflow_tags.data import filter_rare_tags, load_posts, split_indices
from stackoverflow_tags.metrics import evaluate, predict_with_threshold
from stackoverflow_tags.model import TagPredictor

logger = logging.getLogger(__name__)


def tune(titles_tr, Y_tr, titles_va, Y_va, classes, C_grid, thresholds):
    """Cherche le couple (C, seuil) qui maximise le micro-F1 de validation."""
    best = {"micro_f1": -1.0}
    for C in C_grid:
        proba = TagPredictor(C=C).fit(titles_tr, Y_tr, classes).predict_proba(titles_va)
        for t in thresholds:
            f1 = f1_score(Y_va, predict_with_threshold(proba, t), average="micro", zero_division=0)
            if f1 > best["micro_f1"]:
                best = {"C": C, "threshold": float(t), "micro_f1": float(f1)}
        logger.info("C=%s -> meilleur micro-F1 val jusqu'ici : %.4f", C, best["micro_f1"])
    return best


def run(data_path, output_dir, min_tag_count=config.MIN_TAG_COUNT, C=None, threshold=None):
    posts, classes = filter_rare_tags(load_posts(data_path), min_tag_count)
    Y = MultiLabelBinarizer(classes=classes).fit_transform(posts.tags)
    titles = posts.title.values
    train_idx, val_idx, test_idx = split_indices(Y, config.TEST_SIZE, config.VAL_SIZE, config.SEED)
    logger.info("%d posts, %d tags | train %d, val %d, test %d",
                len(posts), len(classes), len(train_idx), len(val_idx), len(test_idx))

    if C is None or threshold is None:
        best = tune(titles[train_idx], Y[train_idx], titles[val_idx], Y[val_idx], classes,
                    [C] if C is not None else config.C_GRID,
                    [threshold] if threshold is not None else config.THRESHOLDS)
        C, threshold = best["C"], best["threshold"]
    logger.info("Paramètres retenus : C=%s, seuil=%s", C, threshold)

    # Réentraînement sur train + val, évaluation sur le test
    trainval = np.concatenate([train_idx, val_idx])
    predictor = TagPredictor(C=C, threshold=threshold).fit(titles[trainval], Y[trainval], classes)
    proba = predictor.predict_proba(titles[test_idx])
    metrics = evaluate(Y[test_idx], predict_with_threshold(proba, threshold), proba)
    metrics.update({"C": C, "threshold": threshold, "n_tags": len(classes)})
    logger.info("Métriques test : %s", {k: round(v, 4) for k, v in metrics.items()})

    output_dir = Path(output_dir)
    predictor.save(output_dir / "model.joblib")
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Modèle sauvegardé dans %s", output_dir / "model.joblib")
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description="Entraîne le modèle de suggestion de tags.")
    parser.add_argument("--data", default=config.DATA_PATH)
    parser.add_argument("--output-dir", default=config.ARTIFACTS_DIR)
    parser.add_argument("--min-tag-count", type=int, default=config.MIN_TAG_COUNT)
    parser.add_argument("--C", type=float, help="fixe C (sinon recherche sur la grille)")
    parser.add_argument("--threshold", type=float, help="fixe le seuil (sinon recherche)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.data, args.output_dir, args.min_tag_count, args.C, args.threshold)


if __name__ == "__main__":
    main()
