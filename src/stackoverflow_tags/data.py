"""Chargement et préparation des données."""
import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit


def load_posts(path):
    """Lit le CSV (une ligne par couple post/tag) et renvoie une ligne par post.

    Colonnes renvoyées : post_id, title, tags (liste ordonnée selon tag_position).
    """
    raw = pd.read_csv(path).dropna(subset=["tag_name"])
    return (raw.sort_values(["post_id", "tag_position"])
               .groupby("post_id")
               .agg(title=("title", "first"), tags=("tag_name", list))
               .reset_index())


def filter_rare_tags(posts, min_count):
    """Retire les tags trop rares, puis les posts qui n'ont plus aucun tag.

    Renvoie (posts filtrés, liste triée des tags conservés).
    """
    counts = posts.explode("tags")["tags"].value_counts()
    kept = set(counts[counts >= min_count].index)
    posts = posts.assign(tags=posts.tags.apply(lambda ts: [t for t in ts if t in kept]))
    posts = posts[posts.tags.str.len() > 0].reset_index(drop=True)
    return posts, sorted(kept)


def split_indices(Y, test_size, val_size, seed):
    """Split train / val / test stratifié multi-label (même méthode que le notebook 01)."""
    idx = np.arange(len(Y))
    msss = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trainval_idx, test_idx = next(msss.split(idx, Y))
    msss = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    tr, va = next(msss.split(trainval_idx, Y[trainval_idx]))
    return trainval_idx[tr], trainval_idx[va], test_idx
