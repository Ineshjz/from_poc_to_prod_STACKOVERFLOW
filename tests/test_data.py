import numpy as np

from stackoverflow_tags.data import filter_rare_tags, load_posts, split_indices


def test_load_posts_groups_tags_by_post_in_order(posts_csv):
    posts = load_posts(posts_csv).set_index("post_id")
    assert posts.loc[1000, "tags"] == ["python", "java"]   # trié selon tag_position
    assert 1002 not in posts.index                         # ligne sans tag ignorée
    assert posts.index.is_unique


def test_filter_rare_tags_removes_rare_tags_and_empty_posts(posts_csv):
    posts, kept = filter_rare_tags(load_posts(posts_csv), min_count=5)
    assert kept == ["java", "javascript", "python"]
    assert 1001 not in set(posts.post_id)                  # n'avait que "cobol"
    assert all(len(tags) > 0 for tags in posts.tags)


def test_split_is_disjoint_complete_and_reproducible():
    rng = np.random.default_rng(0)
    Y = (rng.random((200, 4)) < 0.4).astype(int)
    Y[Y.sum(1) == 0, 0] = 1
    train, val, test = split_indices(Y, test_size=0.2, val_size=0.15, seed=42)

    assert not set(train) & set(val) and not set(train) & set(test) and not set(val) & set(test)
    assert sorted(np.concatenate([train, val, test])) == list(range(200))
    again = split_indices(Y, test_size=0.2, val_size=0.15, seed=42)
    assert all((a == b).all() for a, b in zip((train, val, test), again))
