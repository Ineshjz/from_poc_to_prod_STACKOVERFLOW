"""Données et modèle minuscules partagés par les tests."""
import pandas as pd
import pytest
from sklearn.preprocessing import MultiLabelBinarizer

from stackoverflow_tags.model import TagPredictor

TEMPLATES = {
    "python": ["how to use a python list comprehension {}", "python pandas dataframe question {}",
               "pip install fails in python {}"],
    "java": ["java spring boot bean error {}", "java arraylist nullpointerexception {}",
             "maven build fails for java project {}"],
    "javascript": ["javascript promise not resolving {}", "react javascript onclick event {}",
                   "javascript array map undefined {}"],
}


@pytest.fixture
def posts_csv(tmp_path):
    """CSV au format du vrai jeu de données : une ligne par couple (post, tag)."""
    rows, post_id = [], 0
    for tag, templates in TEMPLATES.items():
        for i in range(10):
            for template in templates:
                post_id += 1
                rows.append({"post_id": post_id, "tag_name": tag, "tag_id": 0,
                             "tag_position": 0, "title": template.format(i)})
    # Un post avec 2 tags, un tag rare et une ligne sans tag
    rows += [
        {"post_id": 1000, "tag_name": "java", "tag_id": 0, "tag_position": 1, "title": "java vs python"},
        {"post_id": 1000, "tag_name": "python", "tag_id": 0, "tag_position": 0, "title": "java vs python"},
        {"post_id": 1001, "tag_name": "cobol", "tag_id": 0, "tag_position": 0, "title": "cobol question"},
        {"post_id": 1002, "tag_name": None, "tag_id": 0, "tag_position": 0, "title": "no tag"},
    ]
    path = tmp_path / "posts.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.fixture
def predictor():
    titles, tags = [], []
    for tag, templates in TEMPLATES.items():
        for i in range(10):
            titles += [t.format(i) for t in templates]
            tags += [[tag]] * len(templates)
    classes = sorted(TEMPLATES)
    Y = MultiLabelBinarizer(classes=classes).fit_transform(tags)
    return TagPredictor(C=10, threshold=0.5).fit(titles, Y, classes)
