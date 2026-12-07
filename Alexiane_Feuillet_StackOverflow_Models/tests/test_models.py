# small tests to check everything work. run with : PYTHONPATH=src pytest tests
import os
import numpy as np
import pytest

from data import load_posts, split
from predict import DL_PATH, ML_PATH, DLPredictor, MLPredictor, top_k


def test_data_split_no_leak():
    train, test = split(load_posts())
    assert set(train.post_id).isdisjoint(test.post_id)
    assert set(test.tag_name) <= set(train.tag_name)


@pytest.mark.parametrize("cls,path", [(MLPredictor, ML_PATH), (DLPredictor, DL_PATH)])
def test_predictor(cls, path):
    if not os.path.exists(path):
        pytest.skip("model not trained yet")
    pred = cls()
    proba = pred.predict_proba(["How to read a file in python", "jquery click event not firing"])
    assert proba.shape == (2, len(pred.classes))
    assert np.allclose(proba.sum(1), 1, atol=1e-3)
    assert top_k(pred, ["How to read a file in python"])[0][0][0] == "python"
