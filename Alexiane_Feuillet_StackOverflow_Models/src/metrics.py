# same metrics for ML and DL so we can compare them
import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def evaluate(y_true, proba, classes, all_tags):
    classes = np.asarray(classes)
    top = np.argsort(-proba, axis=1)
    pred = classes[top[:, 0]]
    top3 = classes[top[:, :3]]
    return {
        "accuracy": accuracy_score(y_true, pred),
        "macro_f1": f1_score(y_true, pred, average="macro"),
        "weighted_f1": f1_score(y_true, pred, average="weighted"),
        "top3_accuracy": float(np.mean([t in row for t, row in zip(y_true, top3)])),
        # ok if the predicted tag is one of the tags of the post (not only the first)
        "any_tag_accuracy": float(np.mean([p in tags for p, tags in zip(pred, all_tags)])),
    }
