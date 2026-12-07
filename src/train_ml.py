# approach 1 : classic ML with tfidf + linear model
import json, time
import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from data import load_posts, split
from metrics import evaluate

OUT = "models/alexiane_feuillet_ml_tfidf.joblib"


def features():
    # words for things like "jquery", caracters for "c#", "asp.net" and typos
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, token_pattern=r"[\w#+.\-]+")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])


def main():
    train, test = split(load_posts())
    candidates = {
        "logreg": LogisticRegression(C=10, max_iter=3000, class_weight="balanced"),
        "linear_svc": CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced"), cv=3),
    }
    results, best = {}, None
    for name, clf in candidates.items():
        t = time.time()
        pipe = Pipeline([("tfidf", features()), ("clf", clf)]).fit(train.title, train.tag_name)
        proba = pipe.predict_proba(test.title)
        res = evaluate(test.tag_name.values, proba, pipe.classes_, test.all_tags.values)
        res["train_seconds"] = round(time.time() - t, 1)
        results[name] = res
        print(name, res)
        if best is None or res["macro_f1"] > results[best[0]]["macro_f1"]:
            best = (name, pipe)
    joblib.dump(best[1], OUT)
    out = {"best": best[0], "n_train": len(train), "n_test": len(test),
           "n_classes": int(train.tag_name.nunique()), "results": results}
    json.dump(out, open("models/alexiane_feuillet_ml_results.json", "w"), indent=2)
    print("saved", OUT, "best =", best[0])


if __name__ == "__main__":
    main()
