"""predict the tags of a title with the ML or the DL model

how to use : python src/predict.py --model ml "How do I parse JSON in C#?"
       python src/predict.py --model dl "How do I parse JSON in C#?"
"""
import argparse
import numpy as np

ML_PATH = "models/alexiane_feuillet_ml_tfidf.joblib"
DL_PATH = "models/alexiane_feuillet_dl_distilbert"


class MLPredictor:
    def __init__(self, path=ML_PATH):
        import joblib
        self.pipe = joblib.load(path)
        self.classes = self.pipe.classes_

    def predict_proba(self, titles):
        return self.pipe.predict_proba(titles)


class DLPredictor:
    def __init__(self, path=DL_PATH):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).float().eval()
        cfg = self.model.config.id2label
        self.classes = np.array([cfg[i] for i in range(len(cfg))])

    def predict_proba(self, titles):
        enc = self.tok(list(titles), padding=True, truncation=True, max_length=40, return_tensors="pt")
        with self.torch.no_grad():
            return self.torch.softmax(self.model(**enc).logits, -1).numpy()


def top_k(predictor, titles, k=3):
    proba = predictor.predict_proba(titles)
    out = []
    for row in proba:
        best = np.argsort(-row)[:k]
        out.append([(str(predictor.classes[i]), round(float(row[i]), 3)) for i in best])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ml", "dl"], default="ml")
    ap.add_argument("titles", nargs="+")
    args = ap.parse_args()
    pred = MLPredictor() if args.model == "ml" else DLPredictor()
    for title, tags in zip(args.titles, top_k(pred, args.titles)):
        print(title, "->", tags)
