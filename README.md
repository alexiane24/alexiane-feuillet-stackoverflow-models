# Stackoverflow tag prediction - Alexiane Feuillet

The goal of this POC is to predict the main tag of a stackoverflow post only with his title.
I tested 2 approachs : one classic machine learning model and one deep learning model (BERT).
Both are trained and tested on the same split so the comparaison is fair.

## Data
- `data/stackoverflow_posts.csv` : 9999 lines, 1 line = 1 post + 1 tag, so 4609 posts in total.
- The label is the tag in position 0 (the main tag).
- I removed the tags with less than 30 posts because there is not enough exemples to learn them.
- After that it stay 3463 posts and 25 tags. Split 80/20 stratified, seed 42 (693 posts for the test).

## Approach 1 : ML (tfidf + linear model)
- Features : words (1 and 2 grams) + caracters (2 to 5 grams). The caracters help for tags like `c#` or `asp.net` and for the typos.
- I tried LogisticRegression and LinearSVC, I kept the one with the best macro F1.
- Model : `models/alexiane_feuillet_ml_tfidf.joblib` (it's the LinearSVC who won).

## Approach 2 : DL (distilbert fine tuned)
- `distilbert-base-uncased` with a classification layer, all the model is fine tuned.
- 6 epochs, lr 5e-5, batch 32, max 40 tokens. I used 10% of the train as validation to keep the best epoch (it was the epoch 5).
- Saved in fp16 because the model is heavy : `models/alexiane_feuillet_dl_distilbert/`.
- The weights (`alexiane_feuillet_model.safetensors`, 128MB) are to big for github, you can download them here : [Google Drive](https://drive.google.com/file/d/1aSn_RD_tLC0WJsrMVFD-P-mwQ4ejmm5_/view?usp=sharing). Rename it to `model.safetensors` and put it in `models/alexiane_feuillet_dl_distilbert/` before loading (or retrain with `train_dl.py`).

## Results (on the test)
| model | accuracy | macro F1 | weighted F1 | top 3 acc | any tag acc | train time |
|---|---|---|---|---|---|---|
| ML logreg | 0.561 | 0.560 | 0.562 | 0.760 | 0.628 | 7 s |
| ML linear svc | **0.573** | **0.565** | **0.569** | 0.758 | **0.633** | 1 s |
| DL distilbert | 0.541 | 0.471 | 0.523 | **0.768** | 0.599 | ~18 min (on CPU) |

"any tag acc" = the predicted tag is one of the tags of the post, not only the first one.

## What I learned
- With a small dataset like this one (around 2800 titles for the train), the tfidf model is better than distilbert for almost all the metrics, and it train much more faster.
- Distilbert is a little better on the top 3, but it is bad on the rare tags (thats why the macro F1 is low). There is not enough datas per tag to fine tune it good.
- The labels are not very clean : the main tag is often ambiguous (`c#` or `.net` or `asp.net`?), so 57% with only the title is not so bad.
- For the prod : I would deploy the tfidf model first (small, fast and easy to put in a micro service). We can try BERT again later with more datas or in multi label.

## How to run
```
pip install -r requirements.txt
PYTHONPATH=src python src/train_ml.py
PYTHONPATH=src python src/train_dl.py
PYTHONPATH=src python src/compare.py
PYTHONPATH=src python src/predict.py --model ml "How to read a file in python"
PYTHONPATH=src pytest tests
```

## Structure
```
data/        the csv
src/         data.py, metrics.py, train_ml.py, train_dl.py, predict.py, compare.py
models/      the models saved + results json + comparaison table
tests/       small tests (no leak in the split, the 2 models load and predict)
```
