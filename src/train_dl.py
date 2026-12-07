# approach 2 : deep learning, we fine tune distilbert on the titles
import json, time
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from data import SEED, load_posts, split
from metrics import evaluate

BASE = "distilbert-base-uncased"
OUT = "models/alexiane_feuillet_dl_distilbert"
MAX_LEN, BATCH, EPOCHS, LR = 40, 32, 6, 5e-5

torch.manual_seed(SEED)
torch.set_num_threads(2)


def encode(tok, texts, labels):
    enc = tok(list(texts), padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")
    return TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(labels))


@torch.no_grad()
def predict_proba(model, ds):
    model.eval()
    out = []
    for ids, mask, _ in DataLoader(ds, batch_size=64):
        out.append(torch.softmax(model(input_ids=ids, attention_mask=mask).logits, -1))
    return torch.cat(out).numpy()


def main():
    train, test = split(load_posts())
    # we take a little val set in the train to choose the best epoch, we dont touch the test
    train, val = train_test_split(train, test_size=0.1, random_state=SEED, stratify=train.tag_name)
    classes = sorted(train.tag_name.unique())
    idx = {c: i for i, c in enumerate(classes)}

    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=len(classes), id2label=dict(enumerate(classes)), label2id=idx)
    tr = encode(tok, train.title, train.tag_name.map(idx).values)
    va = encode(tok, val.title, val.tag_name.map(idx).values)
    te = encode(tok, test.title, test.tag_name.map(idx).values)

    loader = DataLoader(tr, batch_size=BATCH, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = len(loader) * EPOCHS
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    best_f1, best_state, history, t0 = -1, None, [], time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for ids, mask, y in loader:
            loss = model(input_ids=ids, attention_mask=mask, labels=y).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            total += loss.item()
        res = evaluate(val.tag_name.values, predict_proba(model, va), classes, val.all_tags.values)
        history.append({"epoch": ep, "train_loss": total / len(loader), "val_macro_f1": res["macro_f1"], "val_acc": res["accuracy"]})
        print(history[-1], f"{time.time() - t0:.0f}s", flush=True)
        if res["macro_f1"] > best_f1:
            best_f1 = res["macro_f1"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    res = evaluate(test.tag_name.values, predict_proba(model, te), classes, test.all_tags.values)
    res["train_seconds"] = round(time.time() - t0, 1)
    print("test", res)
    model.half().save_pretrained(OUT)  # save in fp16 because the model is to big
    tok.save_pretrained(OUT)
    out = {"base_model": BASE, "n_train": len(train), "n_val": len(val), "n_test": len(test),
           "n_classes": len(classes), "hparams": {"max_len": MAX_LEN, "batch": BATCH, "epochs": EPOCHS, "lr": LR},
           "history": history, "results": {"distilbert": res}}
    json.dump(out, open("models/alexiane_feuillet_dl_results.json", "w"), indent=2)


if __name__ == "__main__":
    main()
