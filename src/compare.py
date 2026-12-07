# put the results of the 2 models in one table
import json

ml = json.load(open("models/alexiane_feuillet_ml_results.json"))
dl = json.load(open("models/alexiane_feuillet_dl_results.json"))
rows = {f"ML {k}": v for k, v in ml["results"].items()}
rows["DL distilbert (fine tuned)"] = dl["results"]["distilbert"]
cols = ["accuracy", "macro_f1", "weighted_f1", "top3_accuracy", "any_tag_accuracy", "train_seconds"]
lines = ["| model | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
for name, r in rows.items():
    lines.append(f"| {name} | " + " | ".join(f"{r[c]:.3f}" if c != "train_seconds" else f"{r[c]:.0f}" for c in cols) + " |")
table = "\n".join(lines)
open("models/alexiane_feuillet_comparison.md", "w").write(
    f"Test set: {ml['n_test']} posts, {ml['n_classes']} tags.\n\n" + table + "\n")
print(table)
