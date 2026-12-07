Test set: 693 posts, 25 tags.

| model | accuracy | macro_f1 | weighted_f1 | top3_accuracy | any_tag_accuracy | train_seconds |
|---|---|---|---|---|---|---|
| ML logreg | 0.561 | 0.560 | 0.562 | 0.760 | 0.628 | 7 |
| ML linear_svc | 0.573 | 0.565 | 0.569 | 0.758 | 0.633 | 1 |
| DL distilbert (fine tuned) | 0.541 | 0.471 | 0.523 | 0.768 | 0.599 | 1068 |
