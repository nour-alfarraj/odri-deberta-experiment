# Odri | Do pretrained embeddings help with unfamiliar orders?

Odri was our conversational restaurant ordering project at Samsung Innovation Campus. My part was to test how well a model could extract details from an order when customers phrased it differently.

I built a Transformer encoder from scratch in TensorFlow/Keras and compared three ways to initialize and train its input embeddings. I used the DeBERTa-v3-base tokenizer throughout. The two pretrained runs used its embedding matrix only. I trained my own encoder in all three settings.

## What I found

Frozen embeddings gave the highest average span F1 on held-out English phrasing, **80.22%**, up from **59.68%** with random initialization. Updating the embeddings gave a similar **79.81%**. The bigger difference showed up when checking the entire final order.

| Embeddings | Trainable parameters | IID span F1 | Held-out span F1 | IID final order EM | Held-out final order EM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 101,880,365 | 72.90% | 59.68% | 75.00% | 12.00% |
| DeBERTa, frozen | 3,499,565 | 97.51% | 80.22% | 86.39% | 43.13% |
| DeBERTa, trainable | 101,880,365 | 97.44% | 79.81% | 86.94% | 31.73% |

Each score is the mean over seeds 42, 7 and 13 on the synthetic V6 English test splits. IID uses familiar phrasing patterns. The held-out split tests generalization to unseen phrasing.

Span F1 measures how well the model identifies labeled pieces of text. Final order exact match (EM) requires the whole reconstructed order to match. Even with frozen embeddings, only **43.13%** of held-out orders matched exactly. That gap is why I reported both metrics.

## Experiment History

I initially experimented with earlier versions of the dataset before repeating the comparison on V6, the final dataset used in the project. The results presented here are from V6.

## Files

- [Experiment notebook](notebooks/odri_deberta_dataset_v6_experiment.ipynb) — analysis of saved runs and my Transformer encoder code.
- [CSV](results/v6/results.csv) and [JSON](results/v6/results.json) — the same 27 original records across three settings, three seeds and three splits, including validation.
- [Confusion matrix](results/v6/confusion_matrix_pretrained_trainable_seed7_val.csv) — validation only, trainable embeddings, seed 7.

## Reviewing the results

Run the first two code cells from the repository root or the notebooks folder with pandas installed. They calculate the means and the gap between the two test splits. The model definitions below them use TensorFlow and NumPy.

This repository covers my embedding experiment only. The dataset, team pipeline and checkpoints are excluded, so the notebook cannot retrain the model on its own.
