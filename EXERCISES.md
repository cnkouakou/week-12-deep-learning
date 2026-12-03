# Week 12: Deep Learning and Modern AI — Exercises

This week you meet PyTorch: tensors, a real training loop, and a small neural network you train yourself. Then you will use AI models that other people have already trained — a pretrained transformer and a large language model API.

**Starter file:** `networks.py` — three helper functions with docstrings. Fill in each function body so the tests pass, then do the notebook/script tasks in Part B.

**How to run the tests**

```bash
pip install -r requirements.txt
pytest -q
```

> **Note:** `torch` is a large download (hundreds of MB). If installing it locally is slow or your machine struggles, use **Google Colab** instead — it has PyTorch preinstalled and offers free GPU access. That is the fallback suggested in the course plan, and everything this week runs fine on CPU too.

---

## Part A — Complete the helpers in `networks.py`

1. **`make_mlp(input_dim, hidden_dim, num_classes)`** — return a `torch.nn.Module` that maps an input of size `input_dim` to `num_classes` outputs, using two `Linear` layers with a `ReLU` in between.
2. **`train_one_epoch(model, dataloader, optimizer, loss_fn)`** — run one full pass over the dataloader: forward, loss, backward, optimizer step, for every batch. Return the **average loss** (a float) across batches.
3. **`count_parameters(model)`** — return the total number of parameters in the model (an int).

## Part B — Notebook and script tasks

These are guided activities — they are **not** unit-tested. Work through them in a notebook (Colab is fine) and keep your outputs and plots.

1. **Train a digit classifier and plot the loss curve.** Load MNIST or Fashion-MNIST with `torchvision.datasets`. Flatten each image to a vector, build an MLP with your `make_mlp`, and train it with `train_one_epoch` for several epochs using a `DataLoader` you construct yourself. After each epoch, record the average loss and the test accuracy. Plot the loss curve — it should trend downward. Report your final test accuracy.
2. **Sentiment analysis with a pretrained transformer.** Using the Hugging Face `transformers` library, load a pretrained sentiment-analysis pipeline (for example `pipeline("sentiment-analysis")`). Run it on at least five sentences of your own — mix obvious and tricky ones (sarcasm, negation, mixed feelings). Note where the model agrees with you and where it does not, in a few sentences.
3. **Summarize text with an LLM API.** Write a small script `summarize.py` that sends a paragraph of text to a large language model API (the one your instructor provides a key/setup for) with a prompt asking for a two-sentence summary, and prints the result. Try two different prompt wordings on the same paragraph and note how the summaries differ. **Never commit an API key to GitHub** — read it from an environment variable.

## Deliverable

- A **trained image classifier**: your notebook with the loss curve plot and final test accuracy.
- A **text-analysis notebook**: the transformer sentiment results (with your comments) and your LLM summarization script with its two prompt variants.

## Submitting

1. Push your completed repo to GitHub — the Actions workflow runs the tests on every push.
2. Paste the link to your repository as your submission in Google Classroom.
