# Toy MoE · small language model experiments

Can a small model learn to solve one-variable equations? This project explores the individual models that could become experts in a mixture. The repository includes an LSTM, Transformer decoder experiments, a tokenizer and attention notebooks. Routing between experts is still an open part of the design.

## Run one expert on CPU

With Python and PyTorch installed, run this from the repository root. It checks the LSTM forward pass on a batch of two four-token sequences, without downloading a dataset.

```python
import torch
from src.model import RNNExpertModel

model = RNNExpertModel(vocab_size=32, embed_size=8, hidden_size=16, num_layers=1)
tokens = torch.tensor([[1, 4, 7, 2], [1, 3, 8, 2]])
with torch.no_grad():
    logits, (hidden, cell) = model(tokens, model.init_state(batch_size=2))

assert logits.shape == (2, 4, 32)
assert hidden.shape == cell.shape == (1, 2, 16)
```

Each position gets a score for every token in the vocabulary. The hidden and cell states carry one vector per layer and sequence.

## Follow the data

| Stage | What to inspect |
| --- | --- |
| Equations | [Dataset preparation](src/dataset_creation.py) formats the `algebra__linear_1d` split of the [math dataset](https://huggingface.co/datasets/deepmind/math_dataset) as question–answer lines. |
| Tokenization | [Tokenizer code](src/tokenizer_prep.py) trains or loads a byte-level BPE tokenizer. A [saved vocabulary and merges](src/tokenizer.json) are included. |
| Batching | [Data loader](src/data_loader.py) builds input and target sequences offset by one token. |
| Prediction | [Model definitions](src/model.py) and the [training experiment](src/train.py) show the path from token IDs to scores and generated answers. |

The full training experiment needs more work. Paths assume a working directory of `src/` and a sibling `data/` folder. The recurrent branch refers to an undefined `RNNLanguageModel`, the decoder needs a valid attention head count and memory input, and the evaluation parser splits on `=` while the data writer uses `A:`. Check those boundaries before starting a long run. No benchmark scores or hardware requirements have been established.

## Attention and routing

Compare the [sliding-window attention notebook](src/notebooks/Sliding%20Window%20Attention.ipynb) with the [GPT-2 attention visualization](src/notebooks/Visualize%20Attention.ipynb). A useful next question from [Mixtral of Experts](https://arxiv.org/abs/2401.04088) is how to choose which experts process each token.
