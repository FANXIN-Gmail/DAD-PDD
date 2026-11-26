# DAD-PDD

**Dual-Aspect Discrepancies-Based Pre-Training Data Detection for LLMs**

Xin Fan, Fan Mo, Ryoto Miyamoto, Eint Sandi Aung, Chongxian Chen, Tsuneo Matsumoto, Fuyuko Kido, and Hayato Yamana

International Conference on Neural Information Processing (ICONIP) · [Paper and citation](https://link.springer.com/chapter/10.1007/978-981-95-4091-4_7)

DAD-PDD estimates whether a text appeared in a language model's pre-training data. It combines scored ranks from next-token predictions with a binary sequence that records where the model's top prediction matches the text. These features and learned position embeddings pass through a shared projection into a BERT-based binary classifier.

## Datasets

The benchmark authors distribute the datasets separately.

- WikiMIA provides original texts grouped by length and a binary membership label for each text. [Download WikiMIA](https://huggingface.co/datasets/swj0419/WikiMIA)
- MIMIR provides member and nonmember texts grouped by domain. Sign in to Hugging Face and accept the access conditions to download the files. [Download MIMIR](https://huggingface.co/datasets/iamgroot42/mimir)

## Quick start

From the repository root, install the dependencies with Python 3.10 or later.

```bash
python -m pip install -r requirements.txt
```

Run this example to extract features, train the classifier for one step, and print one membership score per sequence. It runs on CPU with synthetic tokens and randomly initialized models.

```python
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from dad_pdd import DADPDDClassifier, extract_features

torch.manual_seed(0)
target = GPT2LMHeadModel(
    GPT2Config(vocab_size=32, n_positions=8, n_embd=32, n_layer=1, n_head=4, bos_token_id=0)
).eval()
tokens = torch.tensor([[3, 8, 2, 5], [7, 4, 6, 2]])
labels = torch.tensor([1.0, 0.0])
features = extract_features(
    target, tokens, bos_token_id=target.config.bos_token_id, activation_threshold=1
)

classifier = DADPDDClassifier(
    vocab_size=features.token_features.shape[-1],
    max_length=tokens.shape[1],
    hidden_size=32,
    num_heads=4,
    num_layers=1,
)
optimizer = torch.optim.AdamW(classifier.parameters(), lr=1e-4)
optimizer.zero_grad()
classifier(features, labels=labels).loss.backward()
optimizer.step()

classifier.eval()
with torch.inference_mode():
    print(classifier(features).probabilities)
```

For benchmark data, use a pretrained causal language model and its tokenizer. Tokenize the text without a prepended BOS, pass the model's BOS token ID to `extract_features`, and supply an attention mask for batches with right padding. Use label `1` for members and `0` for nonmembers. The BERT classifier starts from random initialization and learns from the labeled features.

## Hyperparameters

| Setting | Meaning |
| --- | --- |
| `activation_threshold` | Positive integer `K`. The top `K` ranks share the rank-one score. The example uses `K=1`. |
| `token_representation` | Defaults to `"scored_rank"`. Use `"probability"` for the raw-probability ablation. |
| `use_lexical_matching` | Defaults to `True`. Set it to `False` for the lexical-matching ablation. |
| `hidden_size`, `num_heads`, `num_layers`, `dropout` | BERT defaults are 768, 12, 12, and 0.1. The hidden size must be divisible by the number of heads. |
| `max_length` | Maximum tokenized text length the classifier accepts. |
| Learning rate, batch size, epochs | Set by the training loop. The example uses AdamW at `1e-4` for one batch and one update. |

The source code is available under the [MIT License](LICENSE).
