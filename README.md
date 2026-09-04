# DAD-PDD

## Dual-Aspect Discrepancies-Based Pre-Training Data Detection for LLMs

[![Paper](https://img.shields.io/badge/Paper-10.1007%2F978--981--95--4091--4__7-2F5D8A)](https://doi.org/10.1007/978-981-95-4091-4_7)
[![Conference](https://img.shields.io/badge/ICONIP-2025-8B5CF6)](https://doi.org/10.1007/978-981-95-4091-4_7)
[![License](https://img.shields.io/badge/Code%20License-MIT-2F855A)](LICENSE)

**Xin Fan**, Fan Mo, Ryoto Miyamoto, Eint Sandi Aung, Chongxian Chen, Tsuneo Matsumoto, Fuyuko Kido, and Hayato Yamana

*Neural Information Processing - ICONIP 2025*, CCIS 2754, pp. 94-108, Springer, 2026. [[Paper]](https://doi.org/10.1007/978-981-95-4091-4_7)

> DAD-PDD detects whether a target text appeared in an LLM's pre-training data by jointly modeling two complementary signals: token-level scored-rank distributions and sentence-level lexical matching during verbatim reproduction.

## Why DAD-PDD?

Pre-training corpora can contain copyrighted material, private information, and benchmark test data. Detecting whether a suspect text was used for pre-training is therefore important for data provenance, privacy auditing, and trustworthy model evaluation.

Most prior methods focus on token probabilities obtained while the target LLM reproduces a text. DAD-PDD identifies two limitations of relying on probabilities alone:

- **Probability values are not directly comparable across distributions.** The same probability can represent different selection priorities when the underlying distributions have different smoothness.
- **Token probabilities miss a broader reproduction signal.** Whether the LLM can reproduce the target text verbatim provides complementary sentence-level evidence of memorization.

DAD-PDD addresses both limitations through a dual-aspect representation.

## Method overview

<p align="center">
  <img src="assets/dad-pdd-overview.png" alt="Overview of the DAD-PDD architecture" width="100%">
</p>

The pipeline contains three main stages:

1. **Token-level discrepancy: scored-rank distribution**
   Each next-token probability distribution is converted into a rank distribution and then transformed into a non-linear scored-rank representation. Ranking makes the representation less sensitive to differences in distribution smoothness.

2. **Sentence-level discrepancy: lexical matching sequence**
   The target text is compared token by token with its verbatim reproduction. Matches and mismatches form a binary lexical-matching sequence that exposes how accurately the LLM reproduces the full text.

3. **Dual-aspect sequence classification**
   Scored-rank embeddings, lexical-matching embeddings, and positional embeddings are fused by a BERT-style binary sequence classifier to predict whether the target text is seen or unseen.

## Main findings

- **Consistently strong WikiMIA performance:** DAD-PDD achieves AUCs above **95%** across the evaluated LLMs, text lengths, and original/paraphrased settings.
- **Large average improvements:** The paper reports average AUC gains of **12.67% on WikiMIA** and **16.79% on MIMIR** over representative state-of-the-art methods.
- **Stable across model families:** Experiments cover GPT-Neo, OPT, LLaMA, and Pythia models.
- **Effective on the harder MIMIR benchmark:** DAD-PDD remains consistently stronger across seven domains and five Pythia model scales, where many baselines approach random performance.
- **Both aspects matter:** Scored ranks outperform raw probability distributions in every reported ablation setting, and removing lexical matching lowers AUC across all evaluated text lengths.

## Evaluation setup

| Component | Setting |
|---|---|
| Benchmarks | WikiMIA and MIMIR |
| WikiMIA settings | 32, 64, and 128 tokens; original and GPT-4-paraphrased text |
| Target LLM families | GPT-Neo, OPT, LLaMA, and Pythia |
| Pythia scales on MIMIR | 160M, 1.4B, 2.8B, 6.9B, and 12B |
| MIMIR domains | Wikipedia, GitHub, ArXiv, HackerNews, DM Mathematics, PubMed Central, and Pile CC |
| Primary metric | Area under the ROC curve (AUC) |
| Compared methods | PPL variants, Min-K%, Min-K++%, DC-PDD, PAC, RECALL, and Con-RECALL |

## Ablation insights

### Scored rank vs. raw probability

Using Pythia-6.9B on WikiMIA, the scored-rank representation improves AUC in all six original/paraphrased settings. The largest reported gap is on 32-token paraphrased text: **0.971 vs. 0.909**.

### Lexical matching

Adding the lexical-matching embedding improves performance across all evaluated lengths and both original and paraphrased text. This confirms that sentence-level reproduction behavior provides information not captured by token distributions alone.

### Activation threshold

<p align="center">
  <img src="assets/activation-threshold.png" alt="AUC of DAD-PDD under different activation thresholds" width="100%">
</p>

The optimal activation threshold remains within a relatively compact range across model families, suggesting that the scored-rank transformation has useful cross-model stability.

## Repository status

This repository currently provides the official project overview for DAD-PDD. Implementation code, experiment configurations, and reproduction instructions are not yet included in the public repository.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{fan2026dadpdd,
  title     = {DAD-PDD: Dual-Aspect Discrepancies-Based Pre-Training Data Detection for LLMs},
  author    = {Fan, Xin and Mo, Fan and Miyamoto, Ryoto and Aung, Eint Sandi and Chen, Chongxian and Matsumoto, Tsuneo and Kido, Fuyuko and Yamana, Hayato},
  booktitle = {Neural Information Processing},
  series    = {Communications in Computer and Information Science},
  volume    = {2754},
  pages     = {94--108},
  publisher = {Springer Nature Singapore},
  year      = {2026},
  doi       = {10.1007/978-981-95-4091-4_7}
}
```

## License and figure attribution

The repository's software and original documentation are available under the [MIT License](LICENSE). Publisher-rendered figures in `assets/` are reproduced from the paper for scholarly communication and are not relicensed under MIT; their rights remain with the authors and Springer Nature.
