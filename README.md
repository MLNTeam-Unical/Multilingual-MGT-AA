<div align="center">

# Authorship Attribution in Multilingual Machine-Generated Texts

[![arXiv](https://img.shields.io/badge/arXiv-2508.01656-b31b1b?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2508.01656)

**Lucio La Cava¹ &nbsp;·&nbsp; Dominik Macko² &nbsp;·&nbsp; Robert Moro² &nbsp;·&nbsp; Ivan Srba² &nbsp;·&nbsp; Andrea Tagarelli¹**

¹ DIMES Department, University of Calabria, Italy &nbsp;&nbsp;|&nbsp;&nbsp; ² Kempelen Institute of Intelligent Technologies, Slovakia

</div>

---

## Overview

As Large Language Models (LLMs) have reached human-like fluency, distinguishing machine-generated text (MGT) from human-written content is increasingly difficult. While early MGT detection focused on binary classification, the growing diversity of LLMs requires fine-grained **authorship attribution** (AA): identifying the precise generator behind a text.

This work introduces two new problems:

- **ML-MGT** — *Multilingual Machine-Generated Text Authorship Attribution*: attributing texts to human or LLM generators across multiple languages simultaneously.
- **CL-MGT** — *Cross-Lingual Machine-Generated Text Authorship Attribution*: evaluating attribution methods on languages unseen during training.

We study **18 languages** across 8 language families and writing scripts, and **8 generators** (7 LLMs + human), investigating cross-lingual transferability and the impact of generator choice on attribution performance.

![Language coverage map](mAA_langs.png)

---

## Repository Structure

```
├── dataset/
│   └── readme.txt                        # Data access instructions
├── detectors/
│   ├── statistical_ensemble.py           # Statistical features + MLP ensemble
│   ├── transformer_baseline.py           # RoBERTa-large / XLM-RoBERTa-large fine-tuning
│   ├── mdok.py                           # mdok: Qwen3-4B-Base + QLoRA
│   └── OTBDetector/
│       ├── data.py                       # Data loading utilities
│       ├── eval.py                       # Evaluation script
│       ├── model.py                      # Model definition
│       ├── Train.py                      # Training script
│       └── utils.py                      # Shared utilities
└── results/
    ├── multitude_v3_mAA_results.csv      # Aggregated experiment results
    └── results_analysis.ipynb            # Analysis and visualization notebook
```

---

## Dataset

The full **MULTITuDE v3** dataset used in this study is publicly available on Zenodo:

> **[https://zenodo.org/records/15519413](https://zenodo.org/records/15519413)**

Download the dataset from Zenodo and place it in the `dataset/` directory before running the experiments. See [`dataset/readme.txt`](dataset/readme.txt) for details.

The data subset used in our study spans **18 languages** from 8 language families (143,114 train / 42,943 test samples), with **8 classes**: 7 LLM generators and the human-authored class.

| Language Family | Languages |
|:---|:---|
| Germanic | Dutch, English, German |
| Hellenic | Greek |
| Semitic | Arabic |
| Sino-Tibetan | Chinese |
| Slavic-Cyrillic | Bulgarian, Russian, Ukrainian |
| Slavic-Latin | Croatian, Czech, Polish, Slovak, Slovenian |
| Romanic | Portuguese, Romanian, Spanish |
| Uralic | Hungarian |

**Generators:** `aya-101` · `gpt-3.5-turbo-0125` · `Llama-2-70b-chat-hf` · `Mistral-7B-Instruct-v0.2` · `opt-iml-max-30b` · `v5-Eagle-7B-HF` · `vicuna-13b` · `human`

---

## Methods

### Statistical Ensemble &nbsp;`detectors/statistical_ensemble.py`

Aggregates scores from statistical detectors — Binoculars, Fast-DetectGPT, perplexity, log-rank, log-likelihood, entropy, LLM-deviation, LLR — and trains a grid-searched MLP classifier for multiclass attribution.

---

### Transformer Baseline &nbsp;`detectors/transformer_baseline.py`

Fine-tunes RoBERTa-large (English) or XLM-RoBERTa-large (multilingual) for sequence classification. Adapted from the [SemEval-2024 Task 8](https://github.com/mbzuai-nlp/SemEval2024-task8) baseline.


---

### mdok &nbsp;`detectors/mdok.py`

Adapts the [mdok](https://arxiv.org/abs/2506.01702) multilingual MGT detector to multiclass AA via QLoRA fine-tuning of Qwen3-4B-Base. Supports monolingual and multilingual training.


---

### OTBDetector &nbsp;`detectors/OTBDetector/`

Adapts the contrastive learning-based [OTBDetector](https://aclanthology.org/2025.emnlp-main.1354/) — best-performing method in the [OpenTuringBench benchmark](https://huggingface.co/datasets/MLNTeam-Unical/OpenTuringBench) — to the multilingual AA setting. Uses XLM-RoBERTa-large (replacing the original Longformer) for multilingual generalization. Classifies by distance to per-class centroids computed over training embeddings.


---

## Requirements

Python 3.10+ is required. Main dependencies:

```
torch
transformers
datasets
evaluate
peft
bitsandbytes
pandas
numpy
scikit-learn
scipy
tqdm
matplotlib
pandarallel
```

---

## Results

Aggregated results across all methods and languages are available in `results/multitude_v3_mAA_results.csv`. The notebook `results/results_analysis.ipynb` reproduces the figures and tables reported in the paper.

---

## Citation

If you use this code or findings from this paper, please cite:

```bibtex
@inproceedings{lacava-etal-2026-authorship,
    title     = "Authorship Attribution in Multilingual Machine-Generated Texts",
    author    = "La Cava, Lucio and Macko, Dominik and Moro, Robert and Srba, Ivan and Tagarelli, Andrea",
    booktitle = "Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
    year      = "2026",
    publisher = "Association for Computational Linguistics",
}
```

If you use the **MULTITuDE v3** dataset, please also cite:

```bibtex
@inproceedings{macko-etal-2023-multitude,
    title     = "{MULTIT}u{DE}: Large-Scale Multilingual Machine-Generated Text Detection Benchmark",
    author    = "Macko, Dominik and Moro, Robert and Uchendu, Adaku and Lucas, Jason and Yamashita, Michiharu and Pikuliak, Mat{\'u}{\v{s}} and Srba, Ivan and Le, Thai and Lee, Dongwon and Simko, Jakub and Bielikova, Maria",
    booktitle = "Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing",
    month     = dec,
    year      = "2023",
    address   = "Singapore",
    publisher = "Association for Computational Linguistics",
    url       = "https://aclanthology.org/2023.emnlp-main.616/",
    doi       = "10.18653/v1/2023.emnlp-main.616",
    pages     = "9960--9987",
}
```

If you use the **mdok** detector, please also cite:

```bibtex
@article{macko2025mdok,
  title={mdok of KInIT: robustly fine-tuned LLM for binary and multiclass AI-generated text detection},
  author={Macko, Dominik},
  journal={arXiv preprint arXiv:2506.01702},
  year={2025}
}
```

If you use the **OTBDetector**, please also cite:

```bibtex
@inproceedings{la-cava-tagarelli-2025-openturingbench,
    title     = "{O}pen{T}uring{B}ench: An Open-Model-based Benchmark and Framework for Machine-Generated Text Detection and Attribution",
    author    = "La Cava, Lucio and Tagarelli, Andrea",
    booktitle = "Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing",
    month     = nov,
    year      = "2025",
    address   = "Suzhou, China",
    publisher = "Association for Computational Linguistics",
    url       = "https://aclanthology.org/2025.emnlp-main.1354/",
    doi       = "10.18653/v1/2025.emnlp-main.1354",
    pages     = "26655--26671",
    ISBN      = "979-8-89176-332-6",
}
```

---

## Acknowledgments

This work was partially supported by the European Union under the Horizon Europe project AI-CODE (GA No. 101135437); by the EU NextGenerationEU through the Recovery and Resilience Plan for Slovakia under project No. 09I01-03-V04-00059; by the project "Future Artificial Intelligence Research (FAIR)" spoke 9 (H23C22000860006); and the project SERICS (PE00000014). We acknowledge the EuroHPC Joint Undertaking for awarding us access to Leonardo at CINECA, Italy.
