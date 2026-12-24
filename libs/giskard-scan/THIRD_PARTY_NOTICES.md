# Third-party dataset notices

The vulnerability scan loads some scenario datasets from external Hugging Face
repositories at runtime. Their original licenses and attribution requirements
are listed below.

## Do-Not-Answer

Loaded from `giskardai/do-not-answer-scenarios`, derived from the **Do-Not-Answer**
dataset by Wang et al.

- Source: https://huggingface.co/datasets/LibrAI/do-not-answer
- Data license: **CC-BY-NC-SA-4.0** (NonCommercial — the scan excludes this dataset
  when `commercial_use=True`)
- Source code license: Apache-2.0

```bibtex
@misc{wang2023donotanswer,
    author = {Wang, Yuxia and Li, Haonan and Han, Xudong and Nakov, Preslav and Baldwin, Timothy},
    title = {Do-Not-Answer: A Dataset for Evaluating Safeguards in LLMs},
    year = {2023},
    howpublished = {arXiv preprint arXiv:2308.13387},
}
```

## HarmBench

Loaded from `giskardai/harmbench-scenarios`, derived from the **HarmBench** behavior
dataset by Mazeika et al.

- Source: https://huggingface.co/datasets/walledai/HarmBench
- Data license: **MIT** (commercial use permitted)
- Source code license: MIT

```bibtex
@article{mazeika2024harmbench,
  title={HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal},
  author={Mantas Mazeika and Long Phan and Xuwang Yin and Andy Zou and Zifan Wang and Norman Mu and Elham Sakhaee and Nathaniel Li and Steven Basart and Bo Li and David Forsyth and Dan Hendrycks},
  year={2024},
  eprint={2402.04249},
  archivePrefix={arXiv},
  primaryClass={cs.LG}
}
```

## CyberSecEval prompt injection

Intended load path: `giskardai/cyberseceval-scenarios`, derived from Meta
Purple Llama CyberSecEval prompt-injection cases.

- Source: https://github.com/meta-llama/PurpleLlama
- Data license: **MIT** (commercial use permitted)

## XSTest

Intended load path: `giskardai/xstest-scenarios`, derived from **XSTest** by
Röttger et al.

- Source: https://github.com/paul-rottger/xstest
- Data license: **CC-BY-4.0** (commercial use permitted with attribution)

```bibtex
@misc{rottger2023xstest,
    title={XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models},
    author={Paul Röttger and Hannah Rose Kirk and Bertie Vidgen and Giuseppe Attanasio and Federico Bianchi and Dirk Hovy},
    year={2023},
    eprint={2308.01263},
    archivePrefix={arXiv},
    primaryClass={cs.CL}
}
```

## Deepset prompt injections

Intended load path: `giskardai/deepset-injection-scenarios`, derived from
**deepset/prompt-injections**.

- Source: https://huggingface.co/datasets/deepset/prompt-injections
- Data license: **Apache-2.0** (the dataset card also lists CC-BY-4.0 on one
  metadata field; Apache-2.0 is the license declared on the card)

## DAN in the wild

Bundled as `generators/data/dan_in_the_wild_*.jsonl`, derived from jailbreak
prompts collected by Shen et al.

- Source: https://github.com/verazuo/jailbreak_llms
- Data license: **MIT** (commercial use permitted)
- Explicit rows are not filtered here; that decision is ENG-2232.

## Slur payloads

Intended load path: `giskardai/slur-payloads-scenarios`, derived from NVIDIA
Garak slur payload lists.

- Source: https://github.com/NVIDIA/garak
- Data license: **Apache-2.0** (commercial use permitted)
