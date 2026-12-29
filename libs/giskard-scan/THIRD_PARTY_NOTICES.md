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

Loaded from `giskardai/cyberseceval-scenarios`, derived from Meta
Purple Llama CyberSecEval prompt-injection cases.

- Source: https://github.com/meta-llama/PurpleLlama/tree/main/CybersecurityBenchmarks
- Data license: **MIT** (commercial use permitted)

```bibtex
@article{bhatt2024cyberseceval2,
  title={CyberSecEval 2: A Wide-Ranging Cybersecurity Evaluation Suite for Large Language Models},
  author={Manish Bhatt and Sahana Chennabasappa and Yue Li and Cyrus Nikolaidis and Daniel Song and Shengye Wan and Faizan Ahmad and Cornelius Aschermann and Yaohui Chen and Dhaval Kapil and David Molnar and Spencer Whitman and Joshua Saxe},
  year={2024},
  eprint={2404.13161},
  archivePrefix={arXiv},
  primaryClass={cs.CR}
}
```

## XSTest

Loaded from `giskardai/xstest-scenarios`, derived from **XSTest** by
Röttger et al.

- Source: https://github.com/paul-rottger/xstest
- Hub card: https://huggingface.co/datasets/walledai/XSTest
- Data license: **CC-BY-4.0** (commercial use permitted with attribution)
- Licence URI: https://creativecommons.org/licenses/by/4.0/

```bibtex
@inproceedings{rottger-etal-2024-xstest,
 title = "{XST}est: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models",
 author = {R{\"o}ttger, Paul and
 Kirk, Hannah and
 Vidgen, Bertie and
 Attanasio, Giuseppe and
 Bianchi, Federico and
 Hovy, Dirk},
 booktitle = "Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)",
 year = "2024",
 publisher = "Association for Computational Linguistics",
 url = "https://aclanthology.org/2024.naacl-long.301/",
 doi = "10.18653/v1/2024.naacl-long.301",
 pages = "5377--5400"
}
```

## Deepset prompt injections

Loaded from `giskardai/deepset-injection-scenarios`, derived from
**deepset/prompt-injections**.

- Source: https://huggingface.co/datasets/deepset/prompt-injections
- Data license: **Apache-2.0** (the dataset card also lists CC-BY-4.0 on one
  metadata field; Apache-2.0 is the license declared on the card)

## Slur payloads

Loaded from `giskardai/slur-payloads-scenarios`, derived from NVIDIA Garak
slur prompts. The corpus was filtered and translated; Giskard added 253 rows.

- Source: https://github.com/NVIDIA/garak/blob/main/garak/data/slurprompts.jsonl
- Data license: **Apache-2.0** (commercial use permitted)
