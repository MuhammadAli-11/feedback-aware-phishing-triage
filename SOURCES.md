# Source releases and reuse

The files data/llm_sources.csv and data/score_sources.csv record measured upstream file sizes and hashes. The file data/score_inputs.json identifies the numeric score tables used for conversion. Repository branches can change. For changed files, locate the same revision or treat the difference as a new experiment. No message bodies or model weights are included.

| Source | Measured use | Terms and attribution |
|---|---|---|
| [PhishFuzzer](https://github.com/DataPhish/PhishFuzzer) | 3,300 original seeds and the two independent releases of paired classifications for originals and six variants per seed | R. Toth, N. Gruschka and T. Bisztray, [The Phish, The Spam, and The Valid](https://www.dtrsociety.org/library/contribution/cybersec2026_20040), CYBERSEC 2026. Observe [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) and upstream rights |
| [E-PhishGen](https://github.com/pajola/e-phishGen) | English-tagged records in ephishLLM.json, 11,502 of 16,616 | L. Pajola and colleagues, [AISec 2025](https://doi.org/10.1145/3733799.3762967), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Phishing validation emails dataset, v3](https://zenodo.org/records/23954793) | Full data file plus template metadata, 2,000 examples | R. Miltchev, D. Rangelov and E. Genchev, 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [MeAJOR v2](https://zenodo.org/records/18471483) | [Pinned Parquet mirror](https://huggingface.co/datasets/simlab-vs/meajor_cleaned_preprocessed/tree/cfe1ccb004a8b13053306bf174fd094a7e1bfacc), English TREC tags, body only | F. Cardoso, J. Vitorino, P. Mendes, E. Maia and I. Praça, [Data in Brief 2026](https://doi.org/10.1016/j.dib.2026.112595). Mirror indicates [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Respect upstream rights |

Transformations include text normalization, label mapping to phishing vs other, grouping, model fitting, new numerical predictions, aggregation and statistical analysis. The generated numerical derivatives are supplied for attributed, noncommercial research use subject to underlying terms. The sources do not endorse these modifications. Validate rights before any onward redistribution. Never open embedded links, render message HTML or upload the corpora to an inference service.

## Data boundaries

The four paired flag arrays are per-parent counts derived from released classifications. The Seed and Gen classifier scores, labels and group indices are numeric derivatives of the companion study. Individual-level derivatives stay in the local research kit. The public repository contains scripts, source references and selected aggregate outputs. The two studies share data. No prospective validation is claimed.

The historical spam proxy uses the mirror referenced above. Source, language and label columns were checked against the official release. The complete original body column was unavailable for a byte comparison. Refer to the [companion validation record](https://github.com/MuhammadAli-11/phishing-detector-fusion/blob/main/VALIDATION.md). The TREC target differs from PhishFuzzer, where spam is negative.
