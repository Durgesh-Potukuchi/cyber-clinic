# Cyber Clinic

Code for an NLP framework that reads privacy policies and flags dark patterns. It classifies privacy-policy text into the ten OPP-115 data practice categories, detects dark-pattern strings on e-commerce pages, and checks that any quoted evidence really appears in the source text.

The work supports a research paper and a year-long project at VIT Bhopal University.

## What is here

The pipeline has four parts.

Loading and labelling turns the raw OPP-115 release into a table of segments with one column per category. A category labels a segment when at least two of the three annotators chose it.

Classification compares TF-IDF baselines against two transformers on the same folds. The transformers are RoBERTa-base and PrivBERT, the latter pretrained on privacy policies.

Evaluation reports F1 with bootstrap confidence intervals and paired tests, so differences between models can be read as real or not.

Application runs a trained model over a policy document and prints, for each segment, the categories found and the sentence that most supports each one.

## Results

OPP-115 practice classification, five folds grouped by policy, three seeds for the transformers, 95 percent intervals from 1,000 bootstrap resamples of policies.

| model | micro F1 | macro F1 |
|---|---|---|
| TF-IDF + Logistic Regression | 0.775 [0.760, 0.788] | 0.765 [0.745, 0.783] |
| TF-IDF + Linear SVM | 0.778 [0.762, 0.793] | 0.756 [0.735, 0.776] |
| RoBERTa-base | 0.830 [0.817, 0.841] | 0.805 [0.788, 0.821] |
| PrivBERT | 0.847 [0.834, 0.858] | 0.827 [0.808, 0.843] |

Dark-pattern detection on the EC dataset, accuracy under each of four splitting protocols.

| protocol | LogReg | LinearSVM | RoBERTa | PrivBERT |
|---|---|---|---|---|
| stratified, all rows | 0.949 | 0.954 | 0.966 | 0.971 |
| grouped by page_id | 0.948 | 0.950 | 0.968 | 0.970 |
| grouped by text template | 0.947 | 0.952 | 0.970 | 0.972 |
| duplicate texts removed | 0.950 | 0.954 | 0.970 | 0.970 |

Scores do not drop when near-duplicate strings are kept out of the test folds, so the transformer advantage is not an artefact of leakage. A control using only text length, digit count and capitalisation reaches about 0.84, which shows the task is not solvable from surface features.

PrivBERT beats RoBERTa on OPP-115 by 1.7 points of micro F1 with the interval clear of zero, and the two are indistinguishable on dark patterns under three of the four protocols. Pretraining on privacy policies helps on policy prose and not on shop interface strings.

## Setup

Python 3.12 on Windows. From the `Code` folder:

```
python -m pip install -r requirements.txt
python -m pip install torch==2.15.0 transformers==4.46.3
```

The transformers version matters. The saved models were trained with 4.46.3 and a different major version can change tokenizer defaults.

Training the transformers needs a GPU. It was done on Kaggle notebooks using `run_training.ipynb` and `run_ec_protocols.ipynb`, which copy the training scripts, patch their paths and run them. Everything else runs on a laptop CPU.

## Data

The datasets are not in this repository. `DATA_SOURCES.md` in the `Data` folder records where each came from, with commit hashes and licence terms. The expected layout is:

```
Data\raw\opp115\OPP-115            OPP-115 release
Data\raw\ec-darkpattern\dataset    dataset.tsv, Apache-2.0
Data\raw\app350\APP-350_v1.1       optional
Data\raw\mathur-dark-patterns      supporting source
Data\processed                     everything the scripts write
Data\demo_policies                 policy texts used as case studies
```

## Running it

Build the segment table and the baselines:

```
python opp115_loader.py
python build_segments_table.py
python baseline_opp115.py
python baseline_ec.py
```

Train the transformers on a GPU through the notebooks, then put the output folders `transformer_full`, `transformer_ec` and `transformer_ec_protocols` into `Data\processed`.

Confidence intervals and paired tests:

```
python bootstrap_ci.py
python bootstrap_transformer.py
python bootstrap_ec_protocols.py
```

Run a policy through the trained model:

```
python demo_policy_transformer.py "D:\Cyber Clinic\Data\demo_policies\x.txt"
```

Checks:

```
python test_pipeline.py
python rerun_all.py
```

`rerun_all.py` rebuilds everything from the raw data and compares the result against the recorded numbers.

## Files

Loading and preparation: `opp115_loader.py`, `parse_one_policy.py`, `check_all_policies.py`, `build_segments_table.py`, `ec_loader.py`, `inspect_ec.py`, `policy_splitter.py`

Baselines: `baseline_opp115.py`, `baseline_ec.py`, `train_final_model.py`

Transformer training: `train_transformers_full.py`, `train_transformer_ec.py`, `train_transformer_ec_protocols.py`, `run_training.ipynb`, `run_ec_protocols.ipynb`

Evaluation: `bootstrap_ci.py`, `bootstrap_transformer.py`, `bootstrap_ec_protocols.py`, `export_errors.py`, `evidence_validator.py`

Application: `demo_policy.py`, `demo_policy_transformer.py`

Tests: `test_pipeline.py`, `test_validator.py`, `rerun_all.py`

Notes: `CODE_CONTEXT.md`, `LOADER_PLAN.md`

## Reproducing the numbers

Seeds are fixed throughout. The OPP-115 folds use seed 82 and are grouped by policy, so no policy appears in both training and test. The EC folds use seed 42 to match the baseline script. The transformer studies use seeds 82, 83 and 84 and report the mean with a standard deviation. Learning rates are chosen on a validation split taken from the training folds, never from the test fold.

## Author

Durgesh Potukuchi, Integrated M.Tech in Computer Science and Engineering with specialisation in Cyber Security, School of Computing Science Engineering and Artificial Intelligence, VIT Bhopal University. Supervised by Dr. T. Venkateswara Rao.
