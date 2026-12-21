# Cyber Clinic
 
Code for an NLP framework that reads privacy policies and flags dark patterns. It classifies privacy-policy text into the ten OPP-115 data practice categories, detects dark-pattern strings on e-commerce pages, and checks that any quoted evidence really appears in the source text.
 
This is a year-long undergraduate research project at VIT Bhopal University. The repository reflects ongoing work rather than a finished release.
 
## What is here
 
The pipeline has five parts.
 
Loading and labelling turns the raw OPP-115 release into a table of segments with one column per category. A category labels a segment when at least two of the three annotators chose it.
 
Classification compares TF-IDF baselines against two transformers on the same folds. The transformers are RoBERTa-base and PrivBERT, the latter pretrained on privacy policies.
 
Evaluation reports F1 with bootstrap confidence intervals and paired tests, so differences between models can be read as real or not.
 
Application runs a trained model over a policy document and prints, for each segment, the categories found and the sentence that most supports each one.
 
Generalisation checks test the trained models on data they were not built or tuned on: an LLM pilot on OPP-115 segments, a transfer test on the APP-350 corpus, and a transfer test on Mathur et al.'s raw dark-pattern crawl.
 
## Results
 
### OPP-115 practice classification
 
Five folds grouped by policy, three seeds for the transformers, 95 percent intervals from 1,000 bootstrap resamples of policies.
 
| model | micro F1 | macro F1 |
|---|---|---|
| TF-IDF + Logistic Regression | 0.775 [0.760, 0.788] | 0.765 [0.745, 0.783] |
| TF-IDF + Linear SVM | 0.778 [0.762, 0.793] | 0.756 [0.735, 0.776] |
| RoBERTa-base | 0.830 [0.817, 0.841] | 0.805 [0.788, 0.821] |
| PrivBERT | 0.847 [0.834, 0.858] | 0.827 [0.808, 0.843] |
 
PrivBERT beats RoBERTa by 1.7 points of micro F1 with the interval clear of zero. Since the two models differ only in pretraining data, this is evidence that pretraining on privacy policies helps.
 
Per-category F1, PrivBERT then RoBERTa:
 
| category | PrivBERT | RoBERTa |
|---|---|---|
| First Party Collection/Use | 0.904 | 0.884 |
| Third Party Sharing/Collection | 0.882 | 0.866 |
| International and Specific Audiences | 0.910 | 0.906 |
| Do Not Track | 0.903 | 0.900 |
| Policy Change | 0.889 | 0.863 |
| Data Security | 0.811 | 0.790 |
| User Access, Edit and Deletion | 0.806 | 0.803 |
| Other | 0.777 | 0.766 |
| User Choice/Control | 0.761 | 0.736 |
| Data Retention | 0.630 | 0.534 |
 
Data Retention is the weakest category for every model (TF-IDF Logistic Regression scores 0.508 here), and the transformer gain on it is suggestive rather than proven, since the confidence interval against the Logistic Regression baseline crosses zero. Do Not Track is the one category where a TF-IDF baseline (Logistic Regression, F1 0.949) still beats both transformers, but that difference is also not statistically distinguishable.
 
### Dark-pattern detection (EC dataset)
 
Accuracy under each of four splitting protocols, three seeds for the transformers.
 
| protocol | LogReg | LinearSVM | RoBERTa | PrivBERT |
|---|---|---|---|---|
| stratified, all rows | 0.949 | 0.954 | 0.966 | 0.971 |
| grouped by page_id | 0.948 | 0.950 | 0.968 | 0.970 |
| grouped by text template | 0.947 | 0.952 | 0.970 | 0.971 |
| duplicate texts removed | 0.950 | 0.954 | 0.971 | 0.971 |
 
Scores do not drop when near-duplicate strings are kept out of the test folds, so the transformer advantage is not an artefact of leakage. A control using only text length, digit count and capitalisation reaches about 0.84, which shows the task is not solvable from surface features alone. RoBERTa and PrivBERT are statistically indistinguishable in three of the four protocols, unlike on OPP-115, which suggests pretraining on privacy policies helps with policy prose but not with short e-commerce interface strings.
 
### Generalisation checks
 
These test the trained models on data outside their own evaluation, as a check on how far the main results above actually hold.
 
LLM pilot (zero and few-shot prompting, Claude Haiku 4.5, 50 OPP-115 segments across 10 prompts): micro F1 0.825 against 0.760 for the TF-IDF baseline on the same subset. All 62 quoted supporting sentences from the model were verified as exact matches in the source segment text.
 
APP-350 transfer test (the OPP-115 model applied to a differently annotated corpus, First Party and Third Party categories only, since those are the two the two schemas share):
 
| split | First Party F1 | Third Party F1 |
|---|---|---|
| all 350 policies, synthetic segments included | 0.560 | 0.267 |
| test split only, non-synthetic | 0.575 | 0.266 |
 
The drop from the OPP-115 numbers above shows the model does not transfer cleanly to a different annotation scheme, especially for Third Party Sharing/Collection. This is reported as a limitation of the current model rather than hidden.
 
Mathur et al. raw dark-pattern crawl (the EC-trained model applied to known dark-pattern instances from a different, earlier crawl): overall recall 0.958 (1,449 of 1,512 caught). Scarcity and Social Proof patterns are caught almost every time (recall 0.996 and 0.984); Forced Action and Sneaking are the weakest categories, though each has very few examples in this crawl (4 and 12 rows).
 
### Real-world case studies
 
The trained PrivBERT model (`demo_policy_transformer.py`) was run on three current privacy policies as a qualitative check: Meta (544 segments), Google/YouTube (178 segments) and X (110 segments). Segments with no predicted category fell to under 1% in each policy, down from 17%, 15% and 8% under the TF-IDF baseline. Policy Change and Data Retention sections were correctly located in all three policies; Do Not Track was correctly found in none, since none of the three texts mentions it.
 
## Setup
 
Requires Python 3.12 specifically. The pinned numpy version has no wheel for Python 3.13 or newer, and a different numpy version can change the reported results slightly.
 
```bash
python3.12 -m venv .venv
source .venv/bin/activate        # .venv\Scripts\activate on Windows
pip install -r requirements.txt
```
 
All scripts resolve their own paths relative to their own location, so the project runs regardless of where it sits on disk, on Windows, macOS or Linux.
 
Training the transformers needs a GPU. This was done on Kaggle notebooks (`run_training.ipynb`, `run_ec_protocols.ipynb`), which copy the training scripts, patch their paths for the Kaggle environment and run them there. Everything else runs on a laptop CPU.
 
## Data
 
The datasets are not included in this repository. `Data/DATA_SOURCES.md` records where each one came from, with commit hashes and licence terms. Expected layout:
 
```
Data/raw/opp115/OPP-115              OPP-115 release
Data/raw/ec-darkpattern/dataset      dataset.tsv, Apache-2.0
Data/raw/app350/APP-350_v1.1         used for the transfer test
Data/raw/mathur-dark-patterns        used for the transfer test
Data/processed                       everything the scripts write
Data/demo_policies                   policy texts used as case studies
```
 
## Running it
 
Build the segment table and the baselines:
 
```bash
python opp115_loader.py
python build_segments_table.py
python baseline_opp115.py
python baseline_ec.py
```
 
Train the transformers on a GPU through the notebooks, then put the output folders `transformer_full`, `transformer_ec` and `transformer_ec_protocols` into `Data/processed`.
 
Confidence intervals and paired tests:
 
```bash
python bootstrap_ci.py
python bootstrap_transformer.py
python bootstrap_ec_protocols.py
```
 
Run a policy through the trained model:
 
```bash
python demo_policy_transformer.py "../Data/demo_policies/x.txt"
```
 
Generalisation checks:
 
```bash
cd tests
python test_on_app350.py
python test_on_mathur_raw.py
cd ..
```
 
Tests:
 
```bash
cd tests
python test_pipeline.py
python test_validator.py
cd ..
python rerun_all.py
```
 
`rerun_all.py` rebuilds everything from the raw data and compares the result against the recorded numbers.
 
## Files
 
Loading and preparation: `opp115_loader.py`, `parse_one_policy.py`, `check_all_policies.py`, `build_segments_table.py`, `ec_loader.py`, `check_ec_lines.py`, `policy_splitter.py`
 
Baselines and final models: `baseline_opp115.py`, `baseline_ec.py`, `train_final_model.py`
 
Transformer training: `train_transformers_full.py`, `train_transformer_ec.py`, `train_transformer_ec_protocols.py`, `run_training.ipynb`, `run_ec_protocols.ipynb`
 
Evaluation: `bootstrap_ci.py`, `bootstrap_transformer.py`, `bootstrap_ec_protocols.py`, `export_errors.py`, `evidence_validator.py`
 
Application: `demo_policy.py` (TF-IDF version), `demo_policy_transformer.py` (PrivBERT version)
 
LLM pilot: `make_pilot_files.py`, `score_pilot.py`
 
Data exploration, one-off scripts used while building the loaders: `inspect_app350.py`, `inspect_mathur.py`, `peek_app350_schema.py`, `peek_mathur_dp.py`, `find_mathur_labels.py`
 
Retention follow-up: `prepare_retention_review.py`, `count_retention_review.py`
 
Figures: `figures/` (one script per figure, plus a shared style module)
 
Tests: `tests/test_pipeline.py`, `tests/test_validator.py`, `tests/test_on_app350.py`, `tests/test_on_mathur_raw.py`, `rerun_all.py`
 
Notes: `CODE_CONTEXT.md`
 
## Reproducing the numbers
 
Seeds are fixed throughout. The OPP-115 folds use seed 82 and are grouped by policy, so no policy appears in both training and test. The EC folds use seed 42, matching the baseline script and the four-protocol study together. The transformer studies use seeds 82, 83 and 84 and report the mean with a standard deviation. Learning rates are chosen on a validation split taken from the training folds, never from the test fold.
 
## Status
 
This is an active research project. The classification and dark-pattern detection pipeline above is complete, and its numbers are reproducible end to end. The DPDP Act rule-mapping and Privacy Safety Score described in the original project proposal are future work and are not implemented in this repository yet.
 
## Author
 
Durgesh Potukuchi, Integrated M.Tech in Computer Science and Engineering with specialisation in Cyber Security, School of Computing Science Engineering and Artificial Intelligence, VIT Bhopal University. Supervised by Dr. T. Venkateswara Rao.
 