# Code context

Working notes for the Cyber Clinic code. Read this before picking the project back up.

Last updated 27 November 2026.

## Where things stand

Every result table the paper needs is finished. What remains is editing the manuscript and, after that, the software layer that was always planned for later: the Streamlit bench, the FastAPI backend and the browser extension.

The paper has been approved by the supervisor and is going to a journal. The DPDP rule engine and safety score are not part of this paper, and DPDP stays as motivation only.

## Decisions that shape the code

A category labels an OPP-115 segment when at least two of the three annotators chose it, counted from the raw annotation rows rather than the consolidated file.

OPP-115 folds are grouped by policy so that no policy appears on both sides of a split. The fold assignment lives in a column of `opp115_segments.csv`, and the transformer scripts read it rather than making their own, which keeps the baseline and transformer tables on identical splits.

EC folds use seed 42 to match `baseline_ec.py`. An earlier EC transformer run used seed 82, which is why its numbers differ slightly from the four-protocol run. The four-protocol run is the one to cite.

Learning rates are chosen on a validation split carved out of the training folds. The test fold is never used for any choice. Where folds are grouped, the validation split is group-aware too, so pages cannot leak in through tuning.

The paper reports the plain 0.5 cut-off. Per-category tuned thresholds were computed and changed results by a few thousandths either way, so they are reported as a check that changed nothing.

## Dataset facts

OPP-115: 115 policies, 3,792 segments, 3,729 of them labelled, 23,194 raw annotation rows, exactly three annotators per policy, 77,906 highlighted spans with no offset problems. Segments per category run from 1,209 for First Party Collection/Use down to 31 for Do Not Track. Median segment length is 75 tokens and the longest is 431, so nothing is cut at the 512-token limit.

EC dark patterns: 2,356 rows, balanced 1,178 each way, 1,248 page ids, 7 duplicate texts, 2,092 text templates once numbers are replaced. Columns are page_id, text, label and Pattern Category. The task as run is binary, matching `baseline_ec.py`.

## Results

OPP-115, 95 percent intervals from 1,000 bootstrap resamples of policies:

- Logistic Regression micro 0.775, macro 0.765
- Linear SVM micro 0.778, macro 0.756
- RoBERTa-base micro 0.830 [0.817, 0.841], macro 0.805 [0.788, 0.821]
- PrivBERT micro 0.847 [0.834, 0.858], macro 0.827 [0.808, 0.843]

Paired differences, PrivBERT against each: beats LogReg by 0.072 micro and 0.061 macro, beats LinearSVM by 0.069 and 0.070, beats RoBERTa by 0.017 and 0.022. All intervals clear of zero.

Two categories need care in the write-up. Data Retention rises from 0.508 to 0.630, which looks like the headline improvement, but against LogReg the paired interval runs from -0.042 to +0.295 and so is not distinguishable. With 78 segments there is not enough data to be sure. Do Not Track reads 0.949 for LogReg against 0.903 for PrivBERT, which looks like a baseline win, but that difference is also not distinguishable, p around 0.23 on 31 segments. Neither should be claimed as proven.

EC dark patterns, accuracy by protocol, RoBERTa then PrivBERT: stratified 0.966 and 0.971, grouped by page_id 0.968 and 0.970, grouped by template 0.970 and 0.971, duplicates removed 0.971 and 0.971. Baselines sit between 0.947 and 0.954 throughout, and the length-only control at about 0.84. PrivBERT beats the baselines in every protocol with intervals clear of zero, and beats RoBERTa only in the stratified protocol.

The reading for the paper: domain pretraining helps on policy prose and not on dark-pattern interface strings, and no model's score drops when near-duplicate strings are kept out of the test folds, so leakage is not inflating the dark-pattern numbers.

## Demo case studies

Meta, Google covering YouTube and X, run through both the TF-IDF model and PrivBERT. Segment counts are identical across the two, 544, 178 and 110, because the splitter is unchanged.

Segments with no category predicted fell from 17, 15 and 8 percent under TF-IDF to 3 of 544, 1 of 178 and none of 110 under PrivBERT.

Do Not Track is found in none of the three, and none of the source texts contains the phrase, so the absence is correct.

Data Security appears in only two X segments. The X text mentions encryption or safeguards once and has no dedicated security section, against three mentions for Google and four for Meta. This is a finding about the policy rather than a weakness in the model, and it is the kind of result the framework exists to surface.

## Environment

Python 3.12. `requirements.txt` pins numpy 1.26.4, pandas 3.0.5 and scikit-learn 1.5.2. Local inference also needs torch 2.15.0 and transformers 4.46.3.

Pin transformers to 4.46.3. The models were trained with that version and a different major version can change tokenizer defaults.

PyTorch would not load until Windows Smart App Control was turned off, which blocked its unsigned DLLs with OSError WinError 4551. That setting is now off and cannot be turned back on without reinstalling Windows.

Training runs on Kaggle with a T4. Things worth remembering about that: each script's time budget counts from its own start, so two scripts in one notebook can run past the 12-hour session cap and lose the whole session's output, which is why the budgets are patched down in the notebook cell that copies the scripts. Finished runs resume by attaching the previous version's output as an input. A 1 GB output download failed once through the browser and needed retrying.

## What was run and when

25 to 26 November, two sessions: OPP-115 and EC transformer studies, 100 training runs, both final models saved.

27 November, one session of 5 hours 45 minutes: the four-protocol EC study, 200 training runs.

27 November, locally: baselines rerun after the laptop reset and reproduced exactly, bootstrap intervals for both transformer studies, and the three demo policies rerun through PrivBERT.

Earlier: 14 of 14 pipeline tests passing, 20 of 20 reproduction checks in `rerun_all.py`, and the LLM pilot on 50 OPP-115 segments reaching micro F1 0.825 against 0.760 for the baseline, with all 62 quoted sentences matching their segments exactly.

## Still open

Edit the manuscript: Tables 2 and 3, RQ1, the abstract, the conclusion and the case-study section.

Older items not yet closed: reviewing the 47 missed Data Retention segments prepared in `retention_review.csv`, the validator relevance check, and the backup script run.

Later phases: Streamlit bench, FastAPI backend, browser extension.

## Files not to run by mistake

`Code\Kaggle Out\results_out` holds the copies of the training scripts that Kaggle actually ran, with cloud paths baked in. They are kept for the record. The originals are `train_transformers_full.py`, `train_transformer_ec.py` and `train_transformer_ec_protocols.py`.
