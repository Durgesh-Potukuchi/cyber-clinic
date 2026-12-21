# Code context
 
Working notes for the Cyber Clinic code. Read this before picking the project back up.
 
Last updated 21 December 2026.
 
## Where things stand
 
Every result table this project needs is finished and verified against its own logged ground truth: OPP-115 classification, EC dark-pattern detection, bootstrap intervals, the generalisation checks and the demo case studies. The DPDP rule engine and safety score stay as motivation only and are not implemented here.
 
In December the whole project moved from a Windows laptop to a MacBook Air (Apple Silicon), copying the full folder (code and data) across rather than re-cloning. All hardcoded Windows paths were first rewritten to the new Mac path, then converted to fully portable pathlib expressions, so the code no longer depends on any specific machine, OS or username. Test scripts now live in `Code/tests/`. See the Environment section below for details.
 
What remains: the software layer that was always planned for later, the Streamlit bench, the FastAPI backend and the browser extension.
 
## Decisions that shape the code
 
A category labels an OPP-115 segment when at least two of the three annotators chose it, counted from the raw annotation rows rather than the consolidated file.
 
OPP-115 folds are grouped by policy so that no policy appears on both sides of a split. The fold assignment lives in a column of `opp115_segments.csv`, and the transformer scripts read it rather than making their own, which keeps the baseline and transformer tables on identical splits.
 
EC folds use seed 42 to match `baseline_ec.py`. An earlier EC transformer run used seed 82, which is why its numbers differ slightly from the four-protocol run. The four-protocol run is the one to cite.
 
Learning rates are chosen on a validation split carved out of the training folds. The test fold is never used for any choice. Where folds are grouped, the validation split is group-aware too, so pages cannot leak in through tuning.
 
Classification uses the plain 0.5 cut-off. Per-category tuned thresholds were computed as a check and changed results by only a few thousandths either way, so they don't change any of the comparisons above.
 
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
 
## Generalisation checks
 
LLM pilot on 50 OPP-115 segments across 10 prompts (zero/few-shot, Claude Haiku 4.5): micro F1 0.825 against 0.760 for the baseline on the same subset, with all 62 quoted sentences matching their segments exactly.
 
APP-350 transfer test, the OPP-115 model applied to a differently annotated corpus, First Party and Third Party categories only (the two the schemas share): First Party F1 0.560 across all 350 policies, 0.575 on the non-synthetic test split only; Third Party F1 0.267 and 0.266 respectively. Reported as a limitation: the model does not transfer cleanly to a different annotation scheme, especially for Third Party Sharing/Collection.
 
Mathur et al. raw dark-pattern crawl, the EC-trained model applied to known dark-pattern instances from a different, earlier crawl: overall recall 0.958 (1,449 of 1,512 caught). Scarcity and Social Proof are caught almost every time (recall 0.996 and 0.984); Forced Action and Sneaking are weakest, though each has very few examples in this crawl (4 and 12 rows).
 
## Environment
 
Python 3.12. `requirements.txt` pins numpy 1.26.4, pandas 3.0.5 and scikit-learn 1.5.2. Local inference also needs torch 2.15.0 and transformers 4.46.3.
 
Pin transformers to 4.46.3. The models were trained with that version and a different major version can change tokenizer defaults.
 
The project moved from Windows to a MacBook Air (Apple Silicon) in December 2026, copying the full folder (code and data) across rather than re-cloning. Python 3.12 is installed separately via Homebrew, alongside the Mac's own system Python, in a project-local venv (`.venv/`, created with `python3.12 -m venv .venv`). All hardcoded Windows paths (`D:\Cyber Clinic\...`) were first rewritten to the Mac equivalent, then converted to fully portable pathlib expressions (`Path(__file__).resolve().parent.parent / "Data" / ...`), so the project no longer depends on any specific machine, OS or username. Test scripts were moved into `Code/tests/` and had their path depth and a couple of sibling-file references adjusted to match. All of this was verified by rerunning `check_all_policies.py`, `baseline_opp115.py` and the full test suite and getting the exact same numbers as before the move.
 
Historical note, Windows machine: PyTorch would not load until Windows Smart App Control was turned off, which blocked its unsigned DLLs with OSError WinError 4551. Not applicable on the current Mac setup; torch loads directly on Apple Silicon.
 
Training runs on Kaggle with a T4. Things worth remembering about that: each script's time budget counts from its own start, so two scripts in one notebook can run past the 12-hour session cap and lose the whole session's output, which is why the budgets are patched down in the notebook cell that copies the scripts. Finished runs resume by attaching the previous version's output as an input. A 1 GB output download failed once through the browser and needed retrying.
 
## What was run and when
 
25 to 26 November, two sessions: OPP-115 and EC transformer studies, 100 training runs, both final models saved.
 
27 November, one session of 5 hours 45 minutes: the four-protocol EC study, 200 training runs.
 
27 November, locally: baselines rerun after the laptop reset and reproduced exactly, bootstrap intervals for both transformer studies, and the three demo policies rerun through PrivBERT.
 
Earlier: 14 of 14 pipeline tests passing, 20 of 20 reproduction checks in `rerun_all.py`, and the LLM pilot on 50 OPP-115 segments reaching micro F1 0.825 against 0.760 for the baseline, with all 62 quoted sentences matching their segments exactly.
 
21 December: project migrated from Windows to Mac, all hardcoded paths converted to portable pathlib expressions, test scripts moved into `Code/tests/`, and both the baseline and test-suite numbers reproduced exactly after the move.
 
## Still open
 
Reviewing the 47 missed Data Retention segments prepared in `retention_review.csv`, the validator relevance check, and the backup script run.
 
Later phases: Streamlit bench, FastAPI backend, browser extension.
 
## Files not to run by mistake
 
`Code/Kaggle Out/results_out` holds the copies of the training scripts that Kaggle actually ran, with cloud paths baked in. They are kept for the record. The originals are `train_transformers_full.py`, `train_transformer_ec.py` and `train_transformer_ec_protocols.py`.
 