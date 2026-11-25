# CODE_CONTEXT.md

Handoff file for the Cyber Clinic implementation. Written 04-10-2026. Updated 05-10-2026 with EC results, intervals, error analysis and the evidence validator. Updated 06-10-2026 with the final model, the command-line demo, the loader tests and the three-policy demonstration (Meta, Google/YouTube, X).
Use it to restart work in a new chat: upload this file together with the `.py` files from `D:\Cyber Clinic\Code`, and say "continue from CODE_CONTEXT.md".

Related files: `DATA_SOURCES.md` (provenance), `LOADER_PLAN.md` (design and decisions), `Cyber_Clinic_Review1_Findings.docx` / `.pdf` (main findings report), `Cyber_Clinic_Demo_Findings_Three_Policies.docx` / `.pdf` (demo on Meta, Google/YouTube and X), `Literature_Matrix.xlsx` (reading list matrix), `Data\demo_policies\README.txt` (demo policy sources and dates).

---

## 1. Project in one paragraph

Project: "An NLP-Driven Framework for Automated Dark Pattern Detection and Privacy Policy Audit under the Indian DPDP Act".
Four studies: (1) OPP-115 privacy-practice classification, (2) textual dark-pattern detection (EC dataset plus a self-created consent set), (3) evidence grounding / hallucination analysis, (4) DPDP red-flag identification.
First paper focuses on the OPP-115 comparison and evidence validation. Scope is English only.
Review 1 is a progress check in the middle of semester 7, 50 marks, with 25% weightage counted toward the final grade. About one week remained on 04-10-2026.

## 2. Working preferences (how to help)

- Incremental, module by module. Discuss design before big code.
- The user is the sole developer and must understand every line. They describe themselves as weak at coding.
- Code style: plain and simple, minimal comments, no type hints, no docstrings, no argparse. Settings as variables at the top of the file.
- Always give the terminal command together with the code.
- Test code on a small fixture before delivering it.
- Windows, PowerShell, VS Code.
- Output files that contain policy text must be UTF-8 (the demo forces this, because redirecting output with `>` uses the older Windows character set and crashes on symbols such as bullets).

## 3. Environment

- Machine: Windows. Project root `D:\Cyber Clinic`.
- Python: two installations exist. Plain `python` lacked numpy. **Use `python3.12`** (Microsoft Store Python 3.12, which has numpy 1.26.4, pandas 3.0.5, scikit-learn 1.5.2). The user wants to keep only one Python and set up a virtual environment later (`python -m venv .venv`).
- `requirements.txt` pins numpy==1.26.4, pandas==3.0.5, scikit-learn==1.5.2.
- Git: code is committed to GitHub in small commits (loader and parser, validation and label table, baselines). `.gitignore` excludes `../Data/`, zips, model files, `.env`, `.venv`, `__pycache__`.
- Backup plan: Git remote for code, `backup_cyber_clinic.bat` (robocopy to an external drive, edit `DRIVE` and `DEST` first), cloud copy of irreplaceable files.

Folder layout:

```
D:\Cyber Clinic\
    Code\                      (scripts, git repo)
    Data\
        raw\
            opp115\OPP-115\            (annotations, consolidation, sanitized_policies, ...)
            app350\APP-350_v1.1\
            ec-darkpattern\            (git clone)
            mathur-dark-patterns\      (git clone)
        processed\                     (opp115_segments.csv, policy_summary.csv, baseline_opp115_results.csv)
        legal\
        DATA_SOURCES.md
    Project Details\  Research Papers\  Syllabus and Guidelines\  Weekly Reports\
```

## 4. Datasets and provenance

| Dataset | Version | Terms |
|---|---|---|
| OPP-115 | zip from usableprivacy.org/data, downloaded 04-10-2026 | CMU, research and teaching only, cite Wilson et al. ACL 2016, readme asks to email Prof. Sadeh a copy of papers using it |
| EC dark-pattern | yamanalab/ec-darkpattern, commit 85ea9df31928d5ad6ea0b106316b441c201adbbe | Apache 2.0 |
| Mathur dark patterns | aruneshmathur/dark-patterns, commit f458f19c4814419acd691f2842d7e1123f14097c | licence not yet checked |
| APP-350 | v1.1, downloaded, not used | see source page |

EC file: `dataset\dataset.tsv`, tab-separated, CRLF line endings, header `page_id, text, label, Pattern Category`, 2362 lines including header but 2356 records (3 records span several lines), label 1 = dark pattern.

## 5. OPP-115 format notes (verified)

- Annotation CSVs (raw and consolidated): no header, Excel dialect. Columns used: 0 annotation ID, 1 batch ID, 2 annotator ID, 3 policy ID (unreliable, does not match file prefix), 4 segment ID (zero-indexed), 5 category, 6 JSON of attributes (`selectedText`, `startIndexInSegment`, `endIndexInSegment`, `value`). Columns 7 and 8 hold URL and date in some order and are not used.
- Join annotations, consolidation and sanitized_policies on the **file name stem**, for example `1017_sci-news.com`.
- Sanitized policy HTML: segments separated by three pipe characters. Segment ID equals position in the split list. Text contains `<br>` tags.
- Span offsets index into the raw segment string including tags. A cleaned version (tags removed, whitespace collapsed) is used for models.
- Merged rows in consolidated files have a `C` prefix on the annotation ID and carry one annotator ID, so annotator counts must come from the raw annotations.
- 10 category names exactly as in the data: First Party Collection/Use; Third Party Sharing/Collection; User Choice/Control; User Access, Edit and Deletion; Data Retention; Data Security; Policy Change; Do Not Track; International and Specific Audiences; Other.

## 6. Code files (all in `D:\Cyber Clinic\Code`)

| File | What it does | Run |
|---|---|---|
| `opp115_loader.py` | Shared functions: `get_segments(policy)`, `get_annotations(policy, source)` (source is raw, 0.5, 0.75 or 1.0), `clean(text)`, `check_span(segment, info)`. Has `ROOT` set to the OPP-115 folder. | imported |
| `parse_one_policy.py` | Prints segments, annotation counts, distinct annotators per category per segment, and the span check for one policy. Own copy of the functions. | `python3.12 parse_one_policy.py raw` or `0.5`, optional second argument is the policy name |
| `check_all_policies.py` | Checks the 4 folders hold the same 115 policies, reads all, runs span check, agreement counts, labels per category. Writes `policy_summary.csv`. | `python3.12 check_all_policies.py` |
| `build_segments_table.py` | Builds `opp115_segments.csv`: policy, segment_id, fold, n_labels, 10 label columns, clean_text, raw_text. Label = category chosen by at least 2 distinct annotators in the raw annotations. Folds: 5, grouped by policy, best of 200 seeds (seed 82). | `python3.12 build_segments_table.py` |
| `baseline_opp115.py` | Drops segments with n_labels = 0, TF-IDF (1-2 grams, min_df 2, sublinear tf) fitted per training fold, one-vs-rest Logistic Regression and Linear SVM with balanced class weights, pooled out-of-fold metrics. Writes `baseline_opp115_results.csv`. | `python3.12 baseline_opp115.py` |
| `ec_loader.py` | `load_ec()` reads the EC TSV with normal quoting, joins line breaks inside texts, checks labels are 0 or 1 and drops empty texts. Used by both EC scripts. | imported |
| `check_ec_lines.py` | Diagnostic that found the multi-line records. | `python3.12 check_ec_lines.py` |
| `inspect_ec.py` | Data report for the EC dataset: record count vs lines, label and category counts, page_ids, duplicates, templates, text length per class, common words, examples. Run on the real file. | `python3.12 inspect_ec.py` |
| `baseline_ec.py` | TF-IDF with Logistic Regression and Linear SVM under four setups (stratified 5-fold, grouped by page_id, grouped by text template with numbers replaced, stratified 5-fold with exact duplicates removed), plus a baseline using only length, digits and capitals, and top words. Writes `baseline_ec_results.csv` and `ec_predictions.csv`. Run on the real file. | `python3.12 baseline_ec.py` |
| `bootstrap_ci.py` | 1,000-sample bootstrap (policies for OPP-115, pages for EC), 95% intervals, paired comparisons. Reads the two predictions files. Writes `bootstrap_opp115.csv`, `bootstrap_ec.csv`. | `python3.12 bootstrap_ci.py` |
| `export_errors.py` | Lists missed Data Retention segments (OPP-115, Logistic Regression) and EC misses and false alarms, with miss rate per category. Writes `errors_opp115_Data_Retention.csv`, `errors_ec.csv`. | `python3.12 export_errors.py` |
| `evidence_validator.py` | `check_quote(segment, quote)` returns exact, normalized, fuzzy, not found or empty, with a score. Fuzzy needs at least 85% of the words to match. Checks existence only, not relevance. | imported |
| `test_validator.py` | Tests the validator on 1,000 OPP-115 gold quotes. Writes `validator_test_results.csv`. | `python3.12 test_validator.py` |
| `train_final_model.py` | Trains TF-IDF (1-2 grams, min_df 2, sublinear tf) with one-vs-rest Logistic Regression (balanced) on all 3,729 labelled OPP-115 segments. Saves `Data\processed\final_model_opp115.joblib`. For the demo only, never for evaluation. | `python3.12 train_final_model.py` |
| `policy_splitter.py` | `clean_page_text` (removes page furniture such as Return to top, Highlights, footnote markers and lists of questions; rebuilds paragraphs when the text is hard-wrapped with no blank lines), `is_heading` (a line of up to 80 characters without a sentence ending, or a question of up to 90 characters), `split_policy` (joins headings to the paragraph below, cuts paragraphs over 1,200 characters at sentence ends). | imported |
| `demo_policy.py` | Reads a policy text file (or a built-in sample), cleans and splits it, predicts categories (probability at least 0.5), prints the likely sentence per category (a heuristic) and the categories not found. Output forced to UTF-8. | `python3.12 demo_policy.py <file.txt> > <output.txt>` |
| `test_pipeline.py` | 14 automated tests on a tiny fake OPP-115 folder and a fake EC file: loader, span check, the real label rule (runs `build_segments_table.py`), EC loader, validator, splitter, page cleaning, hard-wrapped text. Run it before committing. | `python3.12 test_pipeline.py` |

## 7. Results so far (all from real runs)

Validation of all 115 policies: 3,792 segments (none empty), 23,194 raw annotation rows, exactly 3 annotators per policy, 77,906 highlighted spans (76,085 exact, 1,821 after removing tags, 0 problems), 69,020 attributes without a span, 0 out-of-range segment IDs.

Pilot policies: `1017_sci-news.com` has 13 segments, 58 raw rows. `1028_redorbit.com` has 43 segments, 200 rows.

Agreement: 6,442 (segment, category) pairs. 1 annotator: 1,984. 2 annotators: 1,419. 3 annotators: 3,039. At least 2: 4,458 (69%). 63 segments have no category with 2 or more annotators. About 1.2 labels per labelled segment.

Labelled segments per category (at least 2 annotators): First Party Collection/Use 1,209; Other 1,058; Third Party Sharing/Collection 945; User Choice/Control 358; International and Specific Audiences 301; Data Security 210; User Access, Edit and Deletion 149; Policy Change 119; Data Retention 78; Do Not Track 31.

Folds (seed 82, smallest category count in any fold is 6): 23 policies per fold, segments per fold 876, 661, 742, 818, 695. Do Not Track positives per fold 7, 6, 6, 6, 6.

Baselines (3,729 segments, 5 policy-grouped folds):

| Model | Micro F1 | Macro F1 | Macro F1 per fold |
|---|---|---|---|
| Logistic Regression | 0.775 | 0.765 | 0.765 ± 0.021 |
| Linear SVM | 0.778 | 0.756 | 0.754 ± 0.016 |

Per-category F1 (LR / SVM): First Party 0.813 / 0.818; Third Party 0.808 / 0.821; User Choice/Control 0.686 / 0.679; User Access 0.735 / 0.736; Data Retention 0.508 / 0.374; Data Security 0.766 / 0.760; Policy Change 0.791 / 0.881; Do Not Track 0.949 / 0.912; International 0.872 / 0.868; Other 0.721 / 0.714.

EC data report: 2,356 records (1,178 dark, 1,178 not dark). Categories: Scarcity 418, Social Proof 312, Urgency 210, Misdirection 195, Obstruction 27, Sneaking 12, Forced Action 4. `page_id` has 1,248 values (median 1 row), so it is a page identifier and not a website. 14 rows repeat exactly; 2,349 unique texts and 2,092 templates (numbers replaced); 28.9% of dark rows and 1.7% of non-dark rows are in a repeated template. Dark texts are longer (median 6 words against 3).

EC baselines (accuracy with 95% bootstrap interval, pages resampled):

| Setup | Logistic Regression | Linear SVM | Length, digits, capitals only |
|---|---|---|---|
| 1. Stratified 5-fold | 0.949 [0.939, 0.958] | 0.954 [0.945, 0.963] | 0.844 [0.823, 0.861] |
| 2. Grouped by page_id | 0.948 [0.939, 0.957] | 0.950 [0.941, 0.959] | 0.840 [0.819, 0.858] |
| 3. Grouped by template | 0.947 [0.938, 0.956] | 0.952 [0.943, 0.962] | 0.841 [0.819, 0.858] |
| 4. Duplicates removed | 0.950 [0.940, 0.959] | 0.954 [0.945, 0.962] | 0.843 [0.821, 0.861] |

The dataset README reports about 0.961 (Logistic Regression) and 0.954 (SVM). Logistic Regression minus SVM in setup 1: -0.005 [-0.013, +0.002], not distinguishable. Logistic Regression minus the surface baseline: +0.106 [+0.088, +0.125].

EC errors (Logistic Regression, setup 1): 94 of 1,178 dark patterns missed (8.0%), 27 false alarms. Missed by category: Scarcity 5 of 418, Social Proof 15 of 312, Urgency 19 of 210, Misdirection 41 of 195, Obstruction 4 of 27, Sneaking 6 of 12, Forced Action 4 of 4. False alarms include ordinary product text with cue words and a cookie-consent notice.

OPP-115 intervals (policies resampled): Logistic Regression micro F1 0.775 [0.760, 0.788], macro 0.765 [0.745, 0.783]; Linear SVM micro 0.778 [0.762, 0.793], macro 0.756 [0.735, 0.776]. LR minus SVM: macro +0.009 [-0.005, +0.025], micro -0.003 [-0.010, +0.004]. Per category, only two differ: Data Retention +0.131 [+0.041, +0.243] (LR better) and Policy Change -0.091 [-0.127, -0.058] (SVM better). Data Retention F1 is 0.508 [0.370, 0.637] for LR and 0.374 [0.250, 0.509] for SVM. Do Not Track is 0.949 [0.889, 1.000] for LR.

OPP-115 Data Retention errors (Logistic Regression): 47 of 78 missed, 13 false alarms. The missed segments also carry First Party Collection/Use (22), Third Party Sharing/Collection (9) and User Access, Edit and Deletion (7). The model predicted First Party Collection/Use for 29 of them, and 5 had no prediction. From the first 20 examples, retention is often a clause inside a longer segment about another practice, and some labels look ambiguous. All 47 still need to be read and grouped.

Evidence validator v1 on 1,000 gold quotes: real quote in its own segment 100.0% accepted (971 exact, 29 after cleaning); same quote in a different segment 0.1% accepted (1 of 1,000); first 60% of the quote 100.0%; 10% of words replaced 64.5%; 20% replaced 16.6%; 30% replaced 2.1%; 50% replaced 0.3%. The replacements are random words, not real model output.

Three-policy demonstration (06-10-2026, files in `Data\demo_policies`): Meta (effective 23 July 2026, 544 segments), Google Privacy Policy covering YouTube (effective 1 October 2026, 178 segments), X (effective 15 January 2026, 110 segments). No category: 17%, 15%, 8%. Two or more categories: 18%, 20%, 20%. First Party Collection/Use is about 48% to 50% of segments in each. Retention hits cluster in the deletion and retention sections (Meta 15, about 12 distinct because one block is pasted twice; Google 7; X 6). Policy change found in all three (Meta segment 384 at 0.80, Google segment 90 at 0.89, X segments 101 and 102 at 0.93 and 0.83). X's audience section scores 0.99 for International and Specific Audiences. Do Not Track found in none, and none of the texts mentions it. Weaknesses: clear retention statements with no category (X segments 78 and 80, Meta segment 373), international transfer text missed (Google segments 85 and 159), borderline probabilities of 0.5 to 0.6, two of three Data Security hits in X are statements of purpose, no category for AI training or other newer topics. Segment counts before and after the splitting fixes: X 29 to 110, Google 50 to 178, Meta 597 (first run), 596 (cleaning), 544 (current). Real pasted text had no blank lines (hard line breaks every 90 to 100 characters) for X and Google, which the old splitter cut every 1,200 characters. This is an illustration with one reader and no gold labels, not an evaluation.

## 8. Decisions

Final: join on file name stem; models use cleaned text and raw text is kept; category labels come from raw annotations.

Working choices (compare with the literature): label rule of at least 2 of 3 annotators; folds grouped by policy with seed 82; TF-IDF with Logistic Regression and Linear SVM as baselines.

Demo segmentation choices (working): a heading is a line of up to 80 characters without a sentence ending or a question of up to 90 characters; paragraphs are rebuilt from line lengths (a line shorter than 0.7 times the 85th percentile line length ends a paragraph, a bullet starts one); categories are shown at probability 0.5 or higher.

Also working choices: bootstrap intervals over policies (OPP-115) and pages (EC) with 1,000 samples and paired differences; binary detection as the main EC task because the rarest categories cannot be evaluated; the 85% word-match threshold for the validator (to be tuned on real model output).

Open:
- What to do with the 63 segments that have no agreed label (currently dropped from baselines).
- Whether Strong Baseline (Mousavi Nejad et al. 2020) and Wilson et al. used a different label rule or split. Check when reading, and report theirs as a second variant if different.
- How to treat the rare class Do Not Track (31 examples): report with confidence intervals and say it is unstable.
- Cross-check the errant span index lists in `documentation\errant_span_indexes\`.

## 9. Next steps, in order

1. Done: EC data report, baselines, bootstrap intervals, error export, validator v1 and its test, final model, command-line demo, 14 loader and splitter tests, demo on Meta, Google/YouTube and X, two findings reports.
2. Read all 47 missed Data Retention segments and group them (a clause inside another practice, an ambiguous label, a clear statement that was missed). Also read more of the EC misses and false alarms.
3. Still open: zero-shot LLM pilot on about 50 to 100 OPP-115 segments with JSON output (category plus quoted evidence sentence), and an evidence validator that checks the quote appears in the segment.
4. Done: command-line demo (`train_final_model.py`, `demo_policy.py`). Never use that model for evaluation. Optional: run it on an Indian service as well.
5. Optional EC follow-ups: a leave-one-category-out test (train on three dark-pattern categories, test on the fourth) and a number-aware tokenizer (the default tokenizer drops one-character tokens and timers become one odd token).
5b. Findings reports: main report updated 05-10-2026 and 06-10-2026; three-policy demo report (`Cyber_Clinic_Demo_Findings_Three_Policies`) written 06-10-2026; main report is now 19 pages.
5c. Housekeeping still to do: a clean-start re-run of the whole pipeline, the backup script, commit the latest splitter and test changes.
6. Review 1 slides from the report (about 10 slides: problem, gap, RQs and architecture, datasets, pipeline, agreement, class distribution, baselines, limitations, plan).
7. After Review 1: DPDP rule groups and self-created sets, FastAPI, browser extension.

## 10. Literature status

Reading list of 51 papers (27 deep, 18 skim, 5 later, 1 method reference) in `papers_final_list.xlsx`. Seven papers are marked as not yet obtained and are to be requested from the supervisor: Yada et al. (E-commerce dataset), AidUI, Strong Baseline for Privacy Policy Classification, Cejas et al., Privacy2Practice, the GPT-5 image-based dark-pattern prompt engineering paper, and the Indian dark patterns study (ICCCA 2025). Future Work papers are not downloaded. The literature review is planned for this week, with a literature matrix, a closest-work comparison and a one-page gap statement. Read Strong Baseline and Wilson first, because they settle the label rule and split.

Progress (06-10-2026): the plan is 20 papers before Review 1 (10 deep, 10 skim). The user has read 3 so far. Remaining reading is now the main gap before Review 1. The Literature Matrix (`Literature_Matrix.xlsx`) has sheets Matrix, Closest Work, Themes and Gap, and Legal Sources.

## 11. Known gotchas

- `python` may point to an interpreter without numpy. Use `python3.12`.
- Git warns that LF will be replaced by CRLF. This is harmless.
- Read all text files with `encoding="utf-8"`. The EC README shows mojibake, which is only a display problem.
- The EC TSV has CRLF line endings and 3 records with line breaks inside quoted text, so it has 2362 lines but 2356 records. Read it with normal quoting (not `QUOTE_NONE`), through `ec_loader.py`, which also joins the line breaks and checks that labels are 0 or 1.
- Category names must be copied from the data, not from papers.
- Text copied from some policy pages (X, Google) has a line break every 90 to 100 characters and no blank lines. `policy_splitter.clean_page_text` rebuilds the paragraphs. Without it the demo cuts every 1,200 characters and topics mix.
- Text pasted from Meta's page has page furniture (Return to top, Highlights, footnote markers, a table of contents) and can contain a repeated block. Check `meta.txt` for duplicates.
- Windows redirect of output (`>`) uses the older character set. `demo_policy.py` calls `sys.stdout.reconfigure(encoding="utf-8")`. Add the same line to any script that prints policy or dataset text to a file.

## 12. Review 1 checklist (status on 06-10-2026)

Technical
- [x] EC data report and EC baselines (four setups plus a length, digits and capitals baseline)
- [x] Saved predictions for both datasets, bootstrap intervals and paired comparisons
- [x] Error export for OPP-115 Data Retention and for EC
- [ ] Read all 47 missed Data Retention segments and group them (only the first 20 were read)
- [x] Evidence validator v1 (existence check) and its test on 1,000 gold quotes
- [ ] Evidence validator v2 (relevance to the predicted label)
- [x] Final model and command-line demo
- [x] Demo run on Meta, Google (YouTube) and X
- [ ] Optional: demo on an Indian service and on a small site
- [x] 14 automated checks (`test_pipeline.py`)
- [ ] LLM pilot on about 50 segments (blocked on the choice of an LLM; may be presented as the next step)
- [ ] Tune the validator threshold on real LLM quotes (needs the pilot)
- [ ] Optional: leave-one-category-out test and number-aware tokenizer on EC
- [ ] Commit the latest splitter, demo and test files, run the backup script, re-run the whole pipeline once from a clean start

Literature
- [ ] 20 papers (10 deep, 10 skim): 3 read so far
- [ ] Compare the label rule, consolidation and split of Strong Baseline and Wilson with this pipeline
- [ ] Fill the Literature Matrix rows (template ready)
- [ ] Closest Work table: at least 8 of 13 rows
- [ ] One-page gap statement
- [ ] Two slides: related work and the gap
- [ ] Obtain the 7 missing papers (4 of them are among the 20 to read) through the supervisor

Presentation
- [x] Main findings report (19 pages) and three-policy demo report (7 pages)
- [x] Notes files: this file, DATA_SOURCES.md, LOADER_PLAN.md, demo_policies README
- [ ] Check the Review 1 rubric and date (still unknown)
- [ ] Slides (about 10) and a talk track
- [ ] Screen recording of the demo as a backup
