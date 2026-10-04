# CODE_CONTEXT.md

Handoff file for the Cyber Clinic implementation. Written 04-10-2026.
Use it to restart work in a new chat: upload this file together with the five `.py` files from `D:\Cyber Clinic\Code`, and say "continue from CODE_CONTEXT.md".

Related files: `DATA_SOURCES.md` (provenance), `LOADER_PLAN.md` (design and decisions), `Cyber_Clinic_Review1_Findings.docx` / `.pdf` (findings report).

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

EC file: `dataset\dataset.tsv`, tab-separated, header `page_id, text, label, Pattern Category`, 2362 lines including header, label 1 = dark pattern.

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
| `inspect_ec.py` | Data report for the EC dataset: row count vs lines, label and category counts, page_ids, duplicates, text length per class, common words, examples. **Written and tested on fake data, not yet run on the real file.** | `python3.12 inspect_ec.py` |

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

## 8. Decisions

Final: join on file name stem; models use cleaned text and raw text is kept; category labels come from raw annotations.

Working choices (compare with the literature): label rule of at least 2 of 3 annotators; folds grouped by policy with seed 82; TF-IDF with Logistic Regression and Linear SVM as baselines.

Open:
- What to do with the 63 segments that have no agreed label (currently dropped from baselines).
- Whether Strong Baseline (Mousavi Nejad et al. 2020) and Wilson et al. used a different label rule or split. Check when reading, and report theirs as a second variant if different.
- How to treat the rare class Do Not Track (31 examples): report with confidence intervals and say it is unstable.
- Cross-check the errant span index lists in `documentation\errant_span_indexes\`.

## 9. Next steps, in order

1. Run `python3.12 inspect_ec.py` and paste the output. Then write the EC baseline: plain 5-fold (comparable with the authors, who report about 0.96 accuracy for Logistic Regression and 0.975 for RoBERTa-large) and a split grouped by `page_id`. Check whether the two classes differ in length or wording, which could inflate accuracy.
2. Bootstrap confidence intervals over policies and a significance test (Dror et al. 2018).
3. If time allows: zero-shot LLM pilot on about 50 to 100 OPP-115 segments with JSON output (category plus quoted evidence sentence), and an evidence validator that checks the quote appears in the segment.
4. A small demo (command line or Streamlit) on a pasted policy.
5. Update the findings report with the EC results.
6. Review 1 slides from the report (about 10 slides: problem, gap, RQs and architecture, datasets, pipeline, agreement, class distribution, baselines, limitations, plan).
7. After Review 1: DPDP rule groups and self-created sets, FastAPI, browser extension.

## 10. Literature status

Reading list of 51 papers (27 deep, 18 skim, 5 later, 1 method reference) in `papers_final_list.xlsx`. Seven papers are marked as not yet obtained and are to be requested from the supervisor: Yada et al. (E-commerce dataset), AidUI, Strong Baseline for Privacy Policy Classification, Cejas et al., Privacy2Practice, the GPT-5 image-based dark-pattern prompt engineering paper, and the Indian dark patterns study (ICCCA 2025). Future Work papers are not downloaded. The literature review is planned for this week, with a literature matrix, a closest-work comparison and a one-page gap statement. Read Strong Baseline and Wilson first, because they settle the label rule and split.

## 11. Known gotchas

- `python` may point to an interpreter without numpy. Use `python3.12`.
- Git warns that LF will be replaced by CRLF. This is harmless.
- Read all text files with `encoding="utf-8"`. The EC README shows mojibake, which is only a display problem.
- For the EC TSV, read with quoting disabled (`quoting=csv.QUOTE_NONE`) because texts may contain quote characters.
- Category names must be copied from the data, not from papers.
