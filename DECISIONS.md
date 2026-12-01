# Decisions

## 2026-11-30: v1 audit and dedup split
- v1 accuracy is not trustworthy: most test rows were copies of training rows, all from the template generator. Seed_v1 rows did not leak (test_seed_v1_rows_in_train in results/audit_v1.json).
- Dedup uses exact match after strip(). Removing punctuation is normalization and belongs to the near-dup check.
- Same text with two labels raises an error, so labeling mistakes are fixed instead of hidden.
- Exact dedup is not enough: template variants that differ only by a number still leak. Next: split by template group.

## 2026-12-01: freeze test set v1
- The test set is 200 hand-reviewed complaints, separate from training data, instead of a random split of v1 data.
- Review column drop accepts only empty or "1". Any other value is an error, so a typo cannot silently keep or drop a test row.
- freeze_test.py reports every validation problem at once and writes nothing if any exist.
- The frozen CSV is UTF-8 without BOM and LF endings; .gitattributes stops git from converting it (autocrlf would break the hash).
- freeze_test.py refuses to overwrite an existing data/test/test_v1.csv.

## 2026-12-01: training data v2
- 6 seed_v1 rows changed category to follow the boundary table in docs/labeling_guide.md; see [data/raw/relabel_log_v1.csv](data/raw/relabel_log_v1.csv). Rows where the guide is not explicit kept their v1 category.
- Money owed under the contract but unpaid or underpaid is الأجور; a change to the contract terms is العقود. Added to the boundary table because v1 had near-identical texts under both categories.
- Generated rows have 30 عاجل / 40 متوسط / 30 عادي in every category, so category does not predict urgency.
- بيئة العمل has fewer training rows than the other categories (v1 had few). Kept as is; training will use class weights and report macro-F1 so the smaller class is not ignored.
- build_train.py checks the test set hash first and stops if it changed.
- Near copies of test rows are dropped using the same char_wb 3-5 TF-IDF as near_dup_check.py, fit once on train and test. The reported max cosine comes from that same fit, not a refit after removal.

## 2026-12-01: seed_v1 rename, spot-check, holiday-work rule
- Correction: the v1 rows earlier called hand-written are the seed set: 382 complaints generated with ChatGPT and Gemini during the internship, curated and labeled by me. Renamed to seed_v1 in file names, source values, code and results. data/review/train_spotcheck_v2.csv keeps its old source value because it is a review record.
- Code and JSON keys use "seed_v1", not "seed", so they are not confused with the random seed.
- Spot-check: 50 random train rows (sample seed 7) reviewed by hand; counts and agreement rate in results/train_spotcheck.json, written by scripts/spotcheck_summary.py. The agree column accepts only 0 or 1; any other value stops the script.
- Added a boundary row: work on a holiday or weekend is الأجور if compensation is asked as money, الإجازات if asked as a day off. The frozen test row t062 (asks for a day off, labeled الإجازات) already follows it.
- A second review relabeled one generated_v2 row under that rule; see [data/raw/relabel_log_v2.csv](data/raw/relabel_log_v2.csv). The spot-check had marked that row as agree, so the spot-check agreement rate overstates label accuracy.
- generated_v2.csv is edited in place and the log keeps the old label, as with seed_v1. test_raw_data.py applies the log to the generated counts (100 per category, 30/40/30 urgency) before checking them.