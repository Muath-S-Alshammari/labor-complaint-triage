# Decisions

## 2026-11-30: v1 audit and dedup split
- v1 accuracy is not trustworthy: most test rows were copies of training rows, all from the template generator. Hand-written rows did not leak. See results/audit_v1.json.
- Dedup uses exact match after strip(). Removing punctuation is normalization and belongs to the near-dup check.
- Same text with two labels raises an error, so labeling mistakes are fixed instead of hidden.
- Exact dedup is not enough: template variants that differ only by a number still leak. Next: split by template group.

## 2026-12-01: freeze test set v1
- The test set is 200 hand-reviewed complaints, separate from training data, instead of a random split of v1 data.
- Review column drop accepts only empty or "1". Any other value is an error, so a typo cannot silently keep or drop a test row.
- freeze_test.py reports every validation problem at once and writes nothing if any exist.
- The frozen CSV is UTF-8 without BOM and LF endings; .gitattributes stops git from converting it (autocrlf would break the hash).
- freeze_test.py refuses to overwrite an existing data/test/test_v1.csv.