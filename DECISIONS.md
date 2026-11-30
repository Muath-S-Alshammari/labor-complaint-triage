# Decisions

## 2026-11-30: v1 audit and dedup split
- v1 accuracy is not trustworthy: most test rows were copies of training rows, all from the template generator. Hand-written rows did not leak. See results/audit_v1.json.
- Dedup uses exact match after strip(). Removing punctuation is normalization and belongs to the near-dup check.
- Same text with two labels raises an error, so labeling mistakes are fixed instead of hidden.
- Exact dedup is not enough: template variants that differ only by a number still leak. Next: split by template group.