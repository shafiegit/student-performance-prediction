# Source and license

Cortez, P. (2008). [Student Performance](https://doi.org/10.24432/C5TG7T) [Dataset]. UCI Machine Learning Repository. [Source record](https://archive.ics.uci.edu/dataset/320/student+performance) · [Original archive](https://archive.ics.uci.edu/static/public/320/student+performance.zip) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The archive contains a nested student.zip. The pipeline verifies the original student-por.csv with SHA-256 a7594a11d7771c0efe1a740824e0e833da9c4cad07c39a9766a874575563fb3f. This is the Portuguese-language course, one of two subjects drawn from school records and surveys at two Portuguese secondary schools. The two courses can share students, so this project uses one.

course.csv is a derived dataset distributed under the same CC BY 4.0 terms. No endorsement is implied. Changes include projecting to five fields, renaming columns, converting grades from 0–20 to 0–100 and applying the checks in src/data.py. The original archive stays local.

| Original | Derived | Interpretation |
|---|---|---|
| studytime | study_band | Weekly hours in four bands. For new entries we use [0,2), [2,5), [5,10] and (10,∞). Exact daily hours were never recorded. |
| absences | absences | School absence count. UCI documents 0–93. The course contains 0–32. No scheduled total is supplied. |
| G1 | period_1 | First period grade × 5 |
| G2 | period_2 | Second period grade × 5 |
| G3 | final_grade | Third-period final course grade × 5. This is the agreed proxy for an exam score. |

No school identifiers, family details or demographic fields appear in the derived file. Invalid values are marked missing, missing labels are excluded, and missing predictors are imputed within each training fold. Full-row deduplication precedes projection. Matching grades alone do not establish student identity.
