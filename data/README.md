# Data

Eight small classification datasets, all originally distributed by the UCI Machine Learning Repository.
Files have no header; the class label is the last column. [`datasets.py`](../datasets.py) loads them and
checks their size.

| File | Rows × features | Classes | Obtained from |
|---|---|---|---|
| `breast-cancer-wisconsin.csv` | 699 × 9 | 2 | GitHub `jbrownlee/Datasets`; details below |
| `diabetes.csv` (Pima Indians) | 768 × 8 | 2 | GitHub `jbrownlee/Datasets` |
| `ecoli.csv` | 336 × 7 | 8 | GitHub `jbrownlee/Datasets` |
| `glass.csv` | 214 × 9 | 6 | CRAN `mlbench` 2.1-11 |
| `ionosphere.csv` | 351 × 34 | 2 | CRAN `mlbench` 2.1-11 |
| `sonar.csv` | 208 × 60 | 2 | CRAN `mlbench` 2.1-11 |
| `vehicle.csv` (Statlog) | 846 × 18 | 4 | CRAN `mlbench` 2.1-11 |
| `vowel.csv` (Deterding) | 990 × 10 | 11 | CRAN `ElemStatLearn`, train and test sets joined |

The CRAN files were converted from R format to CSV with values unchanged. `mlbench`'s own Vowel data is not
used: its first column is a speaker number and one of the ten features is missing.

**Licences.** The MIT licence covers this repository's code, not these files. UCI publishes most of its
datasets under CC BY 4.0. UCI's site could not be reached while these files were collected, so check each
dataset's page before redistributing it. The Pima diabetes data in particular is no longer hosted by UCI.

## Breast Cancer Wisconsin (Original)

`breast-cancer-wisconsin.csv` is the **Breast Cancer Wisconsin (Original)** dataset.

- **Creator:** William H. Wolberg, University of Wisconsin Hospitals, Madison.
- **Source:** UCI Machine Learning Repository, id 15, https://doi.org/10.24432/C5HP4Z.
- **Obtained from:** https://raw.githubusercontent.com/jbrownlee/Datasets/master/breast-cancer-wisconsin.csv,
  a mirror of the UCI file with the sample-ID column removed. It is stored here unmodified.
- **SHA-256:** `9c9dc50e62dbcece16e5707bdec7514f87230d0aa35798b9aaffbc77cf736f1f`

There are 699 rows and no header. Missing values are written `?` (16, all in column 6).

| Column | Meaning | Values |
|---|---|---|
| 1 | Clump thickness | 1–10 |
| 2 | Uniformity of cell size | 1–10 |
| 3 | Uniformity of cell shape | 1–10 |
| 4 | Marginal adhesion | 1–10 |
| 5 | Single epithelial cell size | 1–10 |
| 6 | Bare nuclei | 1–10 or `?` |
| 7 | Bland chromatin | 1–10 |
| 8 | Normal nucleoli | 1–10 |
| 9 | Mitoses | 1–10 |
| 10 | Class | 2 = benign (458), 4 = malignant (241) |

`random_forest.load_wbc()` drops the 16 incomplete rows (683 remain: 444 benign, 239 malignant)
and recodes the class as 0 = benign, 1 = malignant.

**Repeated rows.** Only 449 of the 683 complete rows are distinct. 61.7% of benign rows have at
least one identical twin, against 2.5% of malignant rows; one benign profile occurs 27 times.
The pilot ([`README3_WBC_PILOT.md`](../README3_WBC_PILOT.md)) tests what that does to the outlier measure.
