# Data

`breast-cancer-wisconsin.csv` is the **Breast Cancer Wisconsin (Original)** dataset.

- **Creator:** William H. Wolberg, University of Wisconsin Hospitals, Madison.
- **Source:** UCI Machine Learning Repository, id 15, https://doi.org/10.24432/C5HP4Z.
- **Licence:** CC BY 4.0, as listed by UCI. The repository's MIT licence covers the code, not this file.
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
Part 3 ([`README3.md`](../README3.md)) tests what that does to the outlier measure.
