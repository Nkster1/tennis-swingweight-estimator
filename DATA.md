# Data

The analysis uses a table of 1,379 racquets, collected from a public online racquet database.

The table is not included in this repository. The database's terms of use restrict copying and automated collection of its content, and we do not have permission to redistribute the data. The MIT license in this repository covers the code, the analysis and the equation. It does not cover the data.

## Format the notebook expects

`notebooks/supervised_swingweight_prediction.ipynb` reads `data/racquet_data_refresh.csv`, with one row per racquet and these columns:

| Column | Meaning | Unit |
|---|---|---|
| `mfg` | brand | text |
| `headsize` | head size | sq in |
| `length` | length | in |
| `weight` | weight | g |
| `balance` | balance point from the butt end | cm |
| `swingweight` | swingweight (the target) | kg·cm² |

The notebook keeps the brands with at least 40 rows. With a different or smaller table the numbers in the README will differ.
