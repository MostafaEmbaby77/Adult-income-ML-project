# Adult Census Income - Machine Learning Project

Predict whether a person earns more than 50K per year (`income`) from census data,
with a Streamlit GUI that follows the mandatory workflow.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Put `adult.csv` next to `app.py` (or upload it from Step 1 inside the app).

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit GUI: one sidebar entry per workflow step |
| `ml_utils.py` | Cleaning, encoders, scaling, models, evaluation (no GUI code) |

## Workflow = project requirements

| # | Step in the GUI | What it does |
|---|---|---|
| 1 | Load the dataset | Reads the raw, uncleaned `adult.csv` |
| 2 | Initial visualization | Missing values, duplicates, target balance, histograms, box plots + outlier table, categorical plots, correlation |
| 3 | Preprocessing & cleaning | `?` to NaN, duplicates, missing-value strategy, drop `fnlwgt`, outliers (IQR / Z-score, cap or remove), log of capital columns |
| 4 | Visualization after cleaning | Same plots on the clean data + before/after comparison |
| 5 | Apply a ML model | Logistic Regression, Random Forest, KNN (one or several) |
| 6 | Evaluate & discuss | Accuracy, precision, recall, F1, ROC-AUC, confusion matrix, ROC curve, feature importance, written discussion |
| 7 | Predict | Enter a person and get the predicted income class |

## Design decisions (good points for the discussion)

* **Problems in the raw data:** missing values written as `?` in `workclass`, `occupation`,
  `native.country`; 24 duplicate rows; very skewed `capital.gain` / `capital.loss`; imbalanced target (about 76% / 24%).
* **No data leakage:** scaling and encoding live inside an sklearn `Pipeline` and are fitted on the training split only.
  (Mode/median imputation in Step 3 uses the whole dataset, a simplification.)
* **Encoding:** `education` -> OrdinalEncoder with explicit order (and `education.num` is not used because it duplicates it);
  nominal columns -> One-Hot; `native.country` (42 values) -> Binary encoding (or One-Hot, selectable);
  target -> LabelEncoder.
* **Outliers:** an outlier is not always an error. IQR flags every non-zero `capital.gain/loss` (the IQR is 0), so the
  default is a Z-score cap on `age` and `hours.per.week`, and `log(1+x)` for the capital columns.
* **Imbalance:** judge the models with recall / F1 for `>50K`, not accuracy alone. Try *class weight = balanced*.

## Author

- **Mostafa Embaby** — Computer Science (Machine Learning), Monufia National University  
  Email: `fawzymostafa646@gmail.com`