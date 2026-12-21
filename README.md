# Student Achievement Level Classification

Predict whether a student's achievement level is **Low**, **Medium** or **High** from 20 features about study habits, school, family and personal life.

## Result

**Chosen model: Logistic Regression** (`C=100`, `class_weight=None`), with **97.17% test accuracy** and **0.970 test macro F1**.
It was chosen by the best cross-validation score, not by the test score.

| Model | CV macro F1 | Train macro F1 | Test accuracy | Test macro F1 | Best hyperparameters |
|---|---|---|---|---|---|
| Logistic Regression | 0.964 | 0.968 | 0.972 | 0.970 | C=100, class_weight=None |
| SVM (RBF) | 0.961 | 0.968 | 0.971 | 0.969 | C=100, gamma=0.001 |
| XGBoost | 0.911 | 0.970 | 0.908 | 0.902 | max_depth=2, learning_rate=0.3 |
| Random Forest | 0.812 | 1.000 | 0.842 | 0.823 | max_depth=None, n_estimators=300 |
| KNN | 0.755 | 0.809 | 0.774 | 0.739 | n_neighbors=15, weights=uniform |
| Decision Tree | 0.731 | 0.842 | 0.756 | 0.745 | max_depth=15, min_samples_leaf=10 |

## Data

| File | Rows | Use |
|---|---|---|
| `achievement_train_data.csv` | 5,613 | Cross-validation, tuning and training |
| `achievement_test_data.csv` | 991 | Final evaluation only |

- **Target:** `Achievement_Level`. About 53% Medium, 25% High and 22% Low in both files.
- **Missing values:** 225 cells in the training file and 31 in the test file, mostly in `Parental_Education_Level`, `Teacher_Quality` and `Distance_from_Home`.
- **Strongest correlations with the target:** `Attendance` (0.61) and `Hours_Studied` (0.45).

## How to run

Tested with Python 3.12.3. Keep the CSV files in the same folder as the notebooks.

```bash
pip install -r requirements.txt notebook
jupyter notebook
```

1. Run all cells in `Preprocessing.ipynb`.
2. Then run all cells in `Models.ipynb` (a few minutes).

## Method

1. **Cleaning:** remove duplicate training rows, mark out-of-range numbers as missing, tidy text values.
2. **Exploration:** class balance, missing values, feature distributions and correlation.
3. **Encoding:** ordered and two-value columns become numbers; `Commute_Mode` is one-hot encoded (23 features in total).
4. **Filling and scaling:** median for numeric columns, most common value for the others. Numbers are standardized for Logistic Regression, SVM and KNN.
5. **Tuning:** two hyperparameters per model, stratified 5-fold cross-validation, scored by macro F1.
6. **Evaluation:** accuracy, macro precision, recall, F1 and confusion matrices on the test file.

**Why macro F1?** It gives the three classes equal weight, although Medium is the largest.

## Data leakage and overfitting

- Fill values and scaling are learned from the training folds only.
- The test file is not used to choose models or hyperparameters.
- Logistic Regression and SVM have very close training and validation scores.
- Random Forest overfits clearly (1.000 training, 0.812 validation). Decision Tree also shows a clear gap.

## Limitations

- Only two hyperparameters were searched for each model, over a limited set of values.
- The chosen model made 28 errors on 991 test students. 26 are between neighbouring levels; 2 High students were predicted as Low.
- Correlation and model results show associations, not causes.

## Project files

| File or folder | Content |
|---|---|
| `1_Preprocessing.ipynb` | Cleaning, exploration, encoding |
| `2_Models.ipynb` | Tuning, testing, saving |
| `train_prepared.csv`, `test_prepared.csv` | Output of notebook 1 |
| `figures/` | Charts |
| `models/` | Saved models (`.joblib`) |
| `metrics/` | One `metrics.json` file per model and `results.csv` |
| `requirements.txt` | Library versions |

The saved models expect data that has already been encoded, filled and (where needed) scaled as in `Models.ipynb`.

