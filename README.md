# Student Achievement Level Classification

Predict whether a student's achievement level is **Low**, **Medium** or **High** from 20 features about study habits, school, family and personal life.

## Result

**Chosen model: Logistic Regression** (`C=100`, `class_weight=None`), with **97.07% test accuracy** and **0.969 test macro F1**.
It was chosen by the best cross-validation score, not by the test score.

| Model | CV macro F1 | Train macro F1 | Test accuracy | Test macro F1 | Best hyperparameters |
|---|---|---|---|---|---|
| Logistic Regression | 0.964 | 0.968 | 0.971 | 0.969 | C=100, class_weight=None |
| SVM (RBF) | 0.962 | 0.968 | 0.972 | 0.970 | C=100, gamma=0.001 |
| XGBoost | 0.914 | 0.970 | 0.914 | 0.908 | max_depth=2, learning_rate=0.3 |
| Random Forest | 0.825 | 1.000 | 0.834 | 0.816 | max_depth=16, n_estimators=300 |
| KNN | 0.774 | 0.830 | 0.813 | 0.789 | n_neighbors=15, weights=uniform |
| Decision Tree | 0.732 | 0.841 | 0.763 | 0.753 | max_depth=15, min_samples_leaf=10 |

SVM scores slightly higher on the test file (0.970 vs 0.969 macro F1), but the choice is made on the CV score, where Logistic Regression is best.

## Team

Built by **The Outliers** as a university AI project:

- Abdulrahman Sorour
- Amr Bahaa
- Yassin Amr
- Basma Mostafa
- Adam Ramy
- Reda Ahmed

GitHub contributors: [nejar-mahmoud](https://github.com/nejar-mahmoud), [Adarot450](https://github.com/Adarot450), [YassinAmr7](https://github.com/YassinAmr7), [abdosorour7](https://github.com/abdosorour7)

## Data

| File | Rows | Use |
|---|---|---|
| `achievement_train_data.csv` | 5,613 | Cross-validation, tuning and training |
| `achievement_test_data.csv` | 991 | Final evaluation only |

- **Target:** `Achievement_Level`. About 53% Medium, 25% High and 22% Low in both files.
- **Missing values:** 225 cells in the training file and 31 in the test file, mostly in `Parental_Education_Level`, `Teacher_Quality` and `Distance_from_Home`.
- **Invalid values:** one training row has `Attendance = -91` (valid range 0 to 100). It is treated as missing.
- **Strongest correlations with the target:** `Attendance` (0.61) and `Hours_Studied` (0.45).

## How to run

Tested with Python 3.14.0. Keep the CSV files in the same folder as the notebooks.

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
5. **Feature selection:** a filter method keeps the features whose absolute correlation with the target is at least a threshold. Thresholds from 0 to 0.15 were compared with cross-validation (Logistic Regression). The best, 0.02, keeps 20 features and drops `Sleep_Hours`, `Gender` and `Commute_Bicycle`. This threshold is used for all models.
6. **Tuning:** two hyperparameters per model, stratified 5-fold cross-validation, scored by macro F1.
7. **Evaluation:** accuracy, macro precision, recall, F1 and confusion matrices on the test file.

**Why macro F1?** It gives the three classes equal weight, although Medium is the largest.

## Overfitting

- Logistic Regression and SVM have very close training and validation scores.
- Random Forest overfits clearly (1.000 training, 0.825 validation). Decision Tree also shows a clear gap.

## Limitations

- Only two hyperparameters were searched for each model, over a limited set of values.
- The chosen model made 29 errors on 991 test students. 27 are between neighbouring levels; 2 High students were predicted as Low.
- Correlation and model results show associations, not causes.

## Project files

| File or folder | Content |
|---|---|
| `Preprocessing.ipynb` | Cleaning, exploration, encoding |
| `Models.ipynb` | Feature selection, tuning, testing, saving |
| `train_prepared.csv`, `test_prepared.csv` | Output of notebook 1 |
| `figures/` | Charts |
| `models/` | Saved models (`.joblib`) |
| `metrics/` | One `metrics.json` file per model and `results.csv` |
| `Student_Achievement_Project_Report.pdf` | Project report |
| `requirements.txt` | Library versions |

The saved models expect data that has already been encoded, filled, (where needed) scaled and reduced to the 20 selected features as in `Models.ipynb`. `models/preprocessing.joblib` holds the fill values, the scaler and the feature list.

