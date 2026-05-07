# ML Course Project — Final Summary

## What was fixed

| Issue | Fix |
|---|---|
| **Logistic Regression F1 = 0** | Added `class_weight='balanced'`. The original model predicted only the majority class (Stable) because `roc_auc`-based GridSearch with C=0.01 (high regularisation) learned the trivially safe all-Stable rule. Balanced weighting penalises Collapse misclassifications proportionally to their inverse frequency. |
| **SVM F1 = 0** | Same root cause as LR. Fixed with `class_weight='balanced'`. |
| **3 models instead of 8** | Restored kNN, Naive Bayes, LDA, QDA, SVM — all required imports added back. |
| **Confusion matrix layout** | Changed from `(1, 3)` (intermediate version) back to `(2, 4)` for all 8 models. |
| **Missing markdown structure** | Added a title markdown cell and a full analytical conclusions markdown cell. |
| **Print message inconsistency** | Updated to correctly say "all 8 models" in the split cell. |

## What was simplified / kept

- **Data_Pipeline.ipynb**: Unchanged. Already clean, reproducible, and well-commented. All 5 cells run end-to-end from fresh kernel.
- **Preprocessing pipeline**: Unchanged. `SimpleImputer(median) → StandardScaler → Classifier` for all models. Fitted on `X_train` only — no data leakage.
- **Train/test split**: Unchanged. Single stratified split (`random_state=42`, `test_size=0.2`), shared by all 8 models.
- **Feature engineering**: Unchanged. All 4 tactical features preserved as-is.

## Course requirements checklist

### Data / Preprocessing
- [x] One clean and reproducible preprocessing workflow (sklearn Pipeline)
- [x] Missing values handled (SimpleImputer median, fitted on train only)
- [x] Same preprocessing logic for all models (identical Pipeline steps)
- [x] One consistent train/test split for all models (`random_state=42`, stratified)
- [x] Feature scaling applied (StandardScaler — required for kNN/LR/SVM; harmless for others)

### Models
- [x] k-Nearest Neighbors
- [x] Naive Bayes (GaussianNB)
- [x] Logistic Regression
- [x] Linear Discriminant Analysis
- [x] Quadratic Discriminant Analysis
- [x] Decision Tree
- [x] Support Vector Machine (soft margin, `class_weight='balanced'`)
- [x] Random Forest

### Hyperparameter Tuning (5-fold GridSearchCV, `scoring='roc_auc'`)
- [x] kNN → `n_neighbors` ∈ {3, 5, 7, 9}
- [x] Naive Bayes → `var_smoothing` ∈ {1e-10, 1e-9, 1e-8, 1e-7}
- [x] Logistic Regression → `C` ∈ {0.01, 0.1, 1, 10}
- [x] LDA → `solver` ∈ {svd, lsqr}
- [x] QDA → `reg_param` ∈ {0.0, 0.1, 0.3, 0.5}
- [x] Decision Tree → `max_depth` ∈ {2, 3, 4, 5}
- [x] SVM → `C` ∈ {0.1, 1, 10} × `kernel` ∈ {linear, rbf}
- [x] Random Forest → `n_estimators` ∈ {50, 100, 200} × `max_depth` ∈ {3, 5, None}

### Evaluation
- [x] Accuracy, Precision, Recall, F1 computed for every model
- [x] Confusion matrix for every model

### ROC / AUC
- [x] Binary classification — ROC curve plotted for all 8 models on one figure
- [x] ROC-AUC computed for all 8 models
- [x] All models support `predict_proba` (SVM uses Platt scaling via `probability=True`)

### Results
- [x] Clean comparison dataframe (`results_df`) — one row per model
- [x] Sorted by F1-score (primary), Accuracy (secondary)
- [x] Confusion matrices for every model (2×4 grid)
- [x] Combined ROC plot (all 8 curves + random baseline)

### Analysis (markdown cell in Notebook 2)
- [x] Best-performing model identified and explained
- [x] Worst-performing model identified and explained
- [x] Hyperparameter sensitivity table for all 8 models
- [x] Signs of overfitting / underfitting discussed
- [x] Short interpretation of dataset behaviour

### Notebook Structure
- [x] `Data_Pipeline.ipynb`: loads data → cleans → feature engineering → defines target → exports CSV
- [x] `ML_models.ipynb`: loads CSV → splits → pipeline → trains → tunes → evaluates → plots → comparison table → analytical conclusions

### Code Quality
- [x] No duplicated code (single training loop for all models)
- [x] No broken imports
- [x] Warnings suppressed globally (`warnings.filterwarnings('ignore')`)
- [x] Runs top-to-bottom from a fresh kernel (no hidden state dependencies)
- [x] No data leakage (imputer fitted only on `X_train`)
- [x] Metrics computed correctly (`zero_division=0` for precision/recall/f1)

## Substantial changes and why

**`class_weight='balanced'` added to LR, DT, SVM, RF.**  
Without it, LR and SVM predicted only the majority class on every test sample (F1=0), which is technically valid behaviour for `roc_auc`-optimised GridSearch on imbalanced data, but meaningless as a classifier in practice. The change is the standard sklearn solution for binary imbalance and does not alter the model architecture or feature set.
