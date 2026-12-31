# CodeAlpha · Disease Prediction System

[**Open the live Streamlit app**](https://kunalraj-codealpha-disease-prediction.streamlit.app/)

This internship project explores three separate binary classification tasks. The
goal is to estimate how likely a record is to have the positive label in its
source dataset. Each task uses different inputs and has its own target.

**Educational use only. This project cannot provide a medical diagnosis.**
Use fictional examples only. Do not enter real patient information or use these
scores for medical decisions.

[Test results](#final-test-results) · [Confusion matrices and ROC curves](reports/evaluation/confusion_roc.png) · [Feature importance](reports/evaluation/importance.png) · [Training comparison](reports/modeling/comparison.png)

## Quick start

All five phases are complete. With the included calibrated models, the app
works without raw datasets, UCI downloads or retraining. From the project
folder in Windows PowerShell, use Python 3.14 and run the following commands.
Skip the first two lines if the project environment is already set up.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8502
```

Open [the local app](http://127.0.0.1:8502). Keep the terminal open and use
Ctrl+C there to stop a foreground run. If the app is already running, open the
link directly. Choose another free port if necessary and update the link to match.
See [Phase 5](#phase-5--streamlit-app) for deployment and testing.

## Phase 1 · Exploratory data analysis

EDA, preprocessing, model selection and final evaluation are complete for all
three UCI datasets. The first run reserved the test rows before exploratory
analysis. Phase 4 opened these partitions only after saving all three calibrated
models and thresholds. The Streamlit app runs locally and on Community Cloud.

| UCI source | Class 0 | Class 1 |
| --- | --- | --- |
| [Heart Disease, 45](https://archive.ics.uci.edu/dataset/45/heart+disease) | `num` equals 0 | `num` equals 1, 2, 3 or 4 |
| [Early Stage Diabetes Risk Prediction, 529](https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction+dataset) | Negative | Positive |
| [Breast Cancer Wisconsin Diagnostic, 17](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) | B, benign | M, malignant |

The [ucimlrepo package](https://github.com/uci-ml-repo/ucimlrepo) supplies the
processed feature and target tables. Only UCI feature columns are used as inputs.
The breast sample identifier is excluded.

### Run in Windows PowerShell

Open the project folder in a terminal. If the local `.venv` already has the
requirements installed, skip the setup block. This project was tested with Python 3.14.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the analysis. The first run requires internet access to UCI.

```powershell
.\.venv\Scripts\python.exe -m src.eda
Get-Content -Encoding UTF8 .\reports\eda\summary.txt
```

The second command redisplays the summary. If the download fails, check the
connection and rerun the first command. Completed splits will be reused.

For an optional interactive view, open [01_eda.ipynb](notebooks/01_eda.ipynb)
in Jupyter with the project environment as its kernel. If needed, install
JupyterLab with `.\.venv\Scripts\python.exe -m pip install jupyterlab` and launch
it with `.\.venv\Scripts\python.exe -m jupyterlab`. Both entry points use the
same Python functions.

### Files and approach

- [src/datasets.py](src/datasets.py) validates labels and treats blank cells and
  question marks as missing. An unexpected target stops the run because silently
  assigning it to the negative class would change the task.
- `data/<dataset>/` contains `train.csv`, `test.csv` and `audit.json`. Exact
  duplicates are rows matching on all features and the binary label. Only the
  first copy is kept. A stratified 80/20 split with seed 42 keeps the class
  proportions similar. Keep these files unchanged throughout the project.
- [src/eda.py](src/eda.py) writes `reports/eda/summary.txt` and one report
  folder per dataset. The summary includes source, duplicate and split counts.
  All profiles, correlations, outlier flags and class frequencies use training
  rows only. No imputation, scaling or model fitting happens here.
- `models/` holds the selected pipelines. `app/` contains the form definitions,
  input checks and styles. The repository includes the trained models,
  calibrated bundles and aggregate reports. Raw training and test files,
  local environments and secrets are excluded.

| File in each report folder | What to look for |
| --- | --- |
| `columns.csv` | Storage types, analysis roles, unique values and missing counts and percentages |
| `balance.csv`, `balance.png` | Counts and percentages of both classes |
| `outliers.csv` | Summary statistics, lower and upper fences, and flag counts per measurement |
| `outliers_by_class.csv` | Records with at least one IQR flag, counted once per record and grouped by label |
| `correlations.csv`, `correlations.png` | Pairwise Pearson correlations including the binary target |

An outlier flag means a measurement falls more than 1.5 interquartile ranges
below the first quartile or above the third. Extreme observations are retained.
Numeric category codes and the small discrete vessel count in the heart data
are analyzed as categories. Diabetes age is a measurement and its questionnaire
responses are categories. The breast features are measurements.

For correlations only, categories become temporary membership indicators.
For a binary variable, the indicator name identifies the value coded as one.
Missing observations are excluded pair by pair. Constant columns have undefined
correlations. The summary counts highly correlated measurement pairs at
|r| ≥ 0.90 for review. No columns are dropped based on these correlations.

### Findings from the UCI run

The first four counts in each row describe intake and splitting. All other
findings use the training partition only. A positive label denotes disease
presence for heart disease and diabetes, and malignancy for breast cancer.

| Dataset | Source rows | Duplicates removed | Train | Reserved test | Positive in train | Missing training cells |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Heart disease | 303 | 0 | 242 | 61 | 111 (45.9%) | 2 |
| Diabetes | 520 | 269 | 200 | 51 | 138 (69.0%) | 0 |
| Breast cancer | 569 | 0 | 455 | 114 | 170 (37.4%) | 0 |

No training partition contained identical feature profiles with conflicting
binary labels. The correlations below are Pearson coefficients with the binary
target. A positive sign indicates that higher values or the indicated category
occur more often with class 1. These are individual associations. A trained
model may weigh the features differently when it considers them together.

#### Heart disease

- The classes were fairly balanced, with 131 negative and 111 positive records.
  All 13 features were stored as numbers, but eight represent categories or
  discrete codes. The strongest associations were `thal=3` (−0.547), `thal=7`
  (+0.522) and chest pain type `cp=4` (+0.487). Treating those codes as points
  on a continuous scale would impose a numerical ordering on the categories.
- Two different rows had missing values, one in `ca` and one in `thal`.
  Both are categorical in this analysis. Phase 2 learns their replacement
  values separately inside each training fold.
- Fifteen rows had an extreme measurement. Resting blood pressure had six
  flags and cholesterol had five. No measurement pair reached an absolute
  correlation of 0.90.

#### Early stage diabetes

- Removing 269 repeated rows (51.7% of the source) left 251 distinct labeled
  profiles. Two people can give the same questionnaire answers. These repeats
  do not establish that the same people were recorded multiple times. The
  resulting analysis gives each distinct labeled profile equal weight.
- The 15 categorical features and age had no missing training values. Age 90
  was the only IQR flag. The strongest positive associations were reported
  polyuria (+0.625), polydipsia (+0.605) and sudden weight loss (+0.417).
- With 138 positives and 62 negatives, predicting positive for every training
  record would yield 69% accuracy and 100% recall while misclassifying all 62
  negatives. This illustrates why we will examine precision and false positives
  alongside recall when selecting a threshold.

#### Breast cancer

- The 30 measurements had no missing training values. The strongest
  associations with malignancy were `concave_points3` (+0.786), `perimeter3`
  (+0.783) and `radius3` (+0.778).
- Twenty-one pairs of measurements had absolute correlations of at least 0.90.
  For example, `radius1` and `perimeter1` correlated at +0.998. They carry
  overlapping information, so importance can be shared between them.
- **Automatic outlier removal would discard 89 of 170 malignant records
  (52.4%) and 46 of 285 benign records (16.1%).** Across 30 measurements,
  135 rows had at least one flag. Dropping these rows would disproportionately
  remove the positive examples we want the model to recognize. All flagged
  observations were retained in every dataset.

## Phase 2 · Preprocessing

Run the checks from the project folder using the same environment as Phase 1.

```powershell
.\.venv\Scripts\python.exe -m src.check_preprocessing
```

[The pipeline builder](src/preprocessing.py) returns an unfitted scikit-learn
`ColumnTransformer`. It sends measurements and categorical features through
separate `Pipeline` objects and combines their outputs into a named DataFrame.
[The verification script](src/check_preprocessing.py) removes `target` before
building the transformer. It uses the labels only to stratify the folds and
check that each class has enough examples.

### How the transformations work

| Step | Decision and reasoning |
| --- | --- |
| Numerical imputation | Fill missing measurements with the fitting fold's median. A few extreme observations have less influence on the median than on the mean. |
| Categorical imputation | Fill missing responses and codes with the most frequent observed category in the fitting fold. This keeps the replacement within the available choices. |
| One-hot encoding | Give each observed category its own 0/1 column. Codes such as chest pain type carry no assumed numerical distance. All known levels have a column, so an unseen value can use all zeros for that feature. |
| Scaled variant | Use `StandardScaler` on measurements after imputation for Logistic Regression and SVM. Comparable units help prevent large numerical ranges from dominating regularization or distances. Keep indicators at 0/1. |
| Unscaled variant | Keep measurements in their original units for Random Forest and XGBoost. Tree splits depend on the ordering of values, which standardization preserves. |
| Row retention | Keep all training rows, including IQR flags. The EDA showed that dropping extreme measurements would remove over half of the malignant examples. No oversampling was applied. |

### Preventing leakage

Each of five stratified folds uses four parts for fitting and one for validation.
Shuffling uses seed 42, and both variants use identical partitions. For each fold,
the script creates a new transformer, calls `fit_transform` on the fitting rows
and calls only `transform` on the validation rows. The reserved test rows stay
outside these checks.

The script verifies row order, column consistency within each fold and finite
output values. It also checks the learned medians, modes and category levels
against the fitting rows and independently calculates expected numerical
validation values. Each training record appears once in validation per variant.

### Verified results on the saved training splits

All 30 runs passed (3 datasets × 2 variants × 5 folds). Both variants had the
same dimensions. Counts below are per variant across the five validation folds.

| Dataset | Rows validated | Measurements | Categorical inputs | Output columns per fold | Missing inputs | Unseen values | Missing or infinite outputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Heart disease | 242 | 5 | 8 | 27–28 | 2 | 1 | 0 |
| Diabetes | 200 | 1 | 15 | 31 | 0 | 0 | 0 |
| Breast cancer | 455 | 30 | 0 | 30 | 0 | 0 | 0 |

- **Heart disease.** In fold 3, the fitting rows contained only `restecg`
  codes 0 and 2. A validation record had code 1. The encoder returned zeros
  for both ECG indicators, giving the fold 27 columns instead of 28. This
  preserves a consistent schema within the fold. In fold 5, the fitting
  modes supplied `ca=0` and `thal=3` for the two missing entries.
- **Diabetes.** Fifteen two-level inputs produced 30 indicators. Adding age
  gave 31 columns. Only age was standardized in the scaled variant.
- **Breast cancer.** All 30 measurements passed through the numerical branch.
  The pipeline retained the correlated measurements identified in Phase 1.

The script writes `reports/preprocessing/summary.csv` and
`reports/preprocessing/folds.csv`. These reports contain counts only.
The numerical imputers were also tested with synthetic missing values because
the observed training measurements were complete.

## Phase 3 · Training and model selection

### Reproduce the search

Run these commands from the project folder. The install step adds XGBoost and
pins joblib in the same environment. Training reuses the saved splits and
replaces the Phase 3 reports and fitted pipelines.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.plot_cv
```

[Training code](src/train.py) uses one scikit-learn `Pipeline` with preprocessing
followed by the classifier. `GridSearchCV` receives the raw training features,
so each fit learns its own imputation, encoding and scaling. All four classifiers
use the same five stratified folds within a disease, shuffled with seed 42.
Each candidate therefore faces the same validation records as its competitors.

### Search design

ROC-AUC measures how well the scores rank positive records above negative ones
across thresholds. We selected the highest unrounded mean across the five folds
for each model family, then the highest of those four means for each disease.
The grid covers 46 settings per disease, giving 138 candidates and 690 fold
fits across the project, followed by three full-training refits.

| Classifier | Search grid | Settings | Reason for tuning |
| --- | --- | ---: | --- |
| Logistic Regression | `C` = 0.001, 0.01, 0.1, 1, 10, 100 | 6 | Smaller C increases regularization and shrinks coefficients. |
| RBF SVM | `C` = 0.1, 1, 10, 100 and `gamma` = scale, 0.01, 0.1 | 12 | C changes the penalty for classification errors. Gamma controls how locally each training example influences the boundary. |
| Random Forest | 200 trees, `max_depth` = 5 or unlimited, `min_samples_leaf` = 1, 3, 6 and `max_features` = sqrt or 0.7 | 12 | Depth and minimum leaf size limit complexity. Feature sampling changes the variety among trees. |
| XGBoost | `n_estimators` = 75, 200, `learning_rate` = 0.05, 0.15, `max_depth` = 2, 4 and `min_child_weight` = 1, 4 | 16 | Learning rate and tree count jointly control boosting. Depth and child weight constrain splits on these small samples. |

### Five-fold training ROC-AUC

Each cell shows the mean ± population standard deviation across five validation
folds at that family's best setting. Bold marks the selected model. The spread
describes variation between folds and is not a confidence interval.

| Dataset | Logistic Regression | RBF SVM | Random Forest | XGBoost |
| --- | ---: | ---: | ---: | ---: |
| Heart disease | **0.9025 ± 0.0144** | 0.8968 ± 0.0184 | 0.8999 ± 0.0338 | 0.8925 ± 0.0218 |
| Diabetes | 0.9726 ± 0.0113 | **0.9829 ± 0.0112** | 0.9757 ± 0.0113 | 0.9762 ± 0.0108 |
| Breast cancer | **0.9958 ± 0.0047** | 0.9954 ± 0.0053 | 0.9889 ± 0.0067 | 0.9941 ± 0.0041 |

- **Heart disease.** Logistic Regression (`C=1`) led Random Forest by 0.00263
  and had less fold-to-fold variation. Random Forest earned the highest single
  fold score, but Logistic Regression led on three of the five folds.
- **Diabetes.** The RBF SVM (`C=10`, `gamma=0.1`) led XGBoost by 0.00674.
  Each validation fold has only 40 records after deduplication. Generalization
  to other questionnaires or populations remains uncertain.
- **Breast cancer.** Logistic Regression (`C=1`) led the SVM by only 0.00041.
  Both ranked the examples similarly well. The small gap provides little
  evidence that one will perform better on new records.

These scores were used to choose among many settings and may be optimistic.
The test sets were excluded from this search. ROC-AUC alone cannot tell us
how many cases a particular threshold will miss.

### Saved outputs and evaluation boundary

- `reports/modeling/candidates.csv` contains every setting and its five scores.
  `comparison.csv` lists the 12 family winners and marks the three selected
  pipelines. [The plotting script](src/plot_cv.py) renders `comparison.png`
  from that file without retraining.
- `models/heart.joblib`, `models/diabetes.joblib` and
  `models/breast_cancer.joblib` contain preprocessing and the selected classifier
  fitted on all 242, 200 and 455 training rows, respectively. The training
  script reloads each file and verifies that the scores survive serialization.
- The Phase 3 SVM produces a decision score. Phase 4 adds a probability
  mapping and stores each calibrated model separately from its Phase 3 source.

## Phase 4 · Calibration, thresholds and evaluation

### Training-only decisions

[Calibration code](src/calibrate.py) keeps the model families and settings from
Phase 3. It clones each pipeline to discard fitted parameters. Each outer
training fold uses five inner stratified folds to obtain scores for fitting a
sigmoid with `CalibratedClassifierCV(ensemble=False)`. This two-parameter
mapping is a simple choice for small samples. The base pipeline is refitted
on the outer fitting rows, then the calibrated model predicts the outer
validation rows. Each training row receives one out-of-fold probability.
Phase 3 already used these training rows for model selection, so these scores
serve as development estimates. Only the held-out test rows were independent
of that search.

**Threshold rule.** We chose a 95% recall target for this educational project.
The goal was to miss few cases without simply flagging every record. On the
out-of-fold predictions, we required recall to be at least 95% and at least
as high as at 0.50. Among eligible cutoffs we maximized precision, breaking
ties by higher recall and then higher cutoff. A score equal to the cutoff
counts as positive. Each calibrated model was refitted on all training rows
and saved with its full-precision cutoff before test evaluation.

| Training data | Recall at 0.50 | Cutoff | Selected recall | Precision | Brier before | Brier after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Heart disease | 78.38% | 0.199589 | 95.50% | 63.86% | 0.1209 | 0.1225 |
| Diabetes | 97.10% | 0.494718 | 97.83% | 93.75% | N/A | 0.0464 |
| Breast cancer | 95.29% | 0.500797 | 95.29% | 98.18% | 0.0191 | 0.0201 |

The Brier score is the mean squared difference between each probability and
its 0/1 label. Lower is better. Sigmoid calibration slightly increased this
error for both Logistic Regression models. The original SVM had no probability
output to compare. We retained the prespecified calibration method for all
three tasks. A fitted probability mapping does not guarantee reliable
individual risk estimates.

### Final test results

[Evaluation code](src/evaluate.py) checked the saved cutoffs, then predicted
each test set once. The metrics use the frozen cutoffs except ROC-AUC, which
uses continuous scores. No model or threshold was adjusted after evaluation.

| Task | Selected model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Heart disease | Logistic Regression | 0.199589 | 0.7869 | 0.6829 | 1.0000 | 0.8116 | 0.9665 |
| Diabetes | RBF SVM | 0.494718 | 0.8824 | 1.0000 | 0.8286 | 0.9063 | 0.9661 |
| Breast cancer | Logistic Regression | 0.500797 | 0.9737 | 1.0000 | 0.9286 | 0.9630 | 0.9960 |

| Test data | Records | True negatives | False positives | False negatives | True positives | Brier score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Heart disease | 61 | 20 | 13 | 0 | 28 | 0.0809 |
| Diabetes | 51 | 16 | 0 | 6 | 29 | 0.0859 |
| Breast cancer | 114 | 72 | 0 | 3 | 39 | 0.0223 |

- **Heart disease.** The model identified all 28 positives. Compared with
  the fixed 0.50 reference, the lower cutoff avoided three misses while
  increasing false positives from five to 13. Only 28 of 41 alerts were
  correct. Seeing zero misses in this sample cannot guarantee perfect recall.
- **Diabetes.** The SVM detected 29 of 35 positives. It missed six despite
  ranking cases well overall. In the lowest probability bin, the average
  predicted probability was 5.8%, but 3 of 18 records (16.7%) were positive.
  This is a reason for caution with low scores, especially with so few records.
- **Breast cancer.** The model detected 39 of 42 malignant samples. The
  very high ROC-AUC describes ranking across cutoffs. Three malignant samples
  still fell below the selected cutoff.

Diabetes and breast cancer fell short of the training recall target. Their
selected cutoffs produced the same test classifications as 0.50. All their
positive predictions were correct in these samples, but precision excludes
missed cases. The reliability charts group predictions into five equal-width
bins. Some bins contain only two records. Further model changes would require
fresh independent validation.

### Which features mattered?

We shuffled each original feature 15 times on each outer validation fold
before preprocessing. The table gives the mean increase in Brier score across
folds. A larger increase means that disrupting a feature harmed the model's
probability predictions more. No test labels entered this analysis.

| Task | First | Second | Third |
| --- | --- | --- | --- |
| Heart disease | `ca` +0.0415 | `cp` +0.0221 | `thal` +0.0215 |
| Diabetes | `polyuria` +0.0629 | `polydipsia` +0.0325 | `gender` +0.0272 |
| Breast cancer | `texture3` +0.0155 | `radius2` +0.0105 | `symmetry3` +0.0098 |

The heart model relied on the major-vessel count, chest pain type and
`thal` test category. These inputs can require specialized measurements.
[UCI heart variable definitions](https://archive.ics.uci.edu/dataset/45/heart+disease)
describe their coding. The diabetes model relied most on reported polyuria
and polydipsia. Its use of recorded gender warrants checking subgroup errors
before considering wider use. For breast cancer, correlated measurements can
substitute for one another. This helps explain why the ranking differs from
the individual correlations in Phase 1. Permutation importance does not show
the direction of an effect, its cause or the reason for an individual result.

### Reproduction and outputs

From a fresh Phase 3 run, execute the following in order. Repeating evaluation
on these same rows reproduces the analysis and supplies no new independent
evidence. To redraw the figures alone, run only the last command.

```powershell
.\.venv\Scripts\python.exe -m src.calibrate
.\.venv\Scripts\python.exe -m src.evaluate
.\.venv\Scripts\python.exe -m src.plot_evaluation
```

- Each `models/calibrated/<dataset>.joblib` contains `dataset`, `features`,
  `model` and `threshold`. Use `model.predict_proba(X)[:, 1]` and compare with
  the saved threshold using `>=`. The default `predict` method would ignore
  our recall-oriented cutoffs.
- `reports/evaluation/` contains `training_thresholds.csv`, `importance.csv`,
  `test_metrics.csv`, `roc.csv` and `reliability.csv`. The
  [plotting code](src/plot_evaluation.py) uses only these aggregate reports
  to create `confusion_roc.png`, `calibration.png` and `importance.png`.

## Phase 5 · Streamlit app

[The entry point](streamlit_app.py) loads one disease at a time. Each form
starts with an editable fictional example. Choose **Estimate probability**
after editing. Until submission, the displayed score describes the previous
example. **Reset example** restores the starting values. Expand **How to read
this estimate** to review the inputs that produced the score.

| Form | Inputs | Probability displayed | Saved cutoff (rounded) |
| --- | --- | --- | ---: |
| Heart disease | 13 measurements and category codes | Heart disease label | 19.96% |
| Diabetes | Age, gender and 14 yes/no responses | Positive diabetes label | 49.47% |
| Breast cancer | 30 measurements from a digitized aspirate | Malignant sample label | 50.08% |

The breast form groups each of ten measurements by mean, standard error and
the average of its three largest values, called “worst” in the
[UCI description](https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.names).
It accepts numeric measurements only. It cannot analyze an uploaded image.

[Input definitions](app/inputs.py) preserve the UCI codes. [Inference](app/inference.py)
checks the feature names, category choices, numerical values and positive-class
order. Fields outside observed training ranges trigger a warning. Those ranges
describe the data and have no clinical interpretation. The model receives
the original columns in the order stored in the bundle. It handles preprocessing
internally. The app compares the unrounded positive-class probability with
the full-precision threshold using `>=`.

The percentage estimates a label in the source dataset. The gold line marks
the selected operating point. The three input bars show global training-fold
permutation importance and do not explain an individual's result. Only models
are cached across sessions. The app has no patient database or input export.
On a hosted instance, submitted inputs are processed on the remote server.

### Deployment checklist

The local run was tested on Windows with Python 3.14. The following optional
hosting procedure requires a GitHub repository and Streamlit Community Cloud.

1. Include `streamlit_app.py`, `requirements.txt`, `.streamlit/config.toml`, the
   complete `app/` folder (including `training_ranges.json` and `style.css`),
   `reports/evaluation/importance.csv` and the following three trusted files.
   Only load joblib files from a trusted source.

   ```text
   models/calibrated/heart.joblib
   models/calibrated/diabetes.joblib
   models/calibrated/breast_cancer.joblib
   ```

2. Check that those files are present in the intended GitHub branch. Keep
   `.venv/`, raw data, split files and credentials out of the deployment.
   The app relies on the pinned library versions used for serialization.
3. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app,
   choose the repository and branch, and set the main file to
   `streamlit_app.py`. Under **Advanced settings**, choose Python 3.14 and
   deploy. The hosting service handles the network address and port.
   See the [official deployment instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
   and [dependency guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies).
4. Verify the educational warning and all three examples. With the included
   bundles, the heart example displays 16.05%, diabetes 62.69% and breast
   cancer 33.42%. In the heart form, change only chest pain to
   **Asymptomatic** and submit. The estimate should be 43.79%, above the
   19.96% heart cutoff despite being below 50%. Reset to restore the example.

If a calibrated bundle is missing, restore the trusted files or reproduce
Phases 1, 3 and 4 in order. The app never falls back to an uncalibrated model.
When training on different data, regenerate the training ranges and feature
importance report before deployment.

### App tests

[Streamlit AppTest checks](tests/test_app.py) run the forms with synthetic
inputs, compare displayed probabilities and decisions to direct model calls,
exercise reset and model switching, and verify invalid inputs, range warnings
and the inclusive threshold boundary. Run only these checks with

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_app.py -v
```

## Limitations

- The labels describe these datasets. They do not define a time horizon for
  future disease or establish that a model score is a calibrated personal risk.
- The diabetes questionnaire comes from one hospital. The breast measurements
  come from digitized fine needle aspirate images and require specialized data.
  See the UCI sources above for collection methods.
- Different people can have identical recorded answers. Deduplication can
  change the observed class balance, especially for symptom questionnaires.
  Matching features with different labels are retained. Without reliable patient
  identifiers, row splitting cannot guarantee separation by patient.
- Correlation describes association. Model importance, recall, calibration and
  generalization require separate evaluation.

## Offline checks

Run the tests with synthetic records without contacting UCI.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
