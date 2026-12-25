# Breast Tumor Classifier

Predicts whether a breast tumor is **malignant** or **benign** from 8 cell-nucleus measurements, with a small Flask web interface.

> Educational project only. It is not clinically validated and must not be used for medical decisions.

## Dataset

Wisconsin Diagnostic Breast Cancer data, bundled with scikit-learn (no download needed).
569 samples (357 benign, 212 malignant), no missing values, no duplicate rows.
The project uses the 8 "mean" features listed in `ml_pipeline.py`.

## Method

- Stratified 80/20 train/test split made before any fitting.
- Median imputation and standard scaling inside a scikit-learn `Pipeline`, to prevent data leakage.
- Models: majority-class baseline, Logistic Regression, K-Nearest Neighbors (k=5).
- Selection by 5-fold cross-validated ROC-AUC on the training split only.

## Results

| Model | CV ROC-AUC | Test ROC-AUC | Test F1 |
|---|---|---|---|
| Majority baseline | 0.500 | 0.500 | 0.000 |
| **Logistic Regression (selected)** | 0.984 | 0.981 | 0.881 |
| KNN | 0.963 | 0.976 | 0.929 |

The selected model's test ROC-AUC has a bootstrap 95% CI of 0.959 to 0.997.
On 114 test samples it gave 5 false alarms and missed 5 malignant cases.

## Run

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py                   # open http://localhost:5000
```

To retrain the model and rewrite `artifacts/`:

```bash
python ml_pipeline.py
```

## Structure

```
ml_pipeline.py    training and evaluation
app.py            web app with input validation and result explanations
artifacts/        trained model, feature ranges, evaluation report
requirements.txt
```
