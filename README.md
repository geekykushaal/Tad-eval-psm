# Beyond Point-Adjust: Time-Series Anomaly Detection on PSM

This project flags anomalies in PSM, a multivariate server dataset with 25 features, and checks how much the scores depend on the grading rule.

## Models
- **Random guesser:** flags about 1% of points at random
- **Z-score:** largest absolute z-score across features
- **PCA reconstruction:** 95% explained variance (12 components)
- **LSTM autoencoder:** window 100, hidden size 64
- **Anomaly Transformer:** official code from https://github.com/thuml/Anomaly-Transformer

## Metrics
- **Point-wise F1:** every time step is judged on its own
- **Point-adjust F1:** one hit marks the whole anomaly segment as detected
- **PA%K F1:** the segment is adjusted only if more than K% of it is flagged

## Results

| Model | Point-wise F1 | PA F1 | PA%K (K=20) | PA%K (K=50) |
|---|---|---|---|---|
| Random guesser | 0.023 | 0.978 | 0.023 | 0.023 |
| Z-score | 0.004 | 0.870 | 0.004 | 0.005 |
| PCA | 0.346 | 0.854 | 0.381 | 0.358 |
| LSTM autoencoder | 0.077 | 0.884 | 0.078 | 0.077 |
| Anomaly Transformer | 0.020 | 0.978 | 0.020 | 0.020 |

The models flag different shares of the test set, so point-wise F1 values are not directly comparable.

Reproducing the Anomaly Transformer paper setup gave a PA F1 of 0.977. That setup uses test data for early stopping and threshold selection. The table above uses the validation split instead.

## Data split
The first 80% of the training data is used for fitting and the last 20% for validation. Thresholds for the Z-score, PCA, LSTM and Transformer models come from the 0.99 quantile of validation scores. Test labels are used only for grading.

PSM is available at https://github.com/eBay/RANSynCoders/tree/main/data

## Repository layout
- `notebooks/`: data exploration
- `src/data/`: preprocessing
- `src/models/`: baselines, LSTM autoencoder and Anomaly Transformer
- `src/evaluation/`: PA%K metric

## Running the Anomaly Transformer
Open `src/models/Anomaly_transformer/Anomaly_transformer.ipynb` in Colab with a GPU and run the cells in order.
