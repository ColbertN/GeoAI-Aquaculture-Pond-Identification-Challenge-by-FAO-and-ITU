# Model Diagnostics

All thresholded metrics use the challenge-required default threshold of `0.5`.

## Summary

| model | threshold | accuracy | balanced_accuracy | precision | recall | f1 | roc_auc | average_precision | true_negatives | false_positives | false_negatives | true_positives |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lightgbm | 0.50000 | 0.99169 | 0.99101 | 0.99233 | 0.98728 | 0.98980 | 0.99909 | 0.99873 | 567 | 3 | 5 | 388 |
| blend_lightgbm_xgboost | 0.50000 | 0.99169 | 0.99101 | 0.99233 | 0.98728 | 0.98980 | 0.99909 | 0.99873 | 567 | 3 | 5 | 388 |
| xgboost | 0.50000 | 0.99065 | 0.98934 | 0.99485 | 0.98219 | 0.98848 | 0.99804 | 0.99781 | 568 | 2 | 7 | 386 |

## lightgbm

Classification report:

| class | precision | recall | f1-score | support |
| --- | --- | --- | --- | --- |
| other_0 | 0.99126 | 0.99474 | 0.99299 | 570.00000 |
| pond_1 | 0.99233 | 0.98728 | 0.98980 | 393.00000 |
| accuracy | 0.99169 | 0.99169 | 0.99169 | 0.99169 |
| macro avg | 0.99179 | 0.99101 | 0.99140 | 963.00000 |
| weighted avg | 0.99169 | 0.99169 | 0.99169 | 963.00000 |

Confusion matrix:

| actual | pred_other_0 | pred_pond_1 |
| --- | --- | --- |
| actual_other_0 | 567 | 3 |
| actual_pond_1 | 5 | 388 |

![lightgbm confusion matrix](figures/confusion_matrix_lightgbm.png)

![lightgbm probability histogram](figures/probability_histogram_lightgbm.png)

## xgboost

Classification report:

| class | precision | recall | f1-score | support |
| --- | --- | --- | --- | --- |
| other_0 | 0.98783 | 0.99649 | 0.99214 | 570.00000 |
| pond_1 | 0.99485 | 0.98219 | 0.98848 | 393.00000 |
| accuracy | 0.99065 | 0.99065 | 0.99065 | 0.99065 |
| macro avg | 0.99134 | 0.98934 | 0.99031 | 963.00000 |
| weighted avg | 0.99069 | 0.99065 | 0.99064 | 963.00000 |

Confusion matrix:

| actual | pred_other_0 | pred_pond_1 |
| --- | --- | --- |
| actual_other_0 | 568 | 2 |
| actual_pond_1 | 7 | 386 |

![xgboost confusion matrix](figures/confusion_matrix_xgboost.png)

![xgboost probability histogram](figures/probability_histogram_xgboost.png)

## blend_lightgbm_xgboost

Classification report:

| class | precision | recall | f1-score | support |
| --- | --- | --- | --- | --- |
| other_0 | 0.99126 | 0.99474 | 0.99299 | 570.00000 |
| pond_1 | 0.99233 | 0.98728 | 0.98980 | 393.00000 |
| accuracy | 0.99169 | 0.99169 | 0.99169 | 0.99169 |
| macro avg | 0.99179 | 0.99101 | 0.99140 | 963.00000 |
| weighted avg | 0.99169 | 0.99169 | 0.99169 | 963.00000 |

Confusion matrix:

| actual | pred_other_0 | pred_pond_1 |
| --- | --- | --- |
| actual_other_0 | 567 | 3 |
| actual_pond_1 | 5 | 388 |

![blend_lightgbm_xgboost confusion matrix](figures/confusion_matrix_blend_lightgbm_xgboost.png)

![blend_lightgbm_xgboost probability histogram](figures/probability_histogram_blend_lightgbm_xgboost.png)

## Curve Comparisons

![ROC curve comparison](figures/roc_curve_comparison.png)

![Precision-recall curve comparison](figures/precision_recall_curve_comparison.png)
