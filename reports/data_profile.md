# Data Profile

- Train shape: `(963, 148)`
- Test shape: `(858, 147)`
- Sample submission shape: `(858, 3)`
- Positive class ratio: `0.4081`
- Label counts: `{0: 570, 1: 393}`
- Missing values in train: `0`
- Missing values in test: `0`
- Duplicate train IDs: `0`
- Duplicate test IDs: `0`
- Raw non-geographic features: `144`
- Months: `['01', '02', '03', '04', '05', '06', '07', '08', '09', '10', '11', '12']`
- Bands: `['VH', 'VV', 'blue', 'green', 'nir', 'nira', 're1', 're2', 're3', 'red', 'swir1', 'swir2']`

## Top Train/Test Drift Features

| feature | standardized_mean_difference | train_mean | test_mean | train_std | test_std |
| --- | --- | --- | --- | --- | --- |
| red_08 | 0.4921 | 1793.0789 | 2073.0361 | 489.2923 | 638.6716 |
| red_09 | 0.4852 | 1711.0228 | 1950.4732 | 441.2934 | 540.7859 |
| blue_08 | 0.4595 | 1623.2191 | 1787.6643 | 314.8669 | 396.2487 |
| blue_09 | 0.4546 | 1547.3489 | 1695.5338 | 297.2055 | 352.4185 |
| green_08 | 0.4116 | 1955.3988 | 2120.6399 | 351.9596 | 445.5217 |
| re3_12 | 0.4102 | 2065.7103 | 2430.1469 | 668.2746 | 1063.8017 |
| green_09 | 0.4041 | 1857.3479 | 2004.3252 | 335.9569 | 389.5005 |
| re2_12 | 0.4022 | 2022.9356 | 2345.6795 | 617.3200 | 952.2412 |
| nira_12 | 0.4017 | 2104.3146 | 2488.1457 | 754.5283 | 1121.0738 |
| red_10 | 0.3981 | 1765.5504 | 1947.1352 | 412.0349 | 496.2522 |
| nir_12 | 0.3898 | 2127.9657 | 2500.5210 | 745.2714 | 1127.7070 |
| swir2_09 | 0.3812 | 1766.8816 | 2095.4697 | 775.3628 | 940.4794 |
| swir2_08 | 0.3788 | 1820.9803 | 2171.6818 | 815.3255 | 1024.4291 |
| swir2_10 | 0.3476 | 1871.3437 | 2151.6457 | 769.6267 | 841.3584 |
| blue_10 | 0.3444 | 1583.7414 | 1697.9569 | 297.6686 | 362.4772 |
| re1_08 | 0.3436 | 2254.7705 | 2448.1317 | 491.2591 | 626.1060 |
| green_10 | 0.3342 | 1856.7362 | 1979.2797 | 340.1287 | 391.3400 |
| re2_11 | 0.3330 | 2147.9834 | 2390.3648 | 643.5275 | 803.3673 |
| re3_11 | 0.3258 | 2220.0270 | 2481.8205 | 710.5238 | 886.9362 |
| swir1_10 | 0.3201 | 2216.9086 | 2545.2051 | 1014.4603 | 1036.5928 |

## Modeling Implications

- Latitude and longitude are not used as model features.
- Late-season optical drift makes temporal summaries and stability features important.
- Water indices such as NDWI, MNDWI, NDMI, AWEI, and low-NDVI counts are included in the training pipeline.
- SAR contrast features are included to help when optical reflectance shifts across seasons.