from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from aqua_ponds.config import COORDINATE_COLUMNS, ID_COLUMN, TARGET_COLUMN


class SatelliteFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create robust temporal, spectral, water, vegetation, and SAR features.

    The challenge forbids using latitude and longitude as model features, so
    those columns are dropped here even if callers pass them in.
    """

    def __init__(
        self,
        include_raw: bool = True,
        add_monthly_indices: bool = True,
        add_temporal_summaries: bool = True,
        add_water_counts: bool = True,
        add_advanced_temporal: bool = True,
    ) -> None:
        self.include_raw = include_raw
        self.add_monthly_indices = add_monthly_indices
        self.add_temporal_summaries = add_temporal_summaries
        self.add_water_counts = add_water_counts
        self.add_advanced_temporal = add_advanced_temporal

    def fit(self, X: pd.DataFrame, y: Iterable[int] | None = None):
        df = self._as_frame(X)
        self.input_columns_ = list(df.columns)
        self.raw_feature_cols_ = [
            c
            for c in df.columns
            if c not in {ID_COLUMN, TARGET_COLUMN, *COORDINATE_COLUMNS}
            and pd.api.types.is_numeric_dtype(df[c])
        ]
        self.months_ = self._discover_months(self.raw_feature_cols_)
        self.bands_ = self._discover_bands(self.raw_feature_cols_)
        sample = self._make_features(df.iloc[: min(5, len(df))])
        self.feature_names_ = list(sample.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = self._as_frame(X)
        features = self._make_features(df)
        for col in self.feature_names_:
            if col not in features:
                features[col] = np.nan
        features = features[self.feature_names_]
        return features.replace([np.inf, -np.inf], np.nan)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_, dtype=object)

    @staticmethod
    def _as_frame(X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X.copy()
        return pd.DataFrame(X).copy()

    @staticmethod
    def _discover_months(columns: list[str]) -> list[str]:
        months = sorted(
            {
                match.group("month")
                for col in columns
                if (match := re.match(r"^.+_(?P<month>\d{2})$", col))
            }
        )
        return months

    @staticmethod
    def _discover_bands(columns: list[str]) -> list[str]:
        bands = sorted(
            {
                col.rsplit("_", 1)[0]
                for col in columns
                if re.match(r"^.+_\d{2}$", col)
            }
        )
        return bands

    @staticmethod
    def _safe_div(numerator, denominator, eps: float = 1e-6):
        denominator = np.asarray(denominator, dtype=float)
        numerator = np.asarray(numerator, dtype=float)
        return np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator, dtype=float),
            where=np.abs(denominator) > eps,
        )

    def _col(self, band: str, month: str) -> str | None:
        col = f"{band}_{month}"
        return col if col in self.raw_feature_cols_ else None

    def _make_features(self, df: pd.DataFrame) -> pd.DataFrame:
        source = df.reindex(columns=self.raw_feature_cols_).astype(float)
        data: dict[str, np.ndarray] = {}

        if self.include_raw:
            for col in self.raw_feature_cols_:
                data[col] = source[col].to_numpy(float)

        monthly_index_names: set[str] = set()
        if self.add_monthly_indices:
            monthly_index_names = self._add_monthly_indices(source, data)

        if self.add_temporal_summaries:
            series_names = set(self.bands_) | monthly_index_names
            self._add_temporal_summaries(data, series_names)

        if self.add_water_counts:
            self._add_water_count_features(data)

        self._add_cross_sensor_features(data)
        return pd.DataFrame(data, index=df.index)

    def _add_monthly_indices(self, source: pd.DataFrame, data: dict[str, np.ndarray]) -> set[str]:
        names: set[str] = set()
        for month in self.months_:
            computed: dict[str, np.ndarray] = {}

            def values(band: str):
                col = f"{band}_{month}"
                return source[col].to_numpy(float) if col in source else None

            blue = values("blue")
            green = values("green")
            red = values("red")
            nir = values("nir")
            nira = values("nira")
            re1 = values("re1")
            re2 = values("re2")
            re3 = values("re3")
            swir1 = values("swir1")
            swir2 = values("swir2")
            vh = values("VH")
            vv = values("VV")

            def add(name: str, arr: np.ndarray) -> None:
                data[f"{name}_{month}"] = arr
                computed[name] = arr
                names.add(name)

            if nir is not None and red is not None:
                add("ndvi", self._safe_div(nir - red, nir + red))
                add("nir_red_ratio", self._safe_div(nir, red))
            if green is not None and nir is not None:
                add("ndwi", self._safe_div(green - nir, green + nir))
            if green is not None and swir1 is not None:
                add("mndwi", self._safe_div(green - swir1, green + swir1))
            if nir is not None and swir1 is not None:
                add("ndmi", self._safe_div(nir - swir1, nir + swir1))
                add("ndbi", self._safe_div(swir1 - nir, swir1 + nir))
            if blue is not None and green is not None and red is not None and nir is not None:
                add("evi", 2.5 * self._safe_div(nir - red, nir + 6.0 * red - 7.5 * blue + 1.0))
                add("bsi", self._safe_div((swir1 + red) - (nir + blue), (swir1 + red) + (nir + blue)) if swir1 is not None else np.zeros_like(nir))
            if blue is not None and green is not None and nir is not None and swir1 is not None and swir2 is not None:
                add("awei_shadow", blue + 2.5 * green - 1.5 * (nir + swir1) - 0.25 * swir2)
            if nir is not None and re1 is not None:
                add("ndre1", self._safe_div(nir - re1, nir + re1))
                add("ci_re1", self._safe_div(nir, re1) - 1.0)
            if nira is not None and re2 is not None:
                add("ndre2", self._safe_div(nira - re2, nira + re2))
            if nira is not None and re3 is not None:
                add("ndre3", self._safe_div(nira - re3, nira + re3))
            if vh is not None and vv is not None:
                add("vh_minus_vv", vh - vv)
                add("vh_plus_vv", vh + vv)
                add("vh_vv_ratio", self._safe_div(vh, vv))
                add("vh_vv_absdiff", np.abs(vh - vv))
                vh_linear = np.power(10.0, vh / 10.0)
                vv_linear = np.power(10.0, vv / 10.0)
                add("vh_linear", vh_linear)
                add("vv_linear", vv_linear)
                add("sar_linear_sum", vh_linear + vv_linear)
                add("sar_linear_ratio", self._safe_div(vh_linear, vv_linear))
                add("sar_rvi", 4.0 * self._safe_div(vh_linear, vh_linear + vv_linear))

            if blue is not None and green is not None and red is not None:
                visible = (blue + green + red) / 3.0
                add("visible_brightness", visible)
                add("green_red_ratio", self._safe_div(green, red))
                add("green_blue_ratio", self._safe_div(green, blue))
            if swir1 is not None and swir2 is not None:
                add("swir_mean", (swir1 + swir2) / 2.0)
                add("swir1_swir2_ratio", self._safe_div(swir1, swir2))
            if re1 is not None and re2 is not None and re3 is not None:
                add("red_edge_mean", (re1 + re2 + re3) / 3.0)
                add("red_edge_slope", (re3 - re1) / 2.0)
                add("re3_re1_ratio", self._safe_div(re3, re1))
            if nira is not None and re1 is not None and re2 is not None and re3 is not None:
                add("nira_rededge_ratio", self._safe_div(nira, (re1 + re2 + re3) / 3.0))
            if blue is not None and green is not None and red is not None and nir is not None and swir1 is not None and swir2 is not None:
                add("optical_brightness", (blue + green + red + nir + swir1 + swir2) / 6.0)
                add("nir_swir1_ratio", self._safe_div(nir, swir1))
                add("green_swir1_ratio", self._safe_div(green, swir1))

            if "mndwi" in computed and "ndvi" in computed:
                add("mndwi_minus_ndvi", computed["mndwi"] - computed["ndvi"])
                add("mndwi_ndvi_ratio", self._safe_div(computed["mndwi"], computed["ndvi"]))
            if "ndwi" in computed and "ndvi" in computed:
                add("ndwi_minus_ndvi", computed["ndwi"] - computed["ndvi"])
                add("ndwi_ndvi_ratio", self._safe_div(computed["ndwi"], computed["ndvi"]))
            if "mndwi" in computed and "sar_rvi" in computed:
                add("mndwi_sar_rvi_interaction", computed["mndwi"] * computed["sar_rvi"])
            if "ndwi" in computed and "sar_linear_sum" in computed:
                add("ndwi_sar_power_interaction", computed["ndwi"] * computed["sar_linear_sum"])
        return names

    def _add_temporal_summaries(self, data: dict[str, np.ndarray], series_names: set[str]) -> None:
        month_numbers = np.asarray([int(month) for month in self.months_], dtype=float)
        centered = month_numbers - month_numbers.mean()
        denom = np.sum(centered**2) if len(centered) else 1.0

        for name in sorted(series_names):
            cols = [f"{name}_{month}" for month in self.months_ if f"{name}_{month}" in data]
            if len(cols) < 2:
                continue
            values = np.column_stack([data[col] for col in cols]).astype(float)
            mean = np.nanmean(values, axis=1)
            std = np.nanstd(values, axis=1)
            min_value = np.nanmin(values, axis=1)
            max_value = np.nanmax(values, axis=1)
            q25 = np.nanquantile(values, 0.25, axis=1)
            q75 = np.nanquantile(values, 0.75, axis=1)
            early_width = min(6, values.shape[1])
            late_start = min(6, values.shape[1] - 1)
            month_lookup = np.asarray([int(col.rsplit("_", 1)[1]) for col in cols])

            data[f"{name}_mean"] = mean
            data[f"{name}_std"] = std
            data[f"{name}_min"] = min_value
            data[f"{name}_max"] = max_value
            data[f"{name}_median"] = np.nanmedian(values, axis=1)
            data[f"{name}_q25"] = q25
            data[f"{name}_q75"] = q75
            data[f"{name}_range"] = max_value - min_value
            data[f"{name}_iqr"] = q75 - q25
            data[f"{name}_first"] = values[:, 0]
            data[f"{name}_last"] = values[:, -1]
            data[f"{name}_delta"] = values[:, -1] - values[:, 0]
            data[f"{name}_abs_delta"] = np.abs(data[f"{name}_delta"])
            data[f"{name}_early_mean"] = np.nanmean(values[:, :early_width], axis=1)
            data[f"{name}_late_mean"] = np.nanmean(values[:, late_start:], axis=1)
            data[f"{name}_late_minus_early"] = data[f"{name}_late_mean"] - data[f"{name}_early_mean"]
            data[f"{name}_argmin_month"] = month_lookup[np.nanargmin(values, axis=1)]
            data[f"{name}_argmax_month"] = month_lookup[np.nanargmax(values, axis=1)]

            if len(cols) == len(self.months_):
                data[f"{name}_slope"] = values @ centered / denom
                if self.add_advanced_temporal:
                    self._add_advanced_temporal_features(data, name, values)

    def _add_advanced_temporal_features(
        self,
        data: dict[str, np.ndarray],
        name: str,
        values: np.ndarray,
    ) -> None:
        if values.shape[1] < 3:
            return

        q10 = np.nanquantile(values, 0.10, axis=1)
        q90 = np.nanquantile(values, 0.90, axis=1)
        diffs = np.diff(values, axis=1)
        abs_diffs = np.abs(diffs)
        last = values[:, -1]
        previous = values[:, :-1]
        previous3 = values[:, -4:-1] if values.shape[1] >= 4 else previous
        previous6 = values[:, -7:-1] if values.shape[1] >= 7 else previous
        first3 = values[:, :3]
        last3 = values[:, -3:]
        prior3 = values[:, -6:-3] if values.shape[1] >= 6 else values[:, :3]
        last6 = values[:, -6:] if values.shape[1] >= 6 else values
        first6 = values[:, :6] if values.shape[1] >= 6 else values

        previous_mean = np.nanmean(previous, axis=1)
        previous3_mean = np.nanmean(previous3, axis=1)
        previous3_std = np.nanstd(previous3, axis=1)
        previous6_mean = np.nanmean(previous6, axis=1)
        previous6_std = np.nanstd(previous6, axis=1)
        last3_mean = np.nanmean(last3, axis=1)
        prior3_mean = np.nanmean(prior3, axis=1)
        first3_mean = np.nanmean(first3, axis=1)
        last6_mean = np.nanmean(last6, axis=1)
        first6_mean = np.nanmean(first6, axis=1)

        data[f"{name}_q10"] = q10
        data[f"{name}_q90"] = q90
        data[f"{name}_q90_q10_range"] = q90 - q10
        data[f"{name}_mean_abs_month_diff"] = np.nanmean(abs_diffs, axis=1)
        data[f"{name}_max_abs_month_diff"] = np.nanmax(abs_diffs, axis=1)
        data[f"{name}_month_diff_std"] = np.nanstd(diffs, axis=1)
        data[f"{name}_last3_mean"] = last3_mean
        data[f"{name}_prior3_mean"] = prior3_mean
        data[f"{name}_first3_mean"] = first3_mean
        data[f"{name}_last6_mean"] = last6_mean
        data[f"{name}_first6_mean"] = first6_mean
        data[f"{name}_last3_minus_prior3"] = last3_mean - prior3_mean
        data[f"{name}_last3_ratio_prior3"] = self._safe_div(last3_mean, prior3_mean)
        data[f"{name}_last3_minus_first3"] = last3_mean - first3_mean
        data[f"{name}_last3_ratio_first3"] = self._safe_div(last3_mean, first3_mean)
        data[f"{name}_last6_minus_first6"] = last6_mean - first6_mean
        data[f"{name}_last6_ratio_first6"] = self._safe_div(last6_mean, first6_mean)
        data[f"{name}_last_minus_previous_mean"] = last - previous_mean
        data[f"{name}_last_ratio_previous_mean"] = self._safe_div(last, previous_mean)
        data[f"{name}_last_z_vs_prev3"] = self._safe_div(last - previous3_mean, previous3_std)
        data[f"{name}_last_z_vs_prev6"] = self._safe_div(last - previous6_mean, previous6_std)
        data[f"{name}_volatility_to_mean"] = self._safe_div(np.nanstd(values, axis=1), np.abs(np.nanmean(values, axis=1)) + 1e-6)

        for half_life in (2.0, 4.0, 6.0):
            age = np.arange(values.shape[1] - 1, -1, -1, dtype=float)
            weights = np.power(0.5, age / half_life)
            weights = weights / weights.sum()
            data[f"{name}_ewm_halflife_{half_life:g}m"] = values @ weights

        linear_weights = np.arange(1.0, values.shape[1] + 1.0)
        linear_weights = linear_weights / linear_weights.sum()
        data[f"{name}_recency_weighted_linear"] = values @ linear_weights

        lag_left = values[:, :-1]
        lag_right = values[:, 1:]
        lag_left_centered = lag_left - np.nanmean(lag_left, axis=1, keepdims=True)
        lag_right_centered = lag_right - np.nanmean(lag_right, axis=1, keepdims=True)
        numerator = np.nansum(lag_left_centered * lag_right_centered, axis=1)
        denominator = np.sqrt(np.nansum(lag_left_centered**2, axis=1) * np.nansum(lag_right_centered**2, axis=1))
        data[f"{name}_lag1_autocorr"] = self._safe_div(numerator, denominator)

    def _add_water_count_features(self, data: dict[str, np.ndarray]) -> None:
        count_specs = [
            ("ndwi", 0.0, "gt"),
            ("mndwi", 0.0, "gt"),
            ("ndmi", 0.0, "gt"),
            ("ndvi", 0.25, "lt"),
            ("ndbi", 0.0, "lt"),
        ]
        for name, threshold, direction in count_specs:
            cols = [f"{name}_{month}" for month in self.months_ if f"{name}_{month}" in data]
            if not cols:
                continue
            values = np.column_stack([data[col] for col in cols]).astype(float)
            mask = values > threshold if direction == "gt" else values < threshold
            data[f"{name}_{direction}_{threshold:g}_count"] = mask.sum(axis=1)
            data[f"{name}_{direction}_{threshold:g}_fraction"] = mask.mean(axis=1)

        ndwi_cols = [f"ndwi_{month}" for month in self.months_ if f"ndwi_{month}" in data]
        mndwi_cols = [f"mndwi_{month}" for month in self.months_ if f"mndwi_{month}" in data]
        ndvi_cols = [f"ndvi_{month}" for month in self.months_ if f"ndvi_{month}" in data]
        if ndwi_cols and mndwi_cols and ndvi_cols:
            water_like = (
                (np.column_stack([data[col] for col in ndwi_cols]).astype(float) > 0.0)
                & (np.column_stack([data[col] for col in mndwi_cols]).astype(float) > 0.0)
                & (np.column_stack([data[col] for col in ndvi_cols]).astype(float) < 0.30)
            )
            data["water_like_month_count"] = water_like.sum(axis=1)
            data["water_like_month_fraction"] = water_like.mean(axis=1)
            data["water_like_early_count"] = water_like[:, :6].sum(axis=1)
            data["water_like_late_count"] = water_like[:, 6:].sum(axis=1)
            data["water_like_late_minus_early"] = data["water_like_late_count"] - data["water_like_early_count"]
            data["water_like_last3_count"] = water_like[:, -3:].sum(axis=1)
            data["water_like_last3_all"] = (data["water_like_last3_count"] == 3).astype(float)
            data["water_like_longest_run"] = np.asarray([self._longest_true_run(row) for row in water_like], dtype=float)

    @staticmethod
    def _longest_true_run(mask_row: np.ndarray) -> int:
        longest = 0
        current = 0
        for value in mask_row:
            if value:
                current += 1
                longest = max(longest, current)
            else:
                current = 0
        return longest

    def _add_cross_sensor_features(self, data: dict[str, np.ndarray]) -> None:
        pairs = [
            ("mndwi_mean", "ndvi_mean", "mndwi_minus_ndvi_mean"),
            ("ndwi_mean", "ndvi_mean", "ndwi_minus_ndvi_mean"),
            ("ndmi_mean", "ndbi_mean", "ndmi_minus_ndbi_mean"),
            ("VH_mean", "VV_mean", "vh_minus_vv_mean_summary"),
            ("VH_std", "VV_std", "sar_std_sum"),
            ("mndwi_std", "ndvi_std", "water_veg_std_sum"),
        ]
        for left, right, name in pairs:
            if left in data and right in data:
                if name.endswith("_sum"):
                    data[name] = data[left] + data[right]
                else:
                    data[name] = data[left] - data[right]

        if "mndwi_mean" in data and "mndwi_std" in data:
            data["mndwi_stability"] = self._safe_div(data["mndwi_mean"], data["mndwi_std"] + 1e-4)
        if "ndwi_mean" in data and "ndwi_std" in data:
            data["ndwi_stability"] = self._safe_div(data["ndwi_mean"], data["ndwi_std"] + 1e-4)
        if "awei_shadow_mean" in data and "awei_shadow_std" in data:
            data["awei_shadow_stability"] = self._safe_div(data["awei_shadow_mean"], data["awei_shadow_std"] + 1e-4)
        if "mndwi_gt_0_fraction" in data and "ndwi_gt_0_fraction" in data and "ndvi_lt_0.25_fraction" in data:
            data["persistent_water_low_veg_score"] = (
                data["mndwi_gt_0_fraction"] * data["ndwi_gt_0_fraction"] * data["ndvi_lt_0.25_fraction"]
            )
        if "water_like_month_fraction" in data and "mndwi_stability" in data:
            data["stable_water_signature"] = data["water_like_month_fraction"] * data["mndwi_stability"]
        if "mndwi_late_mean" in data and "ndvi_late_mean" in data and "sar_rvi_late_mean" in data:
            data["late_water_veg_sar_signature"] = (
                (data["mndwi_late_mean"] - data["ndvi_late_mean"]) * data["sar_rvi_late_mean"]
            )
