from datetime import datetime, timedelta
from itertools import product
import pyarrow.parquet as pq
from pathlib import Path
import pandas as pd
import numpy as np
import json
import re

PHASE_CONFIG = {
    "Coarse": {
        "PARAM_STEP": 0.5,
        "MC_STEP": 5,
        "DENSITY_RADIUS": 1,
        "MAX_REGION_DISTANCE": 4,
    },
    "Detailed": {
        "PARAM_STEP": 0.1,
        "MC_STEP": 3,
        "DENSITY_RADIUS": 1,
        "MAX_REGION_DISTANCE": 5,
    },
    "Fine": {
        "PARAM_STEP": 0.05,
        "MC_STEP": 1,
        "DENSITY_RADIUS": 1,
        "MAX_REGION_DISTANCE": 6,
    },
}

STRATEGY_COLUMNS = ["SD", "GD", "GI", "MIN_MC", "MAX_MC"]
GRID_COLUMNS = ["_SD_GRID", "_GD_GRID", "_GI_GRID", "_MIN_MC_GRID", "_MAX_MC_GRID"]
PARAMETER_LIMITS = {
    "SD": (0.0, 99.0),
    "GD": (0.0, 99.0),
    "GI": (0.0, 99.0),
    "MIN_MC": (0, 30),
    "MAX_MC": (0, 30),
}
REGION_PADDING_CELLS = 1

with open("TradingModule/Jobs/coins_regimes.json", "r") as f:
    REGIME_THRESHOLDS = json.load(f)


def GetPhaseConfig(Phase):
    if Phase not in PHASE_CONFIG:
        raise ValueError(f"Unknown Phase: {Phase}")
    return PHASE_CONFIG[Phase]


def GetStepDecimals(step):
    text = f"{float(step):.12f}".rstrip("0")
    return 0 if "." not in text else len(text.split(".")[1])


def AddNextPhaseBounds(regions, Phase, padding_cells=REGION_PADDING_CELLS):
    """Adds a padding of one step to each region in both directions to broaden the search and make it safer."""
    PHASE_ORDER = {"Coarse": "Detailed", "Detailed": "Fine", "Fine": "Fine"}
    next_phase = PHASE_ORDER.get(Phase)
    if len(regions) == 0 or next_phase is None:
        return regions.copy()

    next_config = GetPhaseConfig(next_phase)
    param_step, mc_step = next_config["PARAM_STEP"], next_config["MC_STEP"]
    param_padding, mc_padding = param_step * padding_cells, mc_step * padding_cells
    param_decimals = GetStepDecimals(param_step)

    result = regions.copy()
    for param in ["SD", "GD", "GI"]:
        lower, upper = (
            result[f"{param}_MIN"].astype(float) - param_padding,
            result[f"{param}_MAX"].astype(float) + param_padding,
        )
        lower, upper = np.maximum(lower, PARAMETER_LIMITS[param][0]), np.minimum(
            upper, PARAMETER_LIMITS[param][1]
        )
        result[f"NEXT_{param}_MIN"] = np.round(
            np.floor(lower / param_step + 1e-12).astype(np.int64) * param_step,
            param_decimals,
        )
        result[f"NEXT_{param}_MAX"] = np.round(
            np.ceil(upper / param_step - 1e-12).astype(np.int64) * param_step,
            param_decimals,
        )

    for param in ["MIN_MC", "MAX_MC"]:
        lower, upper = (
            result[f"{param}_MIN"].astype(int) - mc_padding,
            result[f"{param}_MAX"].astype(int) + mc_padding,
        )
        lower, upper = np.maximum(lower, PARAMETER_LIMITS[param][0]), np.minimum(
            upper, PARAMETER_LIMITS[param][1]
        )
        result[f"NEXT_{param}_MIN"] = (
            np.floor(lower / mc_step).astype(np.int64) * mc_step
        ).astype(np.int64)
        result[f"NEXT_{param}_MAX"] = (
            np.ceil(upper / mc_step).astype(np.int64) * mc_step
        ).astype(np.int64)

    return result


def FilterRegions(regions, min_core_points=3):
    """If the ammount of CORE points is lesser than min_core_points, we discard that region."""
    return (
        regions[regions["Core_Count"] >= min_core_points].copy().reset_index(drop=True)
        if len(regions) > 0
        else regions
    )


def SnapValueToPhaseGrid(value, step, lower, upper):
    snapped = min(max(int(np.rint(float(value) / step)) * step, lower), upper)
    return (
        int(round(snapped))
        if isinstance(lower, int)
        else round(float(snapped), GetStepDecimals(step))
    )


def BuildRegions(data, assignments, peaks, Phase):
    """Build the promising regions the next phase needs to search, based on the peaks and subsequent assignations that have been calculated."""

    config = GetPhaseConfig(Phase)
    param_step, mc_step = config["PARAM_STEP"], config["MC_STEP"]
    data = data.copy()

    # Add a new statistic named Region that represents the point's peak assignment.
    data["Region"] = data["_CELL"].map(assignments)
    region_data = data[data["Region"].notna()].copy()
    if len(region_data) == 0:
        return pd.DataFrame()
    region_data["Region"] = region_data["Region"].astype(int)

    regions = []
    for region_id, region in region_data.groupby("Region"):
        core = region[region["Strength"] == "CORE"]
        if len(core) == 0:
            continue

        weights = region["Strategy_Score"].to_numpy(dtype=float)
        weights = weights - weights.min() + 1e-9

        # Snap the average of each region to the grid to get the CENTER.
        sd_center = SnapValueToPhaseGrid(
            np.average(region["SD"], weights=weights),
            param_step,
            *PARAMETER_LIMITS["SD"],
        )
        gd_center = SnapValueToPhaseGrid(
            np.average(region["GD"], weights=weights),
            param_step,
            *PARAMETER_LIMITS["GD"],
        )
        gi_center = SnapValueToPhaseGrid(
            np.average(region["GI"], weights=weights),
            param_step,
            *PARAMETER_LIMITS["GI"],
        )
        min_mc_center = SnapValueToPhaseGrid(
            np.average(region["MIN_MC"], weights=weights),
            mc_step,
            *PARAMETER_LIMITS["MIN_MC"],
        )
        max_mc_center = SnapValueToPhaseGrid(
            np.average(region["MAX_MC"], weights=weights),
            mc_step,
            *PARAMETER_LIMITS["MAX_MC"],
        )

        # Find all of the cells that were assigned as a PEAK.
        peak_cell = peaks[int(region_id)]
        peak_rows = region[region["_CELL"] == peak_cell]
        peak_row = (
            peak_rows.iloc[0]
            if len(peak_rows) > 0
            else core.sort_values(
                ["Local_Density", "Strategy_Score"], ascending=False
            ).iloc[0]
        )

        # Sort all of the cells and take only the BEST.
        best_row = region.sort_values(
            ["Strategy_Score", "Local_Density"], ascending=False
        ).iloc[0]

        # Data for each promising region.
        regions.append(
            {
                "Region": int(region_id),
                "Core_Count": len(core),
                "SD_MIN": region["SD"].min(),
                "SD_MAX": region["SD"].max(),
                "GD_MIN": region["GD"].min(),
                "GD_MAX": region["GD"].max(),
                "GI_MIN": region["GI"].min(),
                "GI_MAX": region["GI"].max(),
                "MIN_MC_MIN": region["MIN_MC"].min(),
                "MIN_MC_MAX": region["MIN_MC"].max(),
                "MAX_MC_MIN": region["MAX_MC"].min(),
                "MAX_MC_MAX": region["MAX_MC"].max(),
                "CENTER_SD": sd_center,
                "CENTER_GD": gd_center,
                "CENTER_GI": gi_center,
                "CENTER_MIN_MC": min_mc_center,
                "CENTER_MAX_MC": max_mc_center,
                "PEAK_SD": peak_row["SD"],
                "PEAK_GD": peak_row["GD"],
                "PEAK_GI": peak_row["GI"],
                "PEAK_MIN_MC": int(peak_row["MIN_MC"]),
                "PEAK_MAX_MC": int(peak_row["MAX_MC"]),
                "BEST_SD": best_row["SD"],
                "BEST_GD": best_row["GD"],
                "BEST_GI": best_row["GI"],
                "BEST_MIN_MC": int(best_row["MIN_MC"]),
                "BEST_MAX_MC": int(best_row["MAX_MC"]),
                "Core_Score": core["Strategy_Score"].mean(),
                "_Robustness_Base": core["Strategy_Score"].mean()
                * (
                    0.50 + 0.50 * (1.0 - np.exp(-len(core) / 20.0))
                ),  # We create a multiplier based on how close the number of CORE points are to 20, this statistic can only affect by 50%.
                "_Density_Value": core["Local_Density"].mean(),
            }
        )

    if len(regions) == 0:
        return pd.DataFrame()
    regions = pd.DataFrame(regions)

    # Minimum and Maximum density
    d_min, d_max = regions["_Density_Value"].min(), regions["_Density_Value"].max()

    # How much does the density boosts the robustness score (it is strictly in a 0 an 1 range).
    # The densest region gets a 1, while the least dense region gets a 0.
    regions["Density_Confidence"] = 0.50 + 0.50 * (
        (regions["_Density_Value"] - d_min) / (d_max - d_min) if d_max > d_min else 1.0
    )

    # Robustness = Robustness_Base * Density_Confidence
    regions["Robustness"] = regions["_Robustness_Base"] * regions["Density_Confidence"]

    return (
        regions.drop(columns=["_Robustness_Base", "_Density_Value"])
        .sort_values(["Robustness", "Core_Score", "Core_Count"], ascending=False)
        .reset_index(drop=True)
    )


def ManhattanDistance(cell_a, cell_b):
    return sum(abs(a - b) for a, b in zip(cell_a, cell_b))


def AttachStrongSupport(data, assignments, peaks, Phase):
    """Assign STRONG and SUPPORT points to their respective nearest peaks, using Manhattan Distance."""
    max_distance = GetPhaseConfig(Phase)["MAX_REGION_DISTANCE"]
    candidates = data[data["Strength"].isin(["CORE", "STRONG", "SUPPORT"])].copy()
    candidates["_ORDER"] = candidates["Strength"].map(
        {"CORE": 3, "STRONG": 2, "SUPPORT": 1}
    )
    candidates = candidates.sort_values("_ORDER", ascending=False, kind="mergesort")

    for _, row in candidates.iterrows():
        cell = row["_CELL"]
        if cell in assignments:
            continue
        best_peak, best_distance = None, np.inf
        for peak_id, peak in enumerate(peaks):
            dist = ManhattanDistance(cell, peak)
            if dist < best_distance:
                best_distance, best_peak = dist, peak_id

        allowed_distance = max_distance + (1 if row["Strength"] == "SUPPORT" else 0)
        if best_distance <= allowed_distance:
            assignments[cell] = best_peak
    return assignments


def AssignCoreToPeaks(data, peaks, Phase):
    """Assign all of the CORE points to their nearest peaks, using Manhattan distance."""
    max_distance = GetPhaseConfig(Phase)["MAX_REGION_DISTANCE"]
    core = data[data["Strength"] == "CORE"]
    assignments = {}
    for _, row in core.iterrows():
        cell = row["_CELL"]
        best_peak, best_distance = None, np.inf
        for peak_id, peak in enumerate(peaks):
            dist = ManhattanDistance(cell, peak)
            if dist < best_distance:
                best_distance, best_peak = dist, peak_id
        if best_distance <= max_distance:
            assignments[cell] = best_peak
    return assignments


def FindDensityPeaks(data, min_peak_distance=3):
    """Find all of the peaks using Manhattan distance.
    The first grouped point sorted based on Density and Strategy Score gets assigned as a peak.
    """
    core = data[data["Strength"] == "CORE"].copy()
    core = core.sort_values(
        ["Local_Density", "Strategy_Score", *GRID_COLUMNS],
        ascending=[False, False, True, True, True, True, True],
        kind="mergesort",
    )
    peaks = []
    for _, row in core.iterrows():
        cell = row["_CELL"]
        if not any(ManhattanDistance(cell, peak) < min_peak_distance for peak in peaks):
            peaks.append(cell)
    return peaks


def CalculateLocalDensity(data, Phase):
    """Assign density values to each grouped point based on the Chebyshev distance"""
    config = GetPhaseConfig(Phase)
    radius = config["DENSITY_RADIUS"]
    data = data.copy()
    core = data[data["Strength"] == "CORE"].copy()

    if len(core) == 0:
        data["Local_Density"] = 0.0
        return data

    core_scores = dict(zip(core["_CELL"], core["Strategy_Score"]))
    neighbor_offsets = []

    for offset in product(range(-radius, radius + 1), repeat=len(GRID_COLUMNS)):
        distance = max(abs(v) for v in offset)
        if distance <= radius:
            neighbor_offsets.append((offset, 1.0 / (1.0 + distance)))

    densities = {}
    for cell in core_scores:
        density = sum(
            core_scores.get(tuple(v + d for v, d in zip(cell, off)), 0) * w
            for off, w in neighbor_offsets
        )
        densities[cell] = density

    data["Local_Density"] = data["_CELL"].map(densities).fillna(0.0)
    return data


def ClassifyStrength(data, score_column="Strategy_Score"):
    """Score grouped data points based on score thresholds:
    - Top 2% are classified as CORE
    - Top 5% are classified as STRONG
    - Top 10% are classified as SUPPORT
    """
    if len(data) == 0:
        return data.copy()
    data = data.copy()
    scores = data[score_column]
    if scores.isna().all():
        raise ValueError(f"All values in {score_column} are NaN.")

    core_threshold = scores.quantile(0.98)
    strong_threshold = scores.quantile(0.95)
    support_threshold = scores.quantile(0.90)

    data["Strength"] = "WEAK"
    data.loc[scores >= support_threshold, "Strength"] = "SUPPORT"
    data.loc[scores >= strong_threshold, "Strength"] = "STRONG"
    data.loc[scores >= core_threshold, "Strength"] = "CORE"
    return data


def AddGridCoordinates(data, Phase):
    """Normalize parameters to int values to avoid floating point math."""
    config = GetPhaseConfig(Phase)
    param_step, mc_step = config["PARAM_STEP"], config["MC_STEP"]
    data = data.copy()
    data["_SD_GRID"] = np.rint(data["SD"] / param_step).astype(np.int64)
    data["_GD_GRID"] = np.rint(data["GD"] / param_step).astype(np.int64)
    data["_GI_GRID"] = np.rint(data["GI"] / param_step).astype(np.int64)
    data["_MIN_MC_GRID"] = np.rint(data["MIN_MC"] / mc_step).astype(np.int64)
    data["_MAX_MC_GRID"] = np.rint(data["MAX_MC"] / mc_step).astype(np.int64)
    data["_CELL"] = list(map(tuple, data[GRID_COLUMNS].to_numpy()))
    return data


def FindPromisingRegions5D(strategies, Phase, top_n=10, min_core_points=3):
    data = AddGridCoordinates(strategies, Phase)

    data = ClassifyStrength(data)

    data = CalculateLocalDensity(data, Phase)

    peaks = FindDensityPeaks(data)
    if len(peaks) == 0:
        return pd.DataFrame()

    assignments = AssignCoreToPeaks(data, peaks, Phase)

    assignments = AttachStrongSupport(data, assignments, peaks, Phase)

    regions = BuildRegions(data, assignments, peaks, Phase)

    regions = FilterRegions(regions, min_core_points=min_core_points)

    # We keep only the top_n regions.
    return regions.head(top_n).copy() if len(regions) > 0 else pd.DataFrame()


def ScoreStrategies(grouped, regime="bullish_regime", days_in_window=180):
    """Scores strategies dynamically using regime-specific trade frequency and decay rules."""

    config = REGIME_THRESHOLDS.get(regime, REGIME_THRESHOLDS["bullish_regime"])
    min_trades_per_day = config["min_trades_per_day"]
    max_trades_per_day = config.get("max_trades_per_day", 999.0)
    decay_exponent = config["decay_exponent"]

    grouped = grouped.copy()
    grouped["Evidence"] = np.sqrt(grouped["Winner_Rate"].clip(0.0, 1.0))

    # Clamp negative metrics to 0.0 so two negative values never multiply into a positive score
    safe_sharpe = grouped["Mean_Sharpe"].clip(lower=0.0)
    safe_calmar = grouped["Mean_Calmar"].clip(lower=0.0)
    base_score = safe_sharpe * safe_calmar * grouped["Evidence"]

    # Frequency penalty for under-trading (when min_trades_per_day > 0)
    if min_trades_per_day > 0.0 and days_in_window > 0:
        min_required_trades = min_trades_per_day * days_in_window
        trade_ratio = (grouped["Mean_Trade_Count"] / min_required_trades).clip(upper=1.0)
        trade_multiplier = trade_ratio**decay_exponent
    else:
        trade_multiplier = 1.0

    # Penalty for over-trading above the regime's daily trade ceiling
    if max_trades_per_day < 999.0 and days_in_window > 0:
        max_allowed_trades = max_trades_per_day * days_in_window
        overtrade_mask = grouped["Mean_Trade_Count"] > max_allowed_trades
        if overtrade_mask.any() and max_allowed_trades > 0:
            over_ratio = (
                max_allowed_trades / grouped.loc[overtrade_mask, "Mean_Trade_Count"]
            ).clip(upper=1.0)
            base_score.loc[overtrade_mask] *= over_ratio

    grouped["Strategy_Score"] = base_score * trade_multiplier

    return grouped

def GroupStrategies(data, tested_window_count):
    """Group 5D parameter strategies that appear in multiple analyses/windows and get specific statistics."""

    grouped = data.groupby(STRATEGY_COLUMNS, as_index=False).agg(
        Mean_Profit=("Average_Profit", "mean"),
        Median_Profit=("Average_Profit", "median"),
        Mean_Max_Drawdown=("Max_Drawdown", "mean"),
        Mean_Sharpe=("Sharpe_Ratio", "mean"),
        Mean_Calmar=("Calmar_Ratio", "mean"),
        Winner_Windows=("Window_ID", "nunique"),
        Mean_Open_Position_Rate=("Open_Position_Rate", "mean"),
        Mean_Trade_Count=("Total_Trade_Count", "mean"),
    )
    grouped["Tested_Windows"] = int(tested_window_count)
    grouped["Winner_Rate"] = grouped["Winner_Windows"] / grouped["Tested_Windows"]
    return grouped


def DeduplicateWindowStrategies(data, Phase):
    """Deduplicate any strategies that might appear twice or more."""
    config = GetPhaseConfig(Phase)
    param_step, mc_step = config["PARAM_STEP"], config["MC_STEP"]
    param_decimals = GetStepDecimals(param_step)

    # Normalize the collumns to int values for easier math.
    data = data.copy()
    for column in ["SD", "GD", "GI"]:
        grid = np.rint(data[column].astype(float) / param_step).astype(np.int64)
        data[column] = np.round(grid * param_step, param_decimals)
    for column in ["MIN_MC", "MAX_MC"]:
        grid = np.rint(data[column].astype(float) / mc_step).astype(np.int64)
        data[column] = (grid * mc_step).astype(np.int64)

    duplicate_columns = ["Window_ID", *STRATEGY_COLUMNS]
    sort_columns = duplicate_columns + (
        ["Batch_ID"] if "Batch_ID" in data.columns else []
    )
    return (
        data.sort_values(sort_columns, kind="mergesort")
        .drop_duplicates(subset=duplicate_columns, keep="first")
        .copy()
    )


def LoadPhaseResults(
    Phase, analysis_root="AnalysisModule/AnalysisResults", window_ids=None
):
    """Load all of the Results from the respective Phase."""
    analysis_root = Path(analysis_root)

    # We use regex to find all .parquet files with {Phase} in their name.
    phase_pattern = re.compile(rf"^{re.escape(Phase)}\d+\.parquet$")
    allowed_windows = {str(window) for window in window_ids} if window_ids else None

    # Getting all of the data from adequate .parquet files.
    all_results, tested_windows = [], set()
    total_unique_days = set()
    for path in analysis_root.rglob("*.parquet"):
        if not phase_pattern.match(path.name):
            continue

        window_id = path.parent.name
        if allowed_windows and window_id not in allowed_windows:
            continue

        start_date = datetime.strptime(window_id[1:11], "%Y-%m-%d")
        end_date = datetime.strptime(window_id[12:22], "%Y-%m-%d")

        # Track distinct calendar days
        curr = start_date
        while curr <= end_date:
            total_unique_days.add(curr)
            curr += timedelta(days=1)

        tested_windows.add(window_id)
        data = pq.read_table(path).to_pandas()
        if len(data) == 0:
            continue
        data["Window_ID"] = window_id
        all_results.append(data)

    if not all_results:
        raise ValueError(f"No {Phase} result files found.")

    days_in_window = len(total_unique_days)
    return pd.concat(all_results, ignore_index=True), tested_windows, days_in_window


def ResultBias(
    Phase,
    top_n=10,
    analysis_root="AnalysisModule/AnalysisResults",
    window_ids=None,
    region_padding_cells=REGION_PADDING_CELLS,
    regime="bullish_regime",
):
    df, tested_windows, days_count = LoadPhaseResults(
        Phase=Phase, analysis_root=analysis_root, window_ids=window_ids
    )

    numeric_columns = [
        *STRATEGY_COLUMNS,
        "Average_Profit",
        "Max_Drawdown",
        "Sharpe_Ratio",
        "Calmar_Ratio",
        "Open_Position_Rate",
        "Total_Trade_Count",
    ]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    regime_cfg = REGIME_THRESHOLDS.get(regime, REGIME_THRESHOLDS["bullish_regime"])
    min_profit = regime_cfg["min_profit_threshold"]
    max_dd_limit = regime_cfg["base_max_dd"]
    min_sharpe = regime_cfg["min_annual_sharpe"]
    min_core = regime_cfg.get("min_core_points", 3)

    # Filter invalid strategies using the regime's thresholds and require >= 2 closed trades
    df = df.dropna(subset=[*numeric_columns, "Window_ID"]).copy()
    df = df[
        (df["MIN_MC"] <= df["MAX_MC"])
        & (df["Total_Trade_Count"] >= 2)
        & (df["Average_Profit"] >= min_profit)
        & (df["Max_Drawdown"] <= max_dd_limit)
        & (df["Sharpe_Ratio"] >= min_sharpe)
    ].copy()

    if len(df) == 0:
        return []

    df = DeduplicateWindowStrategies(df, Phase)

    # Score using regime-aware trade decay
    grouped = ScoreStrategies(
        GroupStrategies(df, len(tested_windows)),
        regime=regime,
        days_in_window=days_count,
    )

    # Keep only strictly positive-scoring strategies so 0.0 scores never become CORE peaks
    grouped = grouped[grouped["Strategy_Score"] > 0.0].copy()
    if len(grouped) == 0:
        return []

    grouped = grouped.sort_values(
        "Strategy_Score", ascending=False, kind="mergesort"
    ).reset_index(drop=True)

    regions = FindPromisingRegions5D(grouped, Phase, top_n, min_core_points=min_core)
    if len(regions) == 0:
        return []
    regions = AddNextPhaseBounds(regions, Phase, region_padding_cells)

    # Save region files
    temp_folder = Path("AnalysisModule/TempFiles")
    temp_folder.mkdir(parents=True, exist_ok=True)
    regions.to_parquet(temp_folder / f"{Phase}_PromisingRegions5D.parquet", index=False)

    rename_map = {f"NEXT_{k}_MIN": f"{k}_MIN" for k in STRATEGY_COLUMNS}
    rename_map.update({f"NEXT_{k}_MAX": f"{k}_MAX" for k in STRATEGY_COLUMNS})
    return (
        regions[["Region"] + list(rename_map.keys())]
        .rename(columns=rename_map)
        .to_dict("records")
    )

if __name__ == "__main__":
    ResultBias("Detailed", 10, analysis_root="TradingModule/AnalysisResults")
