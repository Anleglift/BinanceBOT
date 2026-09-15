from itertools import product
from pathlib import Path
import re

import pyarrow.parquet as pq
import pandas as pd
import numpy as np

#################################### PHASE_CONFIG EXPLANATIONS #########################################
# DENSITY_RADIUS is used to measure Local density
# MAX_REGION_DISTANCE is used to define the maximum distance from a peak that a point can be situated at
########################################################################################################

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


################################# STRATEGY_COLUMNS EXPLANATIONS #########################################
# The 5 parameters we conduct our bias from:
# - SD = Sudden Decrease
# - GD = Gradual Decrease
# - GI = Gradual Increase
# - MIN_MC = Minimum Market Crash (How many coins need to be crashing at the same time at a minimum)
# - MAX_MC = Maximum Market Crash (How many coins need to be crashing at the same time at a maximum)
########################################################################################################

STRATEGY_COLUMNS = [
    "SD",
    "GD",
    "GI",
    "MIN_MC",
    "MAX_MC",
]


################################# GRID_COLUMNS EXPLANATIONS #########################################
# The GRID_COLUMNS represent internal integer representations of the five parameters.
# Calculating distances directly between floating-point values can get messy so it converts float to int
# For example if SD = 2.3 and PARAM_STEP = 0.1, then _SD_GRID = 23
#####################################################################################################

GRID_COLUMNS = [
    "_SD_GRID",
    "_GD_GRID",
    "_GI_GRID",
    "_MIN_MC_GRID",
    "_MAX_MC_GRID",
]


###################################### PARAMETER LIMITS ##############################################
# These are the global limits used by the Historical Analysis.
# They are also used when we add one-cell padding around promising regions for the next phase.
#####################################################################################################

PARAMETER_LIMITS = {
    "SD": (0.0, 10.0),
    "GD": (0.0, 10.0),
    "GI": (0.0, 10.0),
    "MIN_MC": (0, 30),
    "MAX_MC": (0, 30),
}

### SCORE STRATEGIES VARIABLES ###

SAMPLE_CONFIDENCE_TARGET = 11.0

TRADE_TARGET = 75.0
MEAN_TRADE_EXPONENT = 0.50
MEDIAN_TRADE_EXPONENT = 0.75

OPEN_MEAN_EXPONENT = 1.0
MAX_OPEN_PENALTY = 0.35

REGION_PADDING_CELLS = 1


def GetPhaseConfig(Phase):
    """
    Returns the config for the current Phase of the Analysis, from PHASE_CONFIG.
    """

    if Phase not in PHASE_CONFIG:
        raise ValueError(f"Unknown Phase: {Phase}")

    return PHASE_CONFIG[Phase]


def GetStepDecimals(step):
    """
    Returns enough decimal places to safely represent a parameter grid step.
    """

    text = f"{float(step):.12f}".rstrip("0")
    if "." not in text:
        return 0
    return len(text.split(".")[1])


def NormalizeStrategyValues(data, Phase):
    """
    Snaps every strategy back to the exact phase grid.

    This prevents floating-point values such as 1.799999999999 from becoming a different
    group than the intended value 1.8.
    """

    config = GetPhaseConfig(Phase)

    param_step = config["PARAM_STEP"]
    mc_step = config["MC_STEP"]

    param_decimals = GetStepDecimals(param_step)

    data = data.copy()
    for column in ["SD", "GD", "GI"]:
        grid = np.rint(data[column].astype(float) / param_step).astype(np.int64)
        data[column] = np.round(
            grid * param_step,
            param_decimals,
        )

    for column in ["MIN_MC", "MAX_MC"]:
        grid = np.rint(data[column].astype(float) / mc_step).astype(np.int64)
        data[column] = (grid * mc_step).astype(np.int64)

    return data


def ScoreStrategies(grouped):
    """
    Scores each strategy that has been extracted from the grouped {Phase}.parquet files that have been found.

    Each grouped point will have the following:
    - Mean_Profit
    - Median_Profit
    - Min_Profit
    - Max_Profit
    - Std_Profit ( The standard deviation of the Profit )
    - Winner_Windows ( In how many unique historical windows the strategy survived the winner filter )
    - Tested_Windows ( How many historical windows were analyzed for this phase )
    - Winner_Rate ( Winner_Windows / Tested_Windows )
    - Profit_P25 ( The 25th percentile / lower quartile of the surviving profits )
    """

    grouped = grouped.copy()

    # If a strategy appeared only once, its Std will be NaN, we replace it with 0.
    grouped["Std_Profit"] = grouped["Std_Profit"].fillna(0.0)

    # If the 25th percentile isn't available, use the minimum profit.
    grouped["Profit_P25"] = grouped["Profit_P25"].fillna(grouped["Min_Profit"])

    ##################
    # PROFIT QUALITY #
    ##################

    # The following represent how much each contributes to the "Quality" of that grouped point's Profit.
    # - 30% Mean_Profit
    # - 35% Median_Profit
    # - 25% 25th Percentile
    # - 10% Minimum Profit
    grouped["Profit_Quality"] = (
        0.30 * grouped["Mean_Profit"]
        + 0.35 * grouped["Median_Profit"]
        + 0.25 * grouped["Profit_P25"]
        + 0.10 * grouped["Min_Profit"]
    )

    #############
    # STABILITY #
    #############

    # We calculate the STD relative to the Median_Profit -> Relative_STD = STD / Median_Profit
    denominator = np.maximum(
        grouped["Median_Profit"].abs(),
        1e-9,
    )
    grouped["Relative_STD"] = grouped["Std_Profit"] / denominator

    # The stability is calculated using an exponential decay function:
    # Relative_STD = 0.0 --> Stability = 1.0
    #
    # Low variation -> stability close to 1
    # High variation -> stability approaches 0
    grouped["Stability"] = np.exp(-grouped["Relative_STD"])

    # Guarantees the values stay between 0 and 1.
    grouped["Stability"] = grouped["Stability"].clip(
        0.0,
        1.0,
    )

    # Prevents the situation where a strategy survived only one or two windows and
    # receives maximum stability simply because there is little evidence.
    grouped["Sample_Confidence"] = 1.0 - np.exp(
        -grouped["Winner_Windows"] / SAMPLE_CONFIDENCE_TARGET
    )
    grouped["Adjusted_Stability"] = grouped["Stability"] * grouped["Sample_Confidence"]

    ############
    # EVIDENCE #
    ############

    # Winner_Rate is the actual fraction of analyzed windows where this exact strategy
    # survived the winner filter.
    grouped["Evidence"] = np.sqrt(
        grouped["Winner_Rate"].clip(
            0.0,
            1.0,
        )
    )

    ##################
    # TRADE EVIDENCE #
    ##################

    # Making sure the actual values are between 0 and 1.
    mean_trade_ratio = np.clip(
        grouped["Mean_Trade_Count"] / TRADE_TARGET,
        0.0,
        1.0,
    )
    median_trade_ratio = np.clip(
        grouped["Median_Trade_Count"] / TRADE_TARGET,
        0.0,
        1.0,
    )
    grouped["Trade_Confidence"] = (
        mean_trade_ratio**MEAN_TRADE_EXPONENT
        * median_trade_ratio**MEDIAN_TRADE_EXPONENT
    )

    ############
    # OPENNESS #
    ############

    # Making sure the Mean and Max open positions rate are between 0 and 1.
    mean_open = np.clip(
        grouped["Mean_Open_Position_Rate"] / 100.0,
        0.0,
        1.0,
    )
    max_open = np.clip(
        grouped["Max_Open_Position_Rate"] / 100.0,
        0.0,
        1.0,
    )
    grouped["Open_Confidence"] = (1.0 - mean_open) ** OPEN_MEAN_EXPONENT * (
        1.0 - MAX_OPEN_PENALTY * max_open
    )
    grouped["Open_Confidence"] = grouped["Open_Confidence"].clip(
        0.0,
        1.0,
    )

    ###############
    # FINAL SCORE #
    ###############

    # Strategy_Score = Profit_Quality * Trade_Confidence * Open_Confidence * (0.60 + 40% of Stability) * (0.50 + 50% of Evidence)
    # Stability can diminish the Quality only by a maximum of 40%.
    # Evidence can diminish the Quality only by a maximum of 50%.
    grouped["Strategy_Score"] = (
        grouped["Profit_Quality"]
        * grouped["Trade_Confidence"]
        * grouped["Open_Confidence"]
        * (0.60 + 0.40 * grouped["Adjusted_Stability"])
        * (0.50 + 0.50 * grouped["Evidence"])
    )

    return grouped


def AddGridCoordinates(data, Phase):
    """
    Normalizing the data according to GRID_COLUMNS definition.
    """

    config = GetPhaseConfig(Phase)

    param_step = config["PARAM_STEP"]
    mc_step = config["MC_STEP"]

    data = data.copy()
    data["_SD_GRID"] = np.rint(data["SD"] / param_step).astype(np.int64)
    data["_GD_GRID"] = np.rint(data["GD"] / param_step).astype(np.int64)
    data["_GI_GRID"] = np.rint(data["GI"] / param_step).astype(np.int64)
    data["_MIN_MC_GRID"] = np.rint(data["MIN_MC"] / mc_step).astype(np.int64)
    data["_MAX_MC_GRID"] = np.rint(data["MAX_MC"] / mc_step).astype(np.int64)

    # Creating the Cell for that parameter combination.
    data["_CELL"] = list(
        map(
            tuple,
            data[GRID_COLUMNS].to_numpy(),
        )
    )

    return data


def ClassifyStrength(
    data,
    score_column="Strategy_Score",
):
    """
    This function classifies each cell to one of the following types:
    - CORE
    - STRONG
    - SUPPORT
    - WEAK
    """

    if len(data) == 0:
        return data.copy()

    data = data.copy()
    scores = data[score_column]

    if scores.isna().all():
        raise ValueError(f"All values in {score_column} are NaN.")

    # The thresholds for the types:
    # - Top 2% for CORE
    # - Top 5% for STRONG
    # - Top 10% for SUPPORT
    core_threshold = scores.quantile(0.98)
    strong_threshold = scores.quantile(0.95)
    support_threshold = scores.quantile(0.90)

    # Attributing based on their scores.
    data["Strength"] = "WEAK"
    data.loc[
        scores >= support_threshold,
        "Strength",
    ] = "SUPPORT"
    data.loc[
        scores >= strong_threshold,
        "Strength",
    ] = "STRONG"
    data.loc[
        scores >= core_threshold,
        "Strength",
    ] = "CORE"

    print()
    print("=" * 60)
    print("5D DENSITY CLASSIFICATION")
    print("=" * 60)
    print(f"Core threshold    : " f"{core_threshold:.6f}")
    print(f"Strong threshold  : " f"{strong_threshold:.6f}")
    print(f"Support threshold : " f"{support_threshold:.6f}")
    print(f"Core points       : " f"{(data['Strength'] == 'CORE').sum():,}")
    print(f"Strong points     : " f"{(data['Strength'] == 'STRONG').sum():,}")
    print(f"Support points    : " f"{(data['Strength'] == 'SUPPORT').sum():,}")
    print("=" * 60)
    print()

    return data


def GridDistance(cell_a, cell_b):
    """
    Calculates the Chebyshev distance in a 5D grid, used for local density.
    """

    return max(
        abs(a - b)
        for a, b in zip(
            cell_a,
            cell_b,
        )
    )


def ManhattanDistance(cell_a, cell_b):
    """
    Calculates the Manhattan distance in a 5D grid, used for separating peaks and assigning regions.
    """

    return sum(
        abs(a - b)
        for a, b in zip(
            cell_a,
            cell_b,
        )
    )


def CalculateLocalDensity(
    data,
    Phase,
):
    """
    This function calculates the local density of the given CORE points.
    """

    # Get the radius for the given Phase.
    config = GetPhaseConfig(Phase)
    radius = config["DENSITY_RADIUS"]
    data = data.copy()

    # We throw away everything except the CORE strategies.
    core = data[data["Strength"] == "CORE"].copy()
    if len(core) == 0:
        data["Local_Density"] = 0.0
        return data

    # We assign each CORE cell its calculated Strategy Score.
    core_scores = dict(
        zip(
            core["_CELL"],
            core["Strategy_Score"],
        )
    )

    print("Calculating local density " f"for {len(core_scores):,} CORE points...")

    #################################################################
    # PRECALCULATE ALL POSSIBLE NEIGHBOR OFFSETS FOR THE GIVEN RADIUS #
    #################################################################
    # With a Chebyshev radius of 1 there are only 3^5 = 243 possible neighboring
    # grid locations, so we can directly look those cells up in the dictionary.

    neighbor_offsets = []
    for offset in product(
        range(-radius, radius + 1),
        repeat=len(GRID_COLUMNS),
    ):
        distance = max(abs(value) for value in offset)
        if distance <= radius:
            weight = 1.0 / (1.0 + distance)
            neighbor_offsets.append(
                (
                    offset,
                    weight,
                )
            )

    ###########################
    # CALCULATE LOCAL DENSITY #
    ###########################

    densities = {}
    for cell in core_scores:
        density = 0.0
        for offset, weight in neighbor_offsets:
            neighbor = tuple(
                value + delta
                for value, delta in zip(
                    cell,
                    offset,
                )
            )

            score = core_scores.get(neighbor)

            if score is not None:
                density += score * weight

        densities[cell] = density

    # We map the densities detected for each CORE cell.
    # If a cell has a bigger density it means it is more tightly packed with other CORE cells nearby.
    data["Local_Density"] = data["_CELL"].map(densities).fillna(0.0)

    return data


def FindDensityPeaks(
    data,
    min_peak_distance=3,
):
    """
    This function finds the areas where most CORE cells are most tightly packed together.
    """

    core = data[data["Strength"] == "CORE"].copy()
    core = core.sort_values(
        [
            "Local_Density",
            "Strategy_Score",
            *GRID_COLUMNS,
        ],
        ascending=[
            False,
            False,
            True,
            True,
            True,
            True,
            True,
        ],
        kind="mergesort",
    )

    peaks = []
    for _, row in core.iterrows():
        cell = row["_CELL"]
        too_close = False

        # We calculate the Manhattan Distance for each cell and the selected peak.
        # If they are too close it does not become a new peak.
        for peak in peaks:
            distance = ManhattanDistance(
                cell,
                peak,
            )
            if distance < min_peak_distance:
                too_close = True
                break

        # If the CORE cell is not too close to a peak it becomes a peak.
        if not too_close:
            peaks.append(cell)

    print(f"Density peaks found: " f"{len(peaks):,}")

    return peaks


def AssignCoreToPeaks(
    data,
    peaks,
    Phase,
):
    """
    Assign each CORE cell to its nearest peak, using Manhattan distance.
    """

    # Get the maximum distance between a cell and a peak.
    config = GetPhaseConfig(Phase)
    max_distance = config["MAX_REGION_DISTANCE"]
    core = data[data["Strength"] == "CORE"]

    assignments = {}
    for _, row in core.iterrows():
        # For each CORE cell we find the best_distance to any of the given peaks.
        cell = row["_CELL"]
        best_peak = None
        best_distance = np.inf

        for peak_id, peak in enumerate(peaks):
            distance = ManhattanDistance(
                cell,
                peak,
            )
            if distance < best_distance:
                best_distance = distance
                best_peak = peak_id

        # If the best_distance found is smaller than the maximum allowed distance,
        # we assign that CORE cell to that peak.
        if best_distance <= max_distance:
            assignments[cell] = best_peak

    return assignments


def AttachStrongSupport(
    data,
    assignments,
    peaks,
    Phase,
):
    """
    Attach STRONG and SUPPORT cells to their nearest peaks.
    """

    # Get the config for that Phase.
    config = GetPhaseConfig(Phase)
    max_distance = config["MAX_REGION_DISTANCE"]

    # We discard all WEAK points.
    candidates = data[
        data["Strength"].isin(
            [
                "CORE",
                "STRONG",
                "SUPPORT",
            ]
        )
    ].copy()

    # We sort depending on strength:
    # CORE gets priority, then STRONG and finally SUPPORT.
    strength_order = {
        "CORE": 3,
        "STRONG": 2,
        "SUPPORT": 1,
    }
    candidates["_ORDER"] = candidates["Strength"].map(strength_order)
    candidates = candidates.sort_values(
        "_ORDER",
        ascending=False,
        kind="mergesort",
    )

    # Assign all leftover points.
    for _, row in candidates.iterrows():
        # If cell already has been assigned, skip.
        cell = row["_CELL"]
        if cell in assignments:
            continue

        best_peak = None
        best_distance = np.inf
        for peak_id, peak in enumerate(peaks):
            distance = ManhattanDistance(
                cell,
                peak,
            )
            if distance < best_distance:
                best_distance = distance
                best_peak = peak_id
        allowed_distance = max_distance

        # SUPPORT points get a slightly larger distance.
        if row["Strength"] == "SUPPORT":
            allowed_distance += 1
        if best_distance <= allowed_distance:
            assignments[cell] = best_peak

    return assignments


def SnapValueToPhaseGrid(
    value,
    step,
    lower,
    upper,
):
    """
    Snaps a value to the nearest valid zero-anchored phase grid point.
    """

    grid_value = int(np.rint(float(value) / step))
    snapped = grid_value * step
    snapped = min(
        max(
            snapped,
            lower,
        ),
        upper,
    )
    if isinstance(lower, int) and isinstance(upper, int):
        return int(round(snapped))

    decimals = GetStepDecimals(step)
    return round(
        float(snapped),
        decimals,
    )


def BuildRegions(
    data,
    assignments,
    peaks,
    Phase,
):
    """
    We start building the regions and assigning important statistics to them.
    """

    config = GetPhaseConfig(Phase)
    param_step = config["PARAM_STEP"]
    mc_step = config["MC_STEP"]

    # We get all of the Regions.
    data = data.copy()
    data["Region"] = data["_CELL"].map(assignments)

    # Get rid of everything that does not belong to any region.
    region_data = data[data["Region"].notna()].copy()

    if len(region_data) == 0:
        return pd.DataFrame()

    region_data["Region"] = region_data["Region"].astype(int)

    regions = []

    for region_id, region in region_data.groupby("Region"):
        # All of the CORE cells from that region.
        core = region[region["Strength"] == "CORE"]

        # ALL of the STRONG + CORE cells from that region.
        strong = region[
            region["Strength"].isin(
                [
                    "CORE",
                    "STRONG",
                ]
            )
        ]

        # ALL of the STRONG + CORE + SUPPORT cells from that region.
        support = region[
            region["Strength"].isin(
                [
                    "CORE",
                    "STRONG",
                    "SUPPORT",
                ]
            )
        ]

        if len(core) == 0:
            continue

        ###################
        # WEIGHTED CENTER #
        ###################

        # The strongest strategy will have the greatest influence on the center.
        weights = region["Strategy_Score"].to_numpy(dtype=float)
        weights = weights - weights.min() + 1e-9

        # Get all of the centers for the Parameters.
        # These are descriptive statistics, not necessarily tested parameter combinations.
        sd_center = np.average(
            region["SD"],
            weights=weights,
        )
        gd_center = np.average(
            region["GD"],
            weights=weights,
        )
        gi_center = np.average(
            region["GI"],
            weights=weights,
        )
        min_mc_center = np.average(
            region["MIN_MC"],
            weights=weights,
        )
        max_mc_center = np.average(
            region["MAX_MC"],
            weights=weights,
        )

        # Snap the center back to an actual phase grid so it can be validated later.
        sd_center_snapped = SnapValueToPhaseGrid(
            sd_center,
            param_step,
            *PARAMETER_LIMITS["SD"],
        )
        gd_center_snapped = SnapValueToPhaseGrid(
            gd_center,
            param_step,
            *PARAMETER_LIMITS["GD"],
        )
        gi_center_snapped = SnapValueToPhaseGrid(
            gi_center,
            param_step,
            *PARAMETER_LIMITS["GI"],
        )
        min_mc_center_snapped = SnapValueToPhaseGrid(
            min_mc_center,
            mc_step,
            *PARAMETER_LIMITS["MIN_MC"],
        )
        max_mc_center_snapped = SnapValueToPhaseGrid(
            max_mc_center,
            mc_step,
            *PARAMETER_LIMITS["MAX_MC"],
        )

        ###########################
        # REPRESENTATIVE STRATEGY #
        ###########################

        # The density peak is the CORE point that originally generated this region.
        peak_cell = peaks[int(region_id)]
        peak_rows = region[region["_CELL"] == peak_cell]

        if len(peak_rows) > 0:
            peak_row = peak_rows.iloc[0]
        else:
            peak_row = core.sort_values(
                [
                    "Local_Density",
                    "Strategy_Score",
                ],
                ascending=False,
                kind="mergesort",
            ).iloc[0]

        # The best strategy is the individual tested point with the largest Strategy_Score.
        best_row = region.sort_values(
            [
                "Strategy_Score",
                "Local_Density",
            ],
            ascending=False,
            kind="mergesort",
        ).iloc[0]

        #####################
        # REGION STATISTICS #
        #####################

        # We calculate the following for the CORE cells:
        # - Mean of Strategy Score
        # - Maximum of Local Density
        # - Mean of Local Density
        core_score = core["Strategy_Score"].mean()
        mean_local_density = core["Local_Density"].mean()
        max_local_density = core["Local_Density"].max()

        # We calculate the following for ALL cells:
        # - Mean of Strategy Score
        # - Median of Strategy Score
        # - STD of Strategy Score
        # - Mean of Evidence
        # - Mean Winner Rate
        mean_score = region["Strategy_Score"].mean()
        median_score = region["Strategy_Score"].median()
        score_std = region["Strategy_Score"].std()
        if pd.isna(score_std):
            score_std = 0.0
        evidence = region["Evidence"].mean()
        mean_winner_rate = region["Winner_Rate"].mean()
        mean_winner_windows = region["Winner_Windows"].mean()

        # Statistics for Trade and Open positions.
        trade_confidence = region["Trade_Confidence"].mean()
        open_confidence = region["Open_Confidence"].mean()
        mean_trade_count = region["Mean_Trade_Count"].mean()
        mean_open_position_rate = region["Mean_Open_Position_Rate"].mean()
        max_open_position_rate = region["Max_Open_Position_Rate"].max()

        # Saturating function:
        # 2 CORE points are much less convincing than 20,
        # but 2,000 points should not receive 1,000x the confidence.
        size_confidence = 1.0 - np.exp(-len(core) / 20.0)

        # Calculating relative variability:
        # A region with tightly clustered scores has more stability compared to
        # a region with more scattered scores.
        relative_region_std = score_std / max(
            abs(mean_score),
            1e-9,
        )

        region_stability = np.exp(-relative_region_std)

        # Make sure the score is between 0 and 1.
        region_stability = np.clip(
            region_stability,
            0.0,
            1.0,
        )

        density_value = mean_local_density

        #####################
        # REGION ROBUSTNESS #
        #####################

        # Strategy_Score already contains Evidence, Trade_Confidence, Open_Confidence
        # and strategy-level Stability.
        #
        # Therefore we DO NOT multiply Evidence into the region robustness a second time.
        #
        # Region robustness adds only:
        # - confidence that there are enough nearby CORE strategies
        # - stability of the scores inside this region
        # - density confidence, added after all regions are built
        robustness_base = (
            core_score
            * (0.50 + 0.50 * size_confidence)
            * (0.50 + 0.50 * region_stability)
        )

        regions.append(
            {
                # ID OF THE REGION
                "Region": int(region_id),
                # COUNTS
                "Core_Count": len(core),
                "Strong_Count": len(strong),
                "Support_Count": len(support),
                "Total_Count": len(region),
                # BOUNDS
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
                # WEIGHTED CENTERS
                "SD_CENTER": sd_center,
                "GD_CENTER": gd_center,
                "GI_CENTER": gi_center,
                "MIN_MC_CENTER": min_mc_center,
                "MAX_MC_CENTER": max_mc_center,
                # SNAPPED CENTERS
                "CENTER_SD": sd_center_snapped,
                "CENTER_GD": gd_center_snapped,
                "CENTER_GI": gi_center_snapped,
                "CENTER_MIN_MC": min_mc_center_snapped,
                "CENTER_MAX_MC": max_mc_center_snapped,
                # DENSITY PEAK STRATEGY
                "PEAK_SD": peak_row["SD"],
                "PEAK_GD": peak_row["GD"],
                "PEAK_GI": peak_row["GI"],
                "PEAK_MIN_MC": int(peak_row["MIN_MC"]),
                "PEAK_MAX_MC": int(peak_row["MAX_MC"]),
                "Peak_Strategy_Score": peak_row["Strategy_Score"],
                # BEST INDIVIDUAL STRATEGY
                "BEST_SD": best_row["SD"],
                "BEST_GD": best_row["GD"],
                "BEST_GI": best_row["GI"],
                "BEST_MIN_MC": int(best_row["MIN_MC"]),
                "BEST_MAX_MC": int(best_row["MAX_MC"]),
                "Best_Strategy_Score": best_row["Strategy_Score"],
                # PERFORMANCE
                "Core_Score": core_score,
                "Mean_Score": mean_score,
                "Median_Score": median_score,
                "Score_STD": score_std,
                # DENSITY
                "Mean_Local_Density": mean_local_density,
                "Max_Local_Density": max_local_density,
                # CONFIDENCE
                "Size_Confidence": size_confidence,
                "Evidence": evidence,
                "Mean_Winner_Rate": mean_winner_rate,
                "Mean_Winner_Windows": mean_winner_windows,
                "Region_Stability": region_stability,
                # TRADE + OPEN POSITIONS
                "Trade_Confidence": trade_confidence,
                "Open_Confidence": open_confidence,
                "Mean_Trade_Count": mean_trade_count,
                "Mean_Open_Position_Rate": mean_open_position_rate,
                "Max_Open_Position_Rate": max_open_position_rate,
                # RAW ROBUSTNESS
                "_Robustness_Base": robustness_base,
                "_Density_Value": density_value,
            }
        )

    if len(regions) == 0:
        return pd.DataFrame()

    regions = pd.DataFrame(regions)

    ######################
    # DENSITY CONFIDENCE #
    ######################

    # Normalizing the density across the regions.
    density_min = regions["_Density_Value"].min()

    density_max = regions["_Density_Value"].max()

    if density_max > density_min:
        # Basically converts the density to:
        # 0 -> least dense region
        # 1 -> densest region
        regions["Density_Confidence"] = (regions["_Density_Value"] - density_min) / (
            density_max - density_min
        )
    else:
        regions["Density_Confidence"] = 1.0

    # Don't allow density to completely destroy a region's score.
    regions["Density_Confidence"] = 0.50 + 0.50 * regions["Density_Confidence"]

    ####################
    # FINAL ROBUSTNESS #
    ####################

    regions["Robustness"] = regions["_Robustness_Base"] * regions["Density_Confidence"]

    # Clean the temporary columns.
    regions = regions.drop(
        columns=[
            "_Robustness_Base",
            "_Density_Value",
        ]
    )

    # Sort based on Robustness, Core_Score and Core_Count.
    regions = regions.sort_values(
        [
            "Robustness",
            "Core_Score",
            "Core_Count",
        ],
        ascending=False,
        kind="mergesort",
    ).reset_index(drop=True)

    return regions


def FilterRegions(
    regions,
    min_core_points=3,
):
    """
    Filter any tiny regions.
    If any region has less than min_core_points CORE points we filter it out.
    """

    if len(regions) == 0:
        return regions
    regions = regions[regions["Core_Count"] >= min_core_points].copy()

    return regions.reset_index(drop=True)


def AddNextPhaseBounds(
    regions,
    Phase,
    padding_cells=REGION_PADDING_CELLS,
):
    """
    Adds padding around each promising region using the NEXT phase's
    grid resolution.

    Example:
        Coarse -> Detailed
            PARAM padding = 0.1 * padding_cells
            MC padding    = 3   * padding_cells

        Detailed -> Fine
            PARAM padding = 0.05 * padding_cells
            MC padding    = 1    * padding_cells

    The original region bounds remain untouched.
    """

    PHASE_ORDER = {
        "Coarse": "Detailed",
        "Detailed": "Fine",
        "Fine": None,
    }

    if len(regions) == 0:
        return regions.copy()

    if padding_cells < 0:
        raise ValueError("padding_cells cannot be negative.")

    next_phase = PHASE_ORDER.get(Phase)

    # Fine has no next analysis phase.
    # Keep its bounds unchanged if this function is accidentally called.
    if next_phase is None:
        return regions.copy()

    next_config = GetPhaseConfig(next_phase)

    param_step = next_config["PARAM_STEP"]
    mc_step = next_config["MC_STEP"]

    param_padding = param_step * padding_cells
    mc_padding = mc_step * padding_cells

    param_decimals = GetStepDecimals(param_step)

    result = regions.copy()

    # ========================================================
    # SD / GD / GI
    # ========================================================

    for parameter in [
        "SD",
        "GD",
        "GI",
    ]:
        lower_limit, upper_limit = PARAMETER_LIMITS[parameter]
        lower = result[f"{parameter}_MIN"].astype(float) - param_padding
        upper = result[f"{parameter}_MAX"].astype(float) + param_padding

        lower = np.maximum(
            lower,
            lower_limit,
        )
        upper = np.minimum(
            upper,
            upper_limit,
        )

        # Snap OUTWARDS to the next phase grid.
        lower_grid = np.floor(lower / param_step + 1e-12).astype(np.int64)
        upper_grid = np.ceil(upper / param_step - 1e-12).astype(np.int64)

        result[f"NEXT_{parameter}_MIN"] = np.round(
            lower_grid * param_step,
            param_decimals,
        )
        result[f"NEXT_{parameter}_MAX"] = np.round(
            upper_grid * param_step,
            param_decimals,
        )

    for parameter in [
        "MIN_MC",
        "MAX_MC",
    ]:
        lower_limit, upper_limit = PARAMETER_LIMITS[parameter]
        lower = result[f"{parameter}_MIN"].astype(int) - mc_padding
        upper = result[f"{parameter}_MAX"].astype(int) + mc_padding

        lower = np.maximum(
            lower,
            lower_limit,
        )
        upper = np.minimum(
            upper,
            upper_limit,
        )

        # Again snap outwards to the next phase grid.
        lower_grid = np.floor(lower / mc_step).astype(np.int64)
        upper_grid = np.ceil(upper / mc_step).astype(np.int64)
        result[f"NEXT_{parameter}_MIN"] = (lower_grid * mc_step).astype(np.int64)
        result[f"NEXT_{parameter}_MAX"] = (upper_grid * mc_step).astype(np.int64)

    return result


def FindPromisingRegions5D(
    strategies,
    Phase,
    top_n=10,
):
    """
    This function represents the entire 5D density pipeline wrapped inside one function.
    """

    if top_n <= 0:
        raise ValueError("top_n must be greater than 0.")

    # Get the config for the current phase.
    config = GetPhaseConfig(Phase)

    # Normalizing data.
    data = AddGridCoordinates(
        strategies,
        Phase,
    )

    print()
    print("=" * 60)
    print("GRID CONFIGURATION")
    print("=" * 60)
    print(f"Phase               : " f"{Phase}")
    print(f"Parameter step      : " f"{config['PARAM_STEP']}")
    print(f"MC step             : " f"{config['MC_STEP']}")
    print(f"Density radius      : " f"{config['DENSITY_RADIUS']}")
    print(f"Max region distance : " f"{config['MAX_REGION_DISTANCE']}")
    print(f"Total points        : " f"{len(data):,}")
    print("=" * 60)

    # Find CORE, STRONG, SUPPORT and WEAK points.
    data = ClassifyStrength(data)

    # Density of each cell.
    data = CalculateLocalDensity(
        data,
        Phase,
    )

    # Find all of the peaks.
    peaks = FindDensityPeaks(
        data,
        min_peak_distance=3,
    )
    if len(peaks) == 0:
        print("No density peaks found.")
        return pd.DataFrame()

    # Assign CORE points to their respective peaks.
    assignments = AssignCoreToPeaks(
        data,
        peaks,
        Phase,
    )

    # Assign STRONG + SUPPORT points to their respective peaks.
    assignments = AttachStrongSupport(
        data,
        assignments,
        peaks,
        Phase,
    )

    # Build the respective regions.
    regions = BuildRegions(
        data,
        assignments,
        peaks,
        Phase,
    )

    # Filter regions with less than min_core_points CORE cells.
    regions = FilterRegions(
        regions,
        min_core_points=3,
    )

    if len(regions) == 0:
        return pd.DataFrame()

    return regions.head(top_n).copy()


def LoadPhaseResults(
    Phase,
    analysis_root="AnalysisResults",
    window_ids=None,
):
    """
    Loads only files belonging exactly to the requested Phase.

    Window_ID is rebuilt from the containing window folder so an old or duplicated Batch_ID
    cannot accidentally become extra historical evidence.
    """

    analysis_root = Path(analysis_root)
    if not analysis_root.exists():
        raise FileNotFoundError(
            f"Analysis results folder does not exist: {analysis_root}"
        )
    phase_pattern = re.compile(rf"^{re.escape(Phase)}\d+\.parquet$")
    allowed_windows = None

    if window_ids is not None:
        allowed_windows = {str(window) for window in window_ids}
        if len(allowed_windows) == 0:
            raise ValueError("window_ids was provided but it is empty.")

    all_results = []
    tested_windows = set()
    file_count = 0
    for path in analysis_root.rglob("*.parquet"):
        if not phase_pattern.match(path.name):
            continue

        window_id = path.parent.name
        if allowed_windows is not None and window_id not in allowed_windows:
            continue
        tested_windows.add(window_id)
        table = pq.read_table(path)
        data = table.to_pandas()
        file_count += 1

        # Empty winner files still count as a tested historical window,
        # but naturally contribute no winning strategy rows.
        if len(data) == 0:
            continue

        # The folder name is the authoritative Window_ID.
        data["Window_ID"] = window_id
        data["_SOURCE_FILE"] = str(path)
        all_results.append(data)

    if file_count == 0:
        raise ValueError(f"No {Phase} result files were found in {analysis_root}.")
    if len(tested_windows) == 0:
        raise ValueError(f"No historical windows were found for phase {Phase}.")
    if len(all_results) == 0:
        raise ValueError(
            f"{file_count} {Phase} result files were found, but none contained profitable winner rows."
        )

    data = pd.concat(
        all_results,
        ignore_index=True,
    )
    return (
        data,
        tested_windows,
        file_count,
    )


def DeduplicateWindowStrategies(
    data,
    Phase,
):
    """
    Guarantees that one exact strategy contributes at most one observation per historical window.

    This is required because two overlapping promising regions can test the same parameter
    combination in the same window and save it in different Batch files.
    """

    data = NormalizeStrategyValues(
        data,
        Phase,
    )
    duplicate_columns = [
        "Window_ID",
        *STRATEGY_COLUMNS,
    ]
    duplicated = data.duplicated(
        subset=duplicate_columns,
        keep=False,
    )
    duplicated_rows = int(duplicated.sum())
    before = len(data)

    # Sort by Batch_ID when available only to make the retained duplicate deterministic.
    sort_columns = [
        "Window_ID",
        *STRATEGY_COLUMNS,
    ]
    if "Batch_ID" in data.columns:
        sort_columns.append("Batch_ID")

    data = data.sort_values(
        sort_columns,
        kind="mergesort",
    )
    data = data.drop_duplicates(
        subset=duplicate_columns,
        keep="first",
    ).copy()
    removed = before - len(data)

    print()
    print("=" * 60)
    print("SAME-WINDOW DEDUPLICATION")
    print("=" * 60)
    print(f"Rows involved in duplicates : " f"{duplicated_rows:,}")
    print(f"Duplicate rows removed       : " f"{removed:,}")
    print(f"Unique winner rows           : " f"{len(data):,}")
    print("=" * 60)

    return data


def GroupStrategies(
    data,
    tested_window_count,
):
    """
    Groups the winner rows by the exact 5D strategy and calculates all statistics
    needed by ScoreStrategies.
    """

    if tested_window_count <= 0:
        raise ValueError("tested_window_count must be greater than 0.")

    grouped = data.groupby(
        STRATEGY_COLUMNS,
        as_index=False,
    ).agg(
        Mean_Profit=(
            "Average_Profit",
            "mean",
        ),
        Median_Profit=(
            "Average_Profit",
            "median",
        ),
        Min_Profit=(
            "Average_Profit",
            "min",
        ),
        Max_Profit=(
            "Average_Profit",
            "max",
        ),
        Std_Profit=(
            "Average_Profit",
            "std",
        ),
        Profit_P25=(
            "Average_Profit",
            lambda x: np.percentile(
                x,
                25,
            ),
        ),
        # -------------------------
        # WINDOW EVIDENCE
        # -------------------------
        Winner_Windows=(
            "Window_ID",
            "nunique",
        ),
        # -------------------------
        # POSITION STATISTICS
        # -------------------------
        Mean_Open_Position_Rate=(
            "Open_Position_Rate",
            "mean",
        ),
        Max_Open_Position_Rate=(
            "Open_Position_Rate",
            "max",
        ),
        # -------------------------
        # TRADE STATISTICS
        # -------------------------
        Mean_Trade_Count=(
            "Total_Trade_Count",
            "mean",
        ),
        Median_Trade_Count=(
            "Total_Trade_Count",
            "median",
        ),
        Total_Trade_Count=(
            "Total_Trade_Count",
            "sum",
        ),
    )

    grouped["Tested_Windows"] = int(tested_window_count)
    grouped["Winner_Rate"] = grouped["Winner_Windows"] / grouped["Tested_Windows"]
    grouped["Count"] = grouped["Winner_Windows"]

    return grouped


def ResultBias(
    Phase,
    top_n=10,
    analysis_root="AnalysisResults",
    window_ids=None,
    region_padding_cells=REGION_PADDING_CELLS,
):
    """
    Loads all winner results for a phase, removes duplicated same-window strategies,
    scores recurring strategies and finds the strongest 5D regions.

    window_ids can optionally be supplied by StartFullAnalysis so only the exact windows
    belonging to the current experiment are included.
    """

    GetPhaseConfig(Phase)

    if top_n <= 0:
        raise ValueError("top_n must be greater than 0.")

    print()
    print("=" * 60)
    print(f"Getting results for phase: " f"{Phase}")
    print("=" * 60)

    ######################
    # LOAD PHASE RESULTS #
    ######################

    df, tested_windows, file_count = LoadPhaseResults(
        Phase=Phase,
        analysis_root=analysis_root,
        window_ids=window_ids,
    )

    print(f"Found {file_count:,} matching files.")
    print(f"Found {len(tested_windows):,} tested historical windows.")
    print(f"Loaded {len(df):,} profitable winner rows before deduplication.")

    ####################
    # VALIDATE COLUMNS #
    ####################

    required_columns = [
        *STRATEGY_COLUMNS,
        "Window_ID",
        "Average_Profit",
        "Open_Position_Rate",
        "Total_Trade_Count",
    ]
    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]
    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    ################
    # CLEAN VALUES #
    ################

    numeric_columns = [
        *STRATEGY_COLUMNS,
        "Average_Profit",
        "Open_Position_Rate",
        "Total_Trade_Count",
    ]
    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )
    df = df.dropna(
        subset=[
            *numeric_columns,
            "Window_ID",
        ]
    ).copy()

    # Safety check for Market Crash Parameters.
    df = df[df["MIN_MC"] <= df["MAX_MC"]].copy()

    # HistoricalAnalysis only stores profitable winner rows.
    # Keep the same invariant here even if an old/manual file is mixed into the folder.
    df = df[df["Average_Profit"] > 0.0].copy()
    if len(df) == 0:
        raise ValueError(f"No valid profitable {Phase} rows remained after cleaning.")

    #############################
    # SAME-WINDOW DEDUPLICATION #
    #############################

    df = DeduplicateWindowStrategies(
        df,
        Phase,
    )

    ####################
    # GROUP STRATEGIES #
    ####################

    grouped = GroupStrategies(
        df,
        tested_window_count=len(tested_windows),
    )
    print("Unique SD/GD/GI/MIN_MC/MAX_MC " f"strategies: {len(grouped):,}")

    ####################
    # SCORE STRATEGIES #
    ####################

    grouped = ScoreStrategies(grouped)
    grouped = grouped.sort_values(
        "Strategy_Score",
        ascending=False,
        kind="mergesort",
    ).reset_index(drop=True)

    print()
    print("=" * 60)
    print("STRATEGY SCORE DISTRIBUTION")
    print("=" * 60)
    print(f"Best score       : " f"{grouped['Strategy_Score'].max():.6f}")
    print(f"Median score     : " f"{grouped['Strategy_Score'].median():.6f}")
    print(f"P90 score        : " f"{grouped['Strategy_Score'].quantile(0.90):.6f}")
    print(f"P95 score        : " f"{grouped['Strategy_Score'].quantile(0.95):.6f}")
    print(f"P98 score        : " f"{grouped['Strategy_Score'].quantile(0.98):.6f}")
    print(f"Best winner rate : " f"{grouped['Winner_Rate'].max() * 100.0:.2f}%")
    print("=" * 60)

    ##############################
    # FIND PROMISING 5D REGIONS #
    ##############################

    regions = FindPromisingRegions5D(
        strategies=grouped,
        Phase=Phase,
        top_n=top_n,
    )
    if len(regions) == 0:
        print()
        print("No sufficiently strong regions found.")
        return []

    #################################
    # ADD NEXT PHASE SEARCH PADDING #
    #################################

    regions = AddNextPhaseBounds(
        regions,
        Phase,
        padding_cells=region_padding_cells,
    )

    ###################
    # DISPLAY REGIONS #
    ###################

    print()
    print("=" * 190)
    print("PROMISING 5D DENSITY REGIONS")
    print("=" * 190)

    display_columns = [
        "Region",
        "Core_Count",
        "Strong_Count",
        "Support_Count",
        "SD_MIN",
        "SD_MAX",
        "GD_MIN",
        "GD_MAX",
        "GI_MIN",
        "GI_MAX",
        "MIN_MC_MIN",
        "MIN_MC_MAX",
        "MAX_MC_MIN",
        "MAX_MC_MAX",
        "PEAK_SD",
        "PEAK_GD",
        "PEAK_GI",
        "PEAK_MIN_MC",
        "PEAK_MAX_MC",
        "BEST_SD",
        "BEST_GD",
        "BEST_GI",
        "BEST_MIN_MC",
        "BEST_MAX_MC",
        "CENTER_SD",
        "CENTER_GD",
        "CENTER_GI",
        "CENTER_MIN_MC",
        "CENTER_MAX_MC",
        "Core_Score",
        "Mean_Local_Density",
        "Size_Confidence",
        "Mean_Winner_Rate",
        "Evidence",
        "Region_Stability",
        "Mean_Trade_Count",
        "Trade_Confidence",
        "Open_Confidence",
        "Mean_Open_Position_Rate",
        "Max_Open_Position_Rate",
        "Density_Confidence",
        "Robustness",
    ]
    print(regions[display_columns].to_string(index=False))
    print("=" * 190)

    ################
    # SAVE REGIONS #
    ################

    temp_folder = Path("TempFiles")
    temp_folder.mkdir(
        parents=True,
        exist_ok=True,
    )
    output_path = temp_folder / f"{Phase}_PromisingRegions5D.parquet"
    regions.to_parquet(
        output_path,
        index=False,
    )

    print()
    print("Saved regions to:")
    print(output_path)

    ########################################
    # RETURN ONLY WHAT THE NEXT PHASE NEEDS #
    ########################################

    results = (
        regions[
            [
                "Region",
                "NEXT_SD_MIN",
                "NEXT_SD_MAX",
                "NEXT_GD_MIN",
                "NEXT_GD_MAX",
                "NEXT_GI_MIN",
                "NEXT_GI_MAX",
                "NEXT_MIN_MC_MIN",
                "NEXT_MIN_MC_MAX",
                "NEXT_MAX_MC_MIN",
                "NEXT_MAX_MC_MAX",
            ]
        ]
        .rename(
            columns={
                "NEXT_SD_MIN": "SD_Min",
                "NEXT_SD_MAX": "SD_Max",
                "NEXT_GD_MIN": "GD_Min",
                "NEXT_GD_MAX": "GD_Max",
                "NEXT_GI_MIN": "GI_Min",
                "NEXT_GI_MAX": "GI_Max",
                "NEXT_MIN_MC_MIN": "MIN_MC_Min",
                "NEXT_MIN_MC_MAX": "MIN_MC_Max",
                "NEXT_MAX_MC_MIN": "MAX_MC_Min",
                "NEXT_MAX_MC_MAX": "MAX_MC_Max",
            }
        )
        .to_dict("records")
    )

    return results


if __name__ == "__main__":
    ResultBias(
        "Detailed",
        100,
    )
