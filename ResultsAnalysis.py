import pyarrow.parquet as pq
import pandas as pd
import numpy as np
import os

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
        "PARAM_STEP": 0.01,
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
# For example if SD = 2.3, then _SD_GRID = 23
#####################################################################################################

GRID_COLUMNS = [
    "_SD_GRID",
    "_GD_GRID",
    "_GI_GRID",
    "_MIN_MC_GRID",
    "_MAX_MC_GRID",
]


def GetPhaseConfig(Phase):
    """
    Returns the config for the current Phase of the Analysis, from PHASE_CONFIG.
    """
    if Phase not in PHASE_CONFIG:
        raise ValueError(f"Unknown Phase: {Phase}")

    return PHASE_CONFIG[Phase]


def ScoreStrategies(grouped):
    """
    Scores each strategy that has been extracted from the grouped {Phase}.parquet files that have been found.
    Each grouped point will have the following:
    - Mean_Profit
    - Median_Profit
    - Min_Profit
    - Max_Profit
    - Std_Profit ( The standard deviation of the Profit )
    - Count ( How many strategies have been grouped into that particular row )
    - Profit_P25
    """
    grouped = grouped.copy()

    # If a strategy appeared only one, it's Std will be NaN, we replace it with 0
    grouped["Std_Profit"] = grouped["Std_Profit"].fillna(0)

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

    # The stabilty is calculated using an exponential decay function Relative_STD = 0.0 --> Stability = 1.0
    # That basically means:
    # Low variation -> stability close to 1
    # High variation -> stability approaches 0
    grouped["Stability"] = np.exp(-grouped["Relative_STD"])

    # Guarantees the values stay between 0 and 1.
    grouped["Stability"] = grouped["Stability"].clip(0, 1)

    ############
    # EVIDENCE #
    ############

    # We don't want a strategy that has appeared across multiple windows to dominate everything, so we use logarithmic scaling.
    max_count = grouped["Count"].max()
    if max_count > 0:
        grouped["Evidence"] = np.log1p(grouped["Count"]) / np.log1p(max_count)
    else:
        grouped["Evidence"] = 0.0

    ###############
    # FINAL SCORE #
    ###############

    # Strategy_Score = Profit_Quality * ( 0.60 + 40% of Stability) * ( 0.50 + 50% of Evidence )
    # Stability can diminish the Quality only by a maximum of 40%
    # Evidence can diminish the Quality only by a maximum of 50%
    grouped["Strategy_Score"] = (
        grouped["Profit_Quality"]
        * (0.60 + 0.40 * grouped["Stability"])
        * (0.50 + 0.50 * grouped["Evidence"])
    )

    return grouped


def AddGridCoordinates(data, Phase):
    """Normalizing the data according to GRID_COLUMNS definiton"""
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
    data["_CELL"] = list(map(tuple, data[GRID_COLUMNS].to_numpy()))

    return data


def ClassifyStrength(
    data,
    score_column="Strategy_Score",
):

    data = data.copy()
    scores = data[score_column]

    # --------------------------------------------------------
    # THRESHOLDS
    # --------------------------------------------------------

    core_threshold = scores.quantile(0.98)

    strong_threshold = scores.quantile(0.95)

    support_threshold = scores.quantile(0.90)

    # --------------------------------------------------------
    # CLASSIFICATION
    # --------------------------------------------------------

    data["Strength"] = "WEAK"

    data.loc[scores >= support_threshold, "Strength"] = "SUPPORT"

    data.loc[scores >= strong_threshold, "Strength"] = "STRONG"

    data.loc[scores >= core_threshold, "Strength"] = "CORE"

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
    """Calculates the Chebyshev distance in a 5D grid, used for local density."""
    return max(abs(a - b) for a, b in zip(cell_a, cell_b))


def ManhattanDistance(cell_a, cell_b):
    """Calculates the Manhattan distance in a 5D grid, used for separating peaks and assigning regions."""
    return sum(abs(a - b) for a, b in zip(cell_a, cell_b))


# ============================================================
# CALCULATE LOCAL DENSITY
# ============================================================


def CalculateLocalDensity(
    data,
    Phase,
):
    """This function calculates the"""
    config = GetPhaseConfig(Phase)

    radius = config["DENSITY_RADIUS"]

    data = data.copy()

    # --------------------------------------------------------
    # ONLY CORE POINTS CREATE THE DENSITY LANDSCAPE
    # --------------------------------------------------------

    core = data[data["Strength"] == "CORE"].copy()

    core_cells = set(core["_CELL"])

    core_scores = dict(
        zip(
            core["_CELL"],
            core["Strategy_Score"],
        )
    )

    densities = {}

    # --------------------------------------------------------
    # FOR EVERY CORE POINT
    # --------------------------------------------------------

    print("Calculating local density " f"for {len(core_cells):,} CORE points...")

    for cell in core_cells:

        density = 0.0

        # ----------------------------------------------------
        # We check every CORE cell.
        #
        # This could eventually be optimized further using
        # spatial indexing if needed, but 3,000-10,000 CORE
        # points is usually manageable.
        # ----------------------------------------------------

        for other_cell in core_cells:

            distance = GridDistance(
                cell,
                other_cell,
            )

            if distance <= radius:

                # ------------------------------------------------
                # Nearby high-scoring strategies contribute more.
                # ------------------------------------------------

                score = core_scores[other_cell]

                # Closer points contribute slightly more.
                weight = 1.0 / (1.0 + distance)

                density += score * weight

        densities[cell] = density

    data["Local_Density"] = data["_CELL"].map(densities).fillna(0.0)

    return data


# ============================================================
# FIND LOCAL DENSITY PEAKS
# ============================================================


def FindDensityPeaks(
    data,
    min_peak_distance=3,
):

    core = data[data["Strength"] == "CORE"].copy()

    core = core.sort_values(
        [
            "Local_Density",
            "Strategy_Score",
        ],
        ascending=False,
    )

    peaks = []

    # --------------------------------------------------------
    # NON-MAXIMUM SUPPRESSION
    # --------------------------------------------------------
    #
    # If two density peaks are very close together,
    # we keep only the strongest one.
    #
    # This prevents creating 50 regions inside the same
    # dense area.
    # --------------------------------------------------------

    for _, row in core.iterrows():

        cell = row["_CELL"]

        too_close = False

        for peak in peaks:

            distance = ManhattanDistance(
                cell,
                peak,
            )

            if distance < min_peak_distance:

                too_close = True

                break

        if not too_close:

            peaks.append(cell)

    print(f"Density peaks found: " f"{len(peaks):,}")

    return peaks


# ============================================================
# ASSIGN CORE POINTS TO DENSITY PEAKS
# ============================================================


def AssignCoreToPeaks(
    data,
    peaks,
    Phase,
):

    config = GetPhaseConfig(Phase)

    max_distance = config["MAX_REGION_DISTANCE"]

    data = data.copy()

    core = data[data["Strength"] == "CORE"]

    assignments = {}

    # --------------------------------------------------------
    # ASSIGN EACH CORE POINT TO THE NEAREST PEAK
    # --------------------------------------------------------

    for _, row in core.iterrows():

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

        if best_distance <= max_distance:

            assignments[cell] = best_peak

    return assignments


# ============================================================
# ATTACH STRONG AND SUPPORT POINTS
# ============================================================


def AttachStrongSupport(
    data,
    assignments,
    peaks,
    Phase,
):

    config = GetPhaseConfig(Phase)

    max_distance = config["MAX_REGION_DISTANCE"]

    data = data.copy()

    # --------------------------------------------------------
    # CORE / STRONG / SUPPORT ONLY
    # --------------------------------------------------------

    candidates = data[
        data["Strength"].isin(
            [
                "CORE",
                "STRONG",
                "SUPPORT",
            ]
        )
    ].copy()

    # --------------------------------------------------------
    # SORT BY STRENGTH
    # --------------------------------------------------------

    strength_order = {
        "CORE": 3,
        "STRONG": 2,
        "SUPPORT": 1,
    }

    candidates["_ORDER"] = candidates["Strength"].map(strength_order)

    candidates = candidates.sort_values(
        "_ORDER",
        ascending=False,
    )

    # --------------------------------------------------------
    # ASSIGN NON-CORE POINTS TO NEAREST PEAK
    # --------------------------------------------------------

    for _, row in candidates.iterrows():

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

        # ----------------------------------------------------
        # SUPPORT POINTS GET A SLIGHTLY LARGER RANGE.
        # ----------------------------------------------------

        allowed_distance = max_distance

        if row["Strength"] == "SUPPORT":

            allowed_distance += 1

        if best_distance <= allowed_distance:

            assignments[cell] = best_peak

    return assignments


# ============================================================
# BUILD REGION STATISTICS
# ============================================================


def BuildRegions(
    data,
    assignments,
):

    data = data.copy()

    data["Region"] = data["_CELL"].map(assignments)

    region_data = data[data["Region"].notna()].copy()

    if len(region_data) == 0:

        return pd.DataFrame()

    region_data["Region"] = region_data["Region"].astype(int)

    regions = []

    # ========================================================
    # PROCESS EACH REGION
    # ========================================================

    for region_id, region in region_data.groupby("Region"):

        core = region[region["Strength"] == "CORE"]

        strong = region[
            region["Strength"].isin(
                [
                    "CORE",
                    "STRONG",
                ]
            )
        ]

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

        # ----------------------------------------------------
        # WEIGHTED CENTER
        # ----------------------------------------------------

        weights = region["Strategy_Score"].to_numpy(dtype=float)

        weights = weights - weights.min() + 1e-9

        # ----------------------------------------------------
        # CENTER
        # ----------------------------------------------------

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

        # ----------------------------------------------------
        # PERFORMANCE
        # ----------------------------------------------------

        core_score = core["Strategy_Score"].mean()

        mean_score = region["Strategy_Score"].mean()

        median_score = region["Strategy_Score"].median()

        score_std = region["Strategy_Score"].std()

        if pd.isna(score_std):

            score_std = 0.0

        # ----------------------------------------------------
        # LOCAL DENSITY
        # ----------------------------------------------------

        mean_local_density = core["Local_Density"].mean()

        max_local_density = core["Local_Density"].max()

        # ----------------------------------------------------
        # EVIDENCE
        # ----------------------------------------------------

        evidence = region["Evidence"].mean()

        # ----------------------------------------------------
        # REGION SIZE CONFIDENCE
        # ----------------------------------------------------
        #
        # Saturating function.
        #
        # 2 points are much less convincing than 20.
        #
        # But 2,000 points should not receive 1,000x
        # the reward of 2 points.
        # ----------------------------------------------------

        size_confidence = 1.0 - np.exp(-len(core) / 20.0)

        # ----------------------------------------------------
        # STABILITY
        # ----------------------------------------------------

        relative_region_std = score_std / max(abs(mean_score), 1e-9)

        region_stability = np.exp(-relative_region_std)

        region_stability = np.clip(
            region_stability,
            0,
            1,
        )

        # ----------------------------------------------------
        # DENSITY CONFIDENCE
        # ----------------------------------------------------
        #
        # This is intentionally NOT bounding-box occupancy.
        #
        # We compare local density relative to all regions
        # later.
        # ----------------------------------------------------

        # Temporarily store raw density.
        density_value = mean_local_density

        # ----------------------------------------------------
        # ROBUSTNESS BASE
        # ----------------------------------------------------

        robustness_base = (
            core_score
            * (0.50 + 0.50 * size_confidence)
            * (0.50 + 0.50 * evidence)
            * (0.50 + 0.50 * region_stability)
        )

        regions.append(
            {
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
                # CENTERS
                "SD_CENTER": sd_center,
                "GD_CENTER": gd_center,
                "GI_CENTER": gi_center,
                "MIN_MC_CENTER": min_mc_center,
                "MAX_MC_CENTER": max_mc_center,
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
                "Region_Stability": region_stability,
                # RAW ROBUSTNESS
                "_Robustness_Base": robustness_base,
                "_Density_Value": density_value,
            }
        )

    if len(regions) == 0:

        return pd.DataFrame()

    regions = pd.DataFrame(regions)

    # ========================================================
    # NORMALIZE LOCAL DENSITY BETWEEN REGIONS
    # ========================================================

    density_min = regions["_Density_Value"].min()

    density_max = regions["_Density_Value"].max()

    if density_max > density_min:

        regions["Density_Confidence"] = (regions["_Density_Value"] - density_min) / (
            density_max - density_min
        )

    else:

        regions["Density_Confidence"] = 1.0

    # Don't allow density to completely destroy a region's
    # score.

    regions["Density_Confidence"] = 0.50 + 0.50 * regions["Density_Confidence"]

    # ========================================================
    # FINAL ROBUSTNESS
    # ========================================================

    regions["Robustness"] = regions["_Robustness_Base"] * regions["Density_Confidence"]

    # ========================================================
    # CLEAN TEMPORARY COLUMNS
    # ========================================================

    regions = regions.drop(
        columns=[
            "_Robustness_Base",
            "_Density_Value",
        ]
    )

    # ========================================================
    # SORT
    # ========================================================

    regions = regions.sort_values(
        [
            "Robustness",
            "Core_Score",
            "Core_Count",
        ],
        ascending=False,
    ).reset_index(drop=True)

    return regions


# ============================================================
# FILTER TINY REGIONS
# ============================================================


def FilterRegions(
    regions,
    min_core_points=3,
):

    if len(regions) == 0:
        return regions

    regions = regions[regions["Core_Count"] >= min_core_points].copy()

    return regions.reset_index(drop=True)


# ============================================================
# FIND PROMISING 5D DENSITY REGIONS
# ============================================================


def FindPromisingRegions5D(
    strategies,
    Phase,
    top_n=10,
):

    config = GetPhaseConfig(Phase)

    # --------------------------------------------------------
    # GRID
    # --------------------------------------------------------

    data = AddGridCoordinates(
        strategies,
        Phase,
    )

    print()
    print("=" * 60)
    print("GRID CONFIGURATION")
    print("=" * 60)

    print(f"Phase          : {Phase}")

    print(f"Parameter step : " f"{config['PARAM_STEP']}")

    print(f"MC step        : " f"{config['MC_STEP']}")

    print(f"Density radius : " f"{config['DENSITY_RADIUS']}")

    print(f"Max region distance : " f"{config['MAX_REGION_DISTANCE']}")

    print(f"Total points   : " f"{len(data):,}")

    print("=" * 60)

    # --------------------------------------------------------
    # CLASSIFY
    # --------------------------------------------------------

    data = ClassifyStrength(data)

    # --------------------------------------------------------
    # LOCAL DENSITY
    # --------------------------------------------------------

    data = CalculateLocalDensity(
        data,
        Phase,
    )

    # --------------------------------------------------------
    # FIND PEAKS
    # --------------------------------------------------------

    peaks = FindDensityPeaks(
        data,
        min_peak_distance=3,
    )

    if len(peaks) == 0:

        print("No density peaks found.")

        return pd.DataFrame()

    # --------------------------------------------------------
    # ASSIGN CORE POINTS
    # --------------------------------------------------------

    assignments = AssignCoreToPeaks(
        data,
        peaks,
        Phase,
    )

    # --------------------------------------------------------
    # ATTACH STRONG / SUPPORT
    # --------------------------------------------------------

    assignments = AttachStrongSupport(
        data,
        assignments,
        peaks,
        Phase,
    )

    # --------------------------------------------------------
    # BUILD REGIONS
    # --------------------------------------------------------

    regions = BuildRegions(
        data,
        assignments,
    )

    # --------------------------------------------------------
    # FILTER
    # --------------------------------------------------------

    regions = FilterRegions(
        regions,
        min_core_points=3,
    )

    if len(regions) == 0:

        return pd.DataFrame()

    return regions.head(top_n)


def ResultBias(
    Phase,
    top_n=10,
):

    print()
    print("=" * 60)
    print(f"Getting results for phase: {Phase}")
    print("=" * 60)

    ################################################
    # LOAD ALL OF THE RESULTS FROM THE GIVEN PHASE #
    ################################################

    all_results = []
    file_count = 0
    for root, dirs, files in os.walk("AnalysisResults"):
        for file in files:
            if (
                Phase in file
                and file.endswith(".parquet")
                and "PromisingRegions" not in file
            ):
                path = os.path.join(
                    root,
                    file,
                )
                table = pq.read_table(path)
                df = table.to_pandas()
                all_results.append(df)
                file_count += 1
    if len(all_results) == 0:
        raise ValueError(f"No {Phase} result files were found.")
    print(f"Found {file_count:,} matching files.")

    ##################################
    # CONCATANATE ALL OF THE RESULTS #
    ##################################

    df = pd.concat(
        all_results,
        ignore_index=True,
    )
    print(f"Loaded {len(df):,} profitable " f"result rows.")

    ###################################################
    # CHECK IF ALL OF THE REQUIRED COLLUMNS ARE THERE #
    ###################################################

    required_columns = STRATEGY_COLUMNS + ["Average_Profit"]
    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]
    if missing_columns:
        raise ValueError(f"Missing columns: " f"{missing_columns}")

    ############################################
    # SAFETY CHECK FOR MARKET CRASH PARAMETERS #
    ############################################

    df = df[df["MIN_MC"] <= df["MAX_MC"]].copy()

    #################################
    # GROUP BY THE STRATEGY COLUMNS #
    #################################

    grouped = (
        df.groupby(STRATEGY_COLUMNS)["Average_Profit"]
        .agg(
            Mean_Profit="mean",
            Median_Profit="median",
            Min_Profit="min",
            Max_Profit="max",
            Std_Profit="std",
            Count="count",
            Profit_P25=lambda x: np.percentile(x, 25),
        )
        .reset_index()
    )

    print("Unique SD/GD/GI/MIN_MC/MAX_MC " f"strategies: {len(grouped):,}")

    # ========================================================
    # SCORE STRATEGIES
    # ========================================================

    grouped = ScoreStrategies(grouped)

    grouped = grouped.sort_values(
        "Strategy_Score",
        ascending=False,
    ).reset_index(drop=True)

    # ========================================================
    # SCORE DISTRIBUTION
    # ========================================================

    print()
    print("=" * 60)
    print("STRATEGY SCORE DISTRIBUTION")
    print("=" * 60)

    print(f"Best score   : " f"{grouped['Strategy_Score'].max():.6f}")

    print(f"Median score : " f"{grouped['Strategy_Score'].median():.6f}")

    print(f"P90 score    : " f"{grouped['Strategy_Score'].quantile(0.90):.6f}")

    print(f"P95 score    : " f"{grouped['Strategy_Score'].quantile(0.95):.6f}")

    print(f"P98 score    : " f"{grouped['Strategy_Score'].quantile(0.98):.6f}")

    print("=" * 60)

    # ========================================================
    # FIND DENSITY BASINS
    # ========================================================

    regions = FindPromisingRegions5D(
        strategies=grouped,
        Phase=Phase,
        top_n=top_n,
    )

    if len(regions) == 0:

        print()
        print("No sufficiently strong regions found.")

        return []

    # ========================================================
    # DISPLAY
    # ========================================================

    print()

    print("=" * 170)
    print("PROMISING 5D DENSITY REGIONS")
    print("=" * 170)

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
        "SD_CENTER",
        "GD_CENTER",
        "GI_CENTER",
        "MIN_MC_CENTER",
        "MAX_MC_CENTER",
        "Core_Score",
        "Mean_Local_Density",
        "Size_Confidence",
        "Evidence",
        "Region_Stability",
        "Density_Confidence",
        "Robustness",
    ]

    print(regions[display_columns].to_string(index=False))

    print("=" * 170)

    # ========================================================
    # SAVE
    # ========================================================

    output_path = os.path.join(
        "AnalysisResults",
        f"{Phase}_PromisingRegions5D.parquet",
    )

    regions.to_parquet(
        output_path,
        index=False,
    )

    print()
    print("Saved regions to:")
    print(output_path)

    # ========================================================
    # RETURN SIMPLIFIED RESULTS
    # ========================================================

    results = (
        regions[
            [
                "Region",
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
            ]
        ]
        .rename(
            columns={
                "SD_MIN": "SD_Min",
                "SD_MAX": "SD_Max",
                "GD_MIN": "GD_Min",
                "GD_MAX": "GD_Max",
                "GI_MIN": "GI_Min",
                "GI_MAX": "GI_Max",
                "MIN_MC_MIN": "MIN_MC_Min",
                "MIN_MC_MAX": "MIN_MC_Max",
                "MAX_MC_MIN": "MAX_MC_Min",
                "MAX_MC_MAX": "MAX_MC_Max",
            }
        )
        .to_dict("records")
    )

    return results


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    results = ResultBias(
        Phase="Coarse",
        top_n=10,
    )
