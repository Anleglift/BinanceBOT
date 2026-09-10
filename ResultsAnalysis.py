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
    - Profit_P25 ( Top 25% of those strategies )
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

    # Prevents the situation where there is only one grouped point and the stability would skyrocket.
    SAMPLE_CONFIDENCE_TARGET = 5.0
    grouped["Sample_Confidence"] = 1.0 - np.exp(
        -grouped["Count"] / SAMPLE_CONFIDENCE_TARGET
    )
    grouped["Adjusted_Stability"] = grouped["Stability"] * grouped["Sample_Confidence"]

    ############
    # EVIDENCE #
    ############

    # We don't want a strategy that has appeared across multiple windows to dominate everything, so we use logarithmic scaling.
    max_count = grouped["Count"].max()
    if max_count > 0:
        grouped["Evidence"] = np.log1p(grouped["Count"]) / np.log1p(max_count)
    else:
        grouped["Evidence"] = 0.0

    ##################
    # TRADE EVIDENCE #
    ##################

    TRADE_EVIDENCE_TARGET = 20.0

    grouped["Trade_Evidence"] = 1.0 - np.exp(
        -grouped["Mean_Trade_Count"] / TRADE_EVIDENCE_TARGET
    )
    grouped["Trade_Evidence"] = grouped["Trade_Evidence"].clip(0, 1)

    ############
    # OPENNESS #
    ############

    OPEN_FREE_THRESHOLD = 0.50
    OPEN_MAX_PENALTY = 0.15

    excess_openness = np.clip(
        (grouped["Mean_Open_Position_Rate"] / 100 - OPEN_FREE_THRESHOLD)
        / (1.0 - OPEN_FREE_THRESHOLD),
        0.0,
        1.0,
    )
    grouped["Open_Confidence"] = 1.0 - OPEN_MAX_PENALTY * excess_openness

    ###############
    # FINAL SCORE #
    ###############

    # Strategy_Score = Profit_Quality * ( 0.60 + 40% of Stability) * ( 0.50 + 50% of Evidence )
    # Stability can diminish the Quality only by a maximum of 40%
    # Evidence can diminish the Quality only by a maximum of 50%
    grouped["Strategy_Score"] = (
        grouped["Profit_Quality"]
        * grouped["Open_Confidence"]
        * (0.60 + 0.40 * grouped["Adjusted_Stability"])
        * (0.50 + 0.50 * grouped["Evidence"])
        * (0.90 + 0.10 * grouped["Trade_Evidence"])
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
    """This function classifies each cell to one of the following types:
    - CORE
    - Strong
    - Support
    - Weak
    """

    data = data.copy()
    scores = data[score_column]

    # The thresholds for the types:
    # - Top 2% for CORE
    # - Top 5% for Strong
    # - Top 10% for Support
    core_threshold = scores.quantile(0.98)
    strong_threshold = scores.quantile(0.95)
    support_threshold = scores.quantile(0.90)

    # Attributing based on their scores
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


def CalculateLocalDensity(
    data,
    Phase,
):
    """This function calculates the local density of the given CORE points."""

    # Get the radius for the given Phase.
    config = GetPhaseConfig(Phase)
    radius = config["DENSITY_RADIUS"]

    data = data.copy()

    # We throw away everything except the CORE strategies.
    core = data[data["Strength"] == "CORE"].copy()
    core_cells = set(core["_CELL"])

    # We assign each CORE cell, it's calculated Strategy Score
    core_scores = dict(
        zip(
            core["_CELL"],
            core["Strategy_Score"],
        )
    )

    print("Calculating local density " f"for {len(core_cells):,} CORE points...")

    # We go through each CORE cell and calculate the Chebyshev distance between them and the other CORE cells.
    densities = {}
    for cell in core_cells:
        density = 0.0
        for other_cell in core_cells:

            distance = GridDistance(
                cell,
                other_cell,
            )

            # If the distance is within the radius, then the other's CORE cell score will contribute more to the density.
            if distance <= radius:
                score = core_scores[other_cell]
                weight = 1.0 / (1.0 + distance)
                density += score * weight
        densities[cell] = density

    # We map the densities detected for each CORE cell
    # If a cell has a bigger density it means it is more tightly packed with other core cells nearby.
    data["Local_Density"] = data["_CELL"].map(densities).fillna(0.0)

    return data


def FindDensityPeaks(
    data,
    min_peak_distance=3,
):
    """This function finds the areas where most CORE cells are most tightly packed together."""
    core = data[data["Strength"] == "CORE"].copy()
    core = core.sort_values(
        [
            "Local_Density",
            "Strategy_Score",
        ],
        ascending=False,
    )

    peaks = []
    for _, row in core.iterrows():
        cell = row["_CELL"]
        too_close = False

        # We calculate the Manhattan Distance for each cell and the selected peak, if they are too close it does not become a peak.
        for peak in peaks:
            distance = ManhattanDistance(
                cell,
                peak,
            )
            if distance < min_peak_distance:
                too_close = True
                break

        # If the CORE cell is not too close to a peak it becomes a peak
        if not too_close:
            peaks.append(cell)

    print(f"Density peaks found: " f"{len(peaks):,}")
    return peaks


def AssignCoreToPeaks(
    data,
    peaks,
    Phase,
):
    """Assign each CORE cell to it's nearest peak, using Manhattan distance"""

    # Get the maximum distance between a cell and a peak and all the CORE cells.
    config = GetPhaseConfig(Phase)
    max_distance = config["MAX_REGION_DISTANCE"]
    data = data.copy()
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

        # If the best_distance found is smaller than the maximum allowed distance, we assign that CORE cell to that peak.
        if best_distance <= max_distance:
            assignments[cell] = best_peak

    return assignments


def AttachStrongSupport(
    data,
    assignments,
    peaks,
    Phase,
):
    """Attach Strong and Support cells to their nearest peaks."""

    # Get the config for that Phase
    config = GetPhaseConfig(Phase)
    max_distance = config["MAX_REGION_DISTANCE"]
    data = data.copy()

    # We discard all Weak points
    candidates = data[
        data["Strength"].isin(
            [
                "CORE",
                "STRONG",
                "SUPPORT",
            ]
        )
    ].copy()

    # We sort depending on strength, CORE gets priority, then Strong and finally Support.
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

    # Assign all leftover points
    for _, row in candidates.iterrows():

        # If cell already has been assigned, skip.
        cell = row["_CELL"]
        if cell in assignments:
            continue

        # The same ideea behind the AssignCoreToPeaks function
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

        # Support points get a slightly larger distance.
        if row["Strength"] == "SUPPORT":
            allowed_distance += 1

        if best_distance <= allowed_distance:
            assignments[cell] = best_peak

    return assignments


def BuildRegions(
    data,
    assignments,
):
    """We start buidling the regions and assigning important statistics to them"""

    # We get all of the Regions
    data = data.copy()
    data["Region"] = data["_CELL"].map(assignments)

    # Get rid of everything that does not belong to any region
    region_data = data[data["Region"].notna()].copy()
    if len(region_data) == 0:
        return pd.DataFrame()
    region_data["Region"] = region_data["Region"].astype(int)

    regions = []
    for region_id, region in region_data.groupby("Region"):

        # All of the CORE cells from that region
        core = region[region["Strength"] == "CORE"]

        # ALL of the Strong + CORE cells from that region
        strong = region[
            region["Strength"].isin(
                [
                    "CORE",
                    "STRONG",
                ]
            )
        ]

        # ALL of the Strong + CORE + Support cells from that region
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

        # The strongest strategy will have the greatest influence on the center
        weights = region["Strategy_Score"].to_numpy(dtype=float)
        weights = weights - weights.min() + 1e-9

        # Get all of the centers for the Parameters, not necessarily the best parameter, purely statistics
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
        mean_score = region["Strategy_Score"].mean()
        median_score = region["Strategy_Score"].median()
        score_std = region["Strategy_Score"].std()
        if pd.isna(score_std):
            score_std = 0.0
        evidence = region["Evidence"].mean()

        # Statistics for Trade and Open positions
        trade_evidence = region["Trade_Evidence"].mean()
        mean_trade_count = region["Mean_Trade_Count"].mean()
        mean_open_position_rate = region["Mean_Open_Position_Rate"].mean()
        max_open_position_rate = region["Max_Open_Position_Rate"].max()

        # Saturating function = 2 points are much less convincing than 20, but 2,000 points should not receive 1,000x
        size_confidence = 1.0 - np.exp(-len(core) / 20.0)

        # Calculating relative variability -> A region with tightly clustered scores
        # has more stability compared to a region with more scattered scores.
        relative_region_std = score_std / max(abs(mean_score), 1e-9)
        region_stability = np.exp(-relative_region_std)

        # Make sure the score is between 0 and 1
        region_stability = np.clip(
            region_stability,
            0,
            1,
        )

        density_value = mean_local_density

        # The robustness calculation goes as follows:
        # Mean of ALL the CORE strategy scores
        # A range from 0.5 -> 1.0 depending on size_confidence
        # A range from 0.5 -> 1.0 depending on evidence
        # A range from 0.5 -> 1.0 depending on region_stability
        robustness_base = (
            core_score
            * (0.50 + 0.50 * size_confidence)
            * (0.50 + 0.50 * evidence)
            * (0.50 + 0.50 * region_stability)
        )

        regions.append(
            {
                # ID of the region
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
                # TRADE + OPEN POSITIONS
                "Trade_Evidence": trade_evidence,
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

    # Normalizing the density.
    density_min = regions["_Density_Value"].min()
    density_max = regions["_Density_Value"].max()
    if density_max > density_min:
        # Basically converts the density to 0 -> least dense region and 1 -> densest region.
        regions["Density_Confidence"] = (regions["_Density_Value"] - density_min) / (
            density_max - density_min
        )
    else:
        regions["Density_Confidence"] = 1.0

    # Don't allow density to completely destroy a region's score.
    regions["Density_Confidence"] = 0.50 + 0.50 * regions["Density_Confidence"]

    # Final Robustness
    regions["Robustness"] = regions["_Robustness_Base"] * regions["Density_Confidence"]

    # Clean the temporary collumns
    regions = regions.drop(
        columns=[
            "_Robustness_Base",
            "_Density_Value",
        ]
    )

    # Sort based on Robustness, Core_Score and Core_Count
    regions = regions.sort_values(
        [
            "Robustness",
            "Core_Score",
            "Core_Count",
        ],
        ascending=False,
    ).reset_index(drop=True)

    return regions


def FilterRegions(
    regions,
    min_core_points=3,
):
    """Filter any tiny regions, if any region has less than min_core_points CORE points we filter it out"""
    if len(regions) == 0:
        return regions
    regions = regions[regions["Core_Count"] >= min_core_points].copy()
    return regions.reset_index(drop=True)


def FindPromisingRegions5D(
    strategies,
    Phase,
    top_n=10,
):
    """This function represents the entire pipeline wrapped inside one function"""

    # Get the config for the current phase.
    config = GetPhaseConfig(Phase)

    # Normalizing data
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

    # Find CORE, Strong, Support and Weak points
    data = ClassifyStrength(data)

    # Density of each cell
    data = CalculateLocalDensity(
        data,
        Phase,
    )

    # Find all of the peaks
    peaks = FindDensityPeaks(
        data,
        min_peak_distance=3,
    )
    if len(peaks) == 0:
        print("No density peaks found.")
        return pd.DataFrame()

    # Assign CORE points to their respective peaks
    assignments = AssignCoreToPeaks(
        data,
        peaks,
        Phase,
    )

    # Assign Strong + Support points to their respective peaks
    assignments = AttachStrongSupport(
        data,
        assignments,
        peaks,
        Phase,
    )

    # Build the respective regions
    regions = BuildRegions(
        data,
        assignments,
    )

    # Filter regions with less than min_core_points CORE cells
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

    # Load data from all .parquet files.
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

    # Concatanate results
    df = pd.concat(
        all_results,
        ignore_index=True,
    )
    print(f"Loaded {len(df):,} profitable " f"result rows.")

    # Check if any required collumn is missing
    required_columns = STRATEGY_COLUMNS + [
        "Average_Profit",
        "Open_Position_Rate",
        "Total_Trade_Count",
    ]
    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]
    if missing_columns:
        raise ValueError(f"Missing columns: " f"{missing_columns}")

    # Safety check for Market Crash Parameters
    df = df[df["MIN_MC"] <= df["MAX_MC"]].copy()

    # Group Parameters by the Strategy Columns, with the added statistics based on Average_Profit.
    grouped = (
        df.groupby(STRATEGY_COLUMNS)
        .agg(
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
            Count=(
                "Average_Profit",
                "count",
            ),
            Profit_P25=(
                "Average_Profit",
                lambda x: np.percentile(x, 25),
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
        .reset_index()
    )
    print("Unique SD/GD/GI/MIN_MC/MAX_MC " f"strategies: {len(grouped):,}")

    # Calculate the Strategie's scores
    grouped = ScoreStrategies(grouped)
    grouped = grouped.sort_values(
        "Strategy_Score",
        ascending=False,
    ).reset_index(drop=True)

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

    # Find all of the promising regions of the given data points.
    regions = FindPromisingRegions5D(
        strategies=grouped,
        Phase=Phase,
        top_n=top_n,
    )
    if len(regions) == 0:
        print()
        print("No sufficiently strong regions found.")
        return []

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
        "Mean_Trade_Count",
        "Trade_Evidence",
        "Mean_Open_Position_Rate",
        "Max_Open_Position_Rate",
        "Density_Confidence",
        "Robustness",
    ]
    print(regions[display_columns].to_string(index=False))
    print("=" * 170)

    output_path = os.path.join(
        "TempFiles",
        f"{Phase}_PromisingRegions5D.parquet",
    )
    regions.to_parquet(
        output_path,
        index=False,
    )

    print()
    print("Saved regions to:")
    print(output_path)

    # Return only the data we need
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


if __name__ == "__main__":
    ResultBias("Coarse", 1000)
