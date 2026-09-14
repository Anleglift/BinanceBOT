from ResultsAnalysis import ResultBias, GetPhaseConfig
from HistoricalAnalysis import AnalyzeWindow
from datetime import date, timedelta
from pathlib import Path
import pandas as pd
import hashlib
import shutil
import json
import math

PIPELINE_VERSION = "4"

DEFAULT_LATEST_WINDOW_END = "2026-08-19"
DEFAULT_ANALYSIS_ROOT = "AnalysisResults"

######################################## PHASE CONFIG ###############################################
# P_Step and MC_Div MUST match ResultsAnalysis.PHASE_CONFIG for the same phase.
#
# Top_Regions = Maximum number of promising 5D regions passed into the next phase.
# TOP_N       = Maximum number of profitable strategies retained per window / region batch.
#####################################################################################################

PHASES = {
    "Coarse": {
        "P_Step": 0.5,
        "MC_Div": 5,
        "Top_Regions": 15,
        "TOP_N": 100000,
    },
    "Detailed": {
        "P_Step": 0.1,
        "MC_Div": 3,
        "Top_Regions": 10,
        "TOP_N": 50000,
    },
    "Fine": {
        "P_Step": 0.05,
        "MC_Div": 1,
        "Top_Regions": 10,
        "TOP_N": 10000,
    },
}


######################################## INITIAL SEARCH REGION #####################################
# This is the complete parameter space scanned during the Coarse phase.
#####################################################################################################

INITIAL_REGION = {
    "Region": 0,
    "SD_Min": 0.0,
    "SD_Max": 10.0,
    "GD_Min": 0.0,
    "GD_Max": 10.0,
    "GI_Min": 0.0,
    "GI_Max": 10.0,
    "MIN_MC_Min": 0,
    "MIN_MC_Max": 30,
    "MAX_MC_Min": 0,
    "MAX_MC_Max": 30,
}


def ValidateInputs(
    windows,
    window_span,
    overlap,
    latest_window_end,
):
    """
    Validate the rolling-window configuration before starting an expensive analysis.
    """

    if windows <= 0:
        raise ValueError("windows must be greater than 0.")
    if window_span <= 0:
        raise ValueError("window_span must be greater than 0.")
    if overlap < 0:
        raise ValueError("overlap cannot be negative.")

    if overlap >= window_span:
        raise ValueError(
            "overlap must be smaller than window_span. "
            "Otherwise consecutive windows would not move backwards."
        )

    try:
        latest_end = date.fromisoformat(str(latest_window_end))
    except ValueError as error:
        raise ValueError("latest_window_end must follow YYYY-MM-DD.") from error

    return latest_end


def ValidatePhaseConfiguration():
    """
    Guarantees that the controller and ResultsAnalysis agree about the grid used by every phase.

    If these values disagree, ResultsAnalysis would map tested strategies to the wrong 5D cells.
    """

    for Phase, config in PHASES.items():
        results_config = GetPhaseConfig(Phase)

        if float(config["P_Step"]) != float(results_config["PARAM_STEP"]):
            raise ValueError(
                f"{Phase} P_Step mismatch: "
                f"StartFullAnalysis={config['P_Step']} "
                f"ResultsAnalysis={results_config['PARAM_STEP']}"
            )

        if int(config["MC_Div"]) != int(results_config["MC_STEP"]):
            raise ValueError(
                f"{Phase} MC_Div mismatch: "
                f"StartFullAnalysis={config['MC_Div']} "
                f"ResultsAnalysis={results_config['MC_STEP']}"
            )

        if config["Top_Regions"] <= 0:
            raise ValueError(f"{Phase} Top_Regions must be greater than 0.")

        if config["TOP_N"] <= 0:
            raise ValueError(f"{Phase} TOP_N must be greater than 0.")


def BuildWindowIDs(
    windows,
    window_span,
    overlap,
    latest_window_end,
):
    """
    Build the exact historical windows once.

    window_span is the number of calendar days INSIDE each window.
    overlap is the number of calendar days shared by neighboring windows.
    """

    latest_end = ValidateInputs(
        windows,
        window_span,
        overlap,
        latest_window_end,
    )

    window_shift = window_span - overlap

    window_ids = []
    for window_index in range(windows):
        end_date = latest_end - timedelta(days=window_index * window_shift)
        start_date = end_date - timedelta(days=window_span - 1)
        window_ids.append(f"S{start_date}E{end_date}")

    return window_ids


def BuildRunConfiguration(
    windows,
    window_span,
    overlap,
    latest_window_end,
    window_ids,
):
    """
    Build the configuration used to identify this complete analysis run.
    """

    return {
        "Pipeline_Version": PIPELINE_VERSION,
        "Windows": int(windows),
        "Window_Span": int(window_span),
        "Overlap": int(overlap),
        "Latest_Window_End": str(latest_window_end),
        "Window_IDs": list(window_ids),
        "Phases": PHASES,
        "Initial_Region": INITIAL_REGION,
    }


def BuildRunID(
    run_configuration,
):
    """
    Generates a deterministic Run_ID.

    Same configuration + same PIPELINE_VERSION -> same Run_ID -> resume existing work.
    Different configuration / version -> different Run_ID -> isolated results.
    """

    canonical = json.dumps(
        run_configuration,
        sort_keys=True,
        separators=(",", ":"),
    )

    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]

    return f"StrategySearch_" f"V{PIPELINE_VERSION}_" f"{digest}"


def InitializeRunFolder(
    analysis_root,
    run_id,
    run_configuration,
):
    """
    Creates the isolated result folder and validates its manifest.

    We never mix two configurations inside the same Run_ID.
    """

    run_root = Path(analysis_root) / run_id

    run_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest_path = run_root / "RunManifest.json"

    if manifest_path.exists():
        existing_configuration = json.loads(manifest_path.read_text())

        if existing_configuration != run_configuration:
            raise ValueError(
                f"Run_ID {run_id} already exists with a different configuration. "
                "Use another run_id or increment PIPELINE_VERSION."
            )

    else:
        manifest_path.write_text(
            json.dumps(
                run_configuration,
                indent=4,
                sort_keys=True,
            )
        )

    return run_root


def BuildParameters(
    region,
):
    """
    Convert one promising-region dictionary into the tuple expected by HistoricalAnalysis.
    """

    return (
        region["SD_Min"],
        region["GD_Min"],
        region["GI_Min"],
        region["SD_Max"],
        region["GD_Max"],
        region["GI_Max"],
        region["MIN_MC_Min"],
        region["MIN_MC_Max"],
        region["MAX_MC_Min"],
        region["MAX_MC_Max"],
    )


def GetStepDecimals(step):
    text = f"{float(step):.12f}".rstrip("0")
    if "." not in text:
        return 0
    return len(text.split(".")[1])


def RegionToGridBox(
    region,
    Phase,
):
    """
    Converts a real-valued region into an integer 5D grid box.

    Box layout:

    (
        (SD_MIN_GRID, SD_MAX_GRID),
        (GD_MIN_GRID, GD_MAX_GRID),
        (GI_MIN_GRID, GI_MAX_GRID),
        (MIN_MC_MIN_GRID, MIN_MC_MAX_GRID),
        (MAX_MC_MIN_GRID, MAX_MC_MAX_GRID),
    )
    """

    config = PHASES[Phase]

    param_step = config["P_Step"]
    mc_step = config["MC_Div"]

    def lower_grid(value, step):
        return int(math.ceil(float(value) / step - 1e-10))

    def upper_grid(value, step):
        return int(math.floor(float(value) / step + 1e-10))

    box = (
        (
            lower_grid(
                region["SD_Min"],
                param_step,
            ),
            upper_grid(
                region["SD_Max"],
                param_step,
            ),
        ),
        (
            lower_grid(
                region["GD_Min"],
                param_step,
            ),
            upper_grid(
                region["GD_Max"],
                param_step,
            ),
        ),
        (
            lower_grid(
                region["GI_Min"],
                param_step,
            ),
            upper_grid(
                region["GI_Max"],
                param_step,
            ),
        ),
        (
            lower_grid(
                region["MIN_MC_Min"],
                mc_step,
            ),
            upper_grid(
                region["MIN_MC_Max"],
                mc_step,
            ),
        ),
        (
            lower_grid(
                region["MAX_MC_Min"],
                mc_step,
            ),
            upper_grid(
                region["MAX_MC_Max"],
                mc_step,
            ),
        ),
    )

    for lower, upper in box:
        if lower > upper:
            raise ValueError(f"Invalid region after grid conversion: {region}")

    return box


def GridBoxIntersection(
    box_a,
    box_b,
):
    """
    Finds the intersection between two 5D integer boxes.

    Returns None if they do not overlap.
    """

    intersection = []

    for (
        (a_min, a_max),
        (b_min, b_max),
    ) in zip(
        box_a,
        box_b,
    ):
        lower = max(
            a_min,
            b_min,
        )

        upper = min(
            a_max,
            b_max,
        )

        if lower > upper:
            return None

        intersection.append(
            (
                lower,
                upper,
            )
        )

    return tuple(intersection)


def SubtractGridBox(
    box,
    cutter,
):
    """
    Calculates:

        box - cutter

    Returns a list of non-overlapping 5D boxes.

    The returned pieces contain every cell from `box`
    except cells also contained in `cutter`.

    At most 2 * dimensions = 10 pieces are generated
    by a single subtraction.
    """

    intersection = GridBoxIntersection(
        box,
        cutter,
    )

    # No overlap.
    if intersection is None:
        return [box]

    current = [
        [
            lower,
            upper,
        ]
        for lower, upper in box
    ]

    pieces = []

    for dimension in range(len(box)):
        intersection_min = intersection[dimension][0]
        intersection_max = intersection[dimension][1]
        current_min = current[dimension][0]
        current_max = current[dimension][1]

        # ==========================================
        # PIECE BEFORE THE INTERSECTION
        # ==========================================

        if current_min < intersection_min:
            piece = [tuple(bounds) for bounds in current]
            piece[dimension] = (
                current_min,
                intersection_min - 1,
            )
            pieces.append(tuple(piece))
            current[dimension][0] = intersection_min

        # Current box has now been trimmed.
        current_min = current[dimension][0]
        current_max = current[dimension][1]

        # ==========================================
        # PIECE AFTER THE INTERSECTION
        # ==========================================

        if current_max > intersection_max:
            piece = [tuple(bounds) for bounds in current]
            piece[dimension] = (
                intersection_max + 1,
                current_max,
            )
            pieces.append(tuple(piece))
            current[dimension][1] = intersection_max

    # Whatever remains in `current` is exactly the
    # intersection, so we deliberately discard it.

    return pieces


def CountGridBoxStrategies(
    box,
):
    """
    Counts valid strategies represented by one grid box.

    MIN_MC <= MAX_MC is applied here.
    """

    sd_count = box[0][1] - box[0][0] + 1
    gd_count = box[1][1] - box[1][0] + 1
    gi_count = box[2][1] - box[2][0] + 1

    min_mc_min = box[3][0]
    min_mc_max = box[3][1]

    max_mc_min = box[4][0]
    max_mc_max = box[4][1]

    valid_mc_pairs = 0

    for min_mc in range(
        min_mc_min,
        min_mc_max + 1,
    ):
        first_valid_max = max(
            max_mc_min,
            min_mc,
        )
        if first_valid_max > max_mc_max:
            continue
        valid_mc_pairs += max_mc_max - first_valid_max + 1

    return sd_count * gd_count * gi_count * valid_mc_pairs


def GridBoxToRegion(
    box,
    Phase,
    region_id,
):
    """
    Converts an integer grid box back to the dictionary
    expected by BuildParameters / AnalyzeWindow.
    """

    config = PHASES[Phase]

    param_step = config["P_Step"]
    mc_step = config["MC_Div"]

    decimals = GetStepDecimals(param_step)

    return {
        "Region": int(region_id),
        "SD_Min": round(
            box[0][0] * param_step,
            decimals,
        ),
        "SD_Max": round(
            box[0][1] * param_step,
            decimals,
        ),
        "GD_Min": round(
            box[1][0] * param_step,
            decimals,
        ),
        "GD_Max": round(
            box[1][1] * param_step,
            decimals,
        ),
        "GI_Min": round(
            box[2][0] * param_step,
            decimals,
        ),
        "GI_Max": round(
            box[2][1] * param_step,
            decimals,
        ),
        "MIN_MC_Min": int(box[3][0] * mc_step),
        "MIN_MC_Max": int(box[3][1] * mc_step),
        "MAX_MC_Min": int(box[4][0] * mc_step),
        "MAX_MC_Max": int(box[4][1] * mc_step),
    }


def MakeDisjointSearchRegions(
    regions,
    Phase,
):
    """
    Converts potentially overlapping search regions into
    non-overlapping regions covering EXACTLY the same union.

    Example:

        Region A + Region B

    becomes:

        A
        + only the portion of B not already contained in A

    No strategy is therefore analyzed twice.
    """

    if len(regions) == 0:
        return []

    original_boxes = [
        RegionToGridBox(
            region,
            Phase,
        )
        for region in regions
    ]

    raw_strategy_count = sum(CountGridBoxStrategies(box) for box in original_boxes)

    disjoint_boxes = []

    # ========================================================
    # ADD EACH REGION WHILE REMOVING ALREADY COVERED SPACE
    # ========================================================

    for box in original_boxes:

        pieces = [box]

        # Every existing box is already disjoint.
        for existing_box in disjoint_boxes:

            remaining_pieces = []

            for piece in pieces:

                remaining_pieces.extend(
                    SubtractGridBox(
                        piece,
                        existing_box,
                    )
                )

            pieces = remaining_pieces

            if len(pieces) == 0:
                break

        disjoint_boxes.extend(pieces)

    # ========================================================
    # COUNT THE ACTUAL UNION
    # ========================================================

    unique_strategy_count = sum(CountGridBoxStrategies(box) for box in disjoint_boxes)

    duplicated_strategies = raw_strategy_count - unique_strategy_count

    overlap_percentage = 0.0

    if raw_strategy_count > 0:
        overlap_percentage = duplicated_strategies / raw_strategy_count * 100.0

    print()
    print("=" * 80)
    print("REGION OVERLAP REMOVAL")
    print("=" * 80)
    print(f"Input regions            : " f"{len(regions):,}")
    print(f"Disjoint regions         : " f"{len(disjoint_boxes):,}")
    print(f"Raw strategy evaluations : " f"{raw_strategy_count:,}")
    print(f"Unique strategies        : " f"{unique_strategy_count:,}")
    print(f"Duplicate evaluations    : " f"{duplicated_strategies:,}")
    print(f"CPU work removed         : " f"{overlap_percentage:.2f}%")
    print("=" * 80)
    print()

    # ========================================================
    # CONVERT BACK INTO ANALYZEWINDOW REGIONS
    # ========================================================

    disjoint_regions = []

    for region_id, box in enumerate(disjoint_boxes):
        disjoint_regions.append(
            GridBoxToRegion(
                box,
                Phase,
                region_id,
            )
        )

    return disjoint_regions


def DisplaySearchRegions(
    regions,
    Phase,
    window_count=None,
):
    """
    Displays the actual non-overlapping regions that will be analyzed,
    including the number of valid parameter combinations in each region.

    Because the regions are already disjoint, summing the combinations
    gives the exact number of unique strategies analyzed in this phase.
    """

    if len(regions) == 0:
        print("No regions to display.")
        return

    display_rows = []

    total_combinations = 0

    for region in regions:

        # Convert the region back to integer grid coordinates.
        box = RegionToGridBox(
            region,
            Phase,
        )

        # Counts valid combinations and respects:
        #
        # MIN_MC <= MAX_MC
        #
        combinations = CountGridBoxStrategies(box)

        total_combinations += combinations

        row = region.copy()

        row["Combinations"] = combinations

        display_rows.append(row)

    df = pd.DataFrame(display_rows)

    columns = [
        "Region",
        "SD_Min",
        "SD_Max",
        "GD_Min",
        "GD_Max",
        "GI_Min",
        "GI_Max",
        "MIN_MC_Min",
        "MIN_MC_Max",
        "MAX_MC_Min",
        "MAX_MC_Max",
        "Combinations",
    ]

    print()
    print("=" * 150)
    print(f"{Phase.upper()} ACTUAL SEARCH REGIONS " f"AFTER OVERLAP REMOVAL")
    print("=" * 150)

    print(df[columns].to_string(index=False))

    print("=" * 150)

    print(f"Total disjoint regions   : " f"{len(df):,}")

    print(f"Total unique combinations: " f"{total_combinations:,}")

    # Optional: show the actual total number of backtests
    # across every historical window.
    if window_count is not None:

        total_evaluations = total_combinations * window_count

        print(f"Historical windows       : " f"{window_count:,}")

        print(f"Total strategy backtests : " f"{total_evaluations:,}")

    print("=" * 150)
    print()


def SavePromisingRegionsForRun(
    Phase,
    run_root,
):
    source = Path("TempFiles") / f"{Phase}_PromisingRegions5D.parquet"
    if not source.exists():
        return
    destination = run_root / f"{Phase}_PromisingRegions5D.parquet"
    shutil.copy2(
        source,
        destination,
    )


def SaveSearchRegions(
    regions,
    Phase,
    run_root,
):
    if len(regions) == 0:
        return

    output = Path(run_root) / f"{Phase}_ActualSearchRegions.parquet"

    pd.DataFrame(regions).to_parquet(
        output,
        index=False,
    )

    print(f"Saved actual search regions to: " f"{output}")


def StartFullAnalysis(
    windows,
    window_span,
    overlap,
    latest_window_end=DEFAULT_LATEST_WINDOW_END,
    analysis_root=DEFAULT_ANALYSIS_ROOT,
    run_id=None,
):
    ValidatePhaseConfiguration()

    #################################
    # INITIALIZE HISTORICAL WINDOWS #
    #################################

    window_ids = BuildWindowIDs(
        windows=windows,
        window_span=window_span,
        overlap=overlap,
        latest_window_end=latest_window_end,
    )

    ################################
    # INITIALIZE ISOLATED RUN ROOT #
    ################################

    run_configuration = BuildRunConfiguration(
        windows=windows,
        window_span=window_span,
        overlap=overlap,
        latest_window_end=latest_window_end,
        window_ids=window_ids,
    )

    if run_id is None:
        run_id = BuildRunID(run_configuration)

    run_root = InitializeRunFolder(
        analysis_root=analysis_root,
        run_id=run_id,
        run_configuration=run_configuration,
    )

    ############################
    # INITIALIZE SEARCH REGION #
    ############################

    regions = [INITIAL_REGION.copy()]

    ######################
    # RUN ALL THE PHASES #
    ######################

    for Phase, phase_config in PHASES.items():
        print()
        print("=" * 80)
        print(f"STARTING PHASE: {Phase}")
        print("=" * 80)

        if len(regions) == 0:
            raise RuntimeError(f"No regions were available for phase {Phase}.")

        regions = MakeDisjointSearchRegions(
            regions,
            Phase,
        )

        DisplaySearchRegions(
            regions,
            Phase,
        )

        SaveSearchRegions(
            regions,
            Phase,
            run_root,
        )
        if len(regions) == 0:
            raise RuntimeError(f"No searchable regions remained for phase {Phase}.")

        regions = sorted(
            regions,
            key=lambda region: int(region["Region"]),
        )

        print(f"Regions to analyze: " f"{len(regions):,}")
        print(f"Parameter step: " f"{phase_config['P_Step']}")
        print(f"Market crash step: " f"{phase_config['MC_Div']}")
        print(f"TOP_N per window / region: " f"{phase_config['TOP_N']:,}")
        print()

        for region in regions:
            PARAMETERS = BuildParameters(region)

            batch_id = int(region["Region"])

            print()
            print("-" * 80)
            print(f"{Phase} REGION {batch_id}")
            print("-" * 80)
            print(f"SD     : " f"{region['SD_Min']} -> {region['SD_Max']}")
            print(f"GD     : " f"{region['GD_Min']} -> {region['GD_Max']}")
            print(f"GI     : " f"{region['GI_Min']} -> {region['GI_Max']}")
            print(f"MIN_MC : " f"{region['MIN_MC_Min']} -> {region['MIN_MC_Max']}")
            print(f"MAX_MC : " f"{region['MAX_MC_Min']} -> {region['MAX_MC_Max']}")
            print()

            for window_id in window_ids:
                print(f"ANALYZING WINDOW: " f"{window_id}")

                AnalyzeWindow(
                    window_id,
                    phase_config["P_Step"],
                    phase_config["MC_Div"],
                    phase_config["TOP_N"],
                    PARAMETERS,
                    Phase,
                    batch_id,
                    analysis_root=str(run_root),
                )

        ####################################
        # SCORE + FIND THE NEXT 5D REGIONS #
        ####################################

        regions = ResultBias(
            Phase=Phase,
            top_n=phase_config["Top_Regions"],
            analysis_root=str(run_root),
            window_ids=window_ids,
        )

        SavePromisingRegionsForRun(
            Phase=Phase,
            run_root=run_root,
        )

        if len(regions) == 0:
            raise RuntimeError(f"{Phase} completed, but no promising regions survived.")

        print()
        print(f"{Phase} FINISHED -> " f"{len(regions):,} regions selected.")


if __name__ == "__main__":
    StartFullAnalysis(
        windows=11,
        window_span=30,
        overlap=15,
        latest_window_end="2026-08-19",
        run_id="StrategySearch_V4_e7cb4160339d",
    )
