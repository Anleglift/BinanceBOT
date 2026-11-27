from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR)) if str(ROOT_DIR) not in sys.path else None

from AnalysisModule.ResultsAnalysis import ResultBias, GetPhaseConfig
from AnalysisModule.HistoricalAnalysis import AnalyzeWindow
from datetime import date, timedelta
import pandas as pd
import hashlib
import shutil
import json
import math

PIPELINE_VERSION = "7"
DEFAULT_LATEST_WINDOW_END = "2026-10-04"
DEFAULT_ANALYSIS_ROOT = "AnalysisModule/AnalysisResults"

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
        "TOP_N": 999999999999999,
    },
    "Detailed": {
        "P_Step": 0.1,
        "MC_Div": 3,
        "Top_Regions": 10,
        "TOP_N": 999999999999999,
    },
    "Fine": {
        "P_Step": 0.05,
        "MC_Div": 1,
        "Top_Regions": 10,
        "TOP_N": 999999999999999,
    },
}


######################################## INITIAL SEARCH REGION #####################################
# This is the complete parameter space scanned during the Coarse phase.
#####################################################################################################

INITIAL_REGIONS = [
    {
        "Region": 0,
        "SD_MIN": 0.0,
        "SD_MAX": 4.5,
        "GD_MIN": 0.0,
        "GD_MAX": 4.5,
        "GI_MIN": 0.0,
        "GI_MAX": 4.5,
        "MIN_MC_MIN": 0,
        "MIN_MC_MAX": 29,
        "MAX_MC_MIN": 5,
        "MAX_MC_MAX": 29,
    },
    {
        "Region": 1,
        "SD_MIN": 5.0,
        "SD_MAX": 10.0,
        "GD_MIN": 0.0,
        "GD_MAX": 4.5,
        "GI_MIN": 0.0,
        "GI_MAX": 4.5,
        "MIN_MC_MIN": 0,
        "MIN_MC_MAX": 29,
        "MAX_MC_MIN": 5,
        "MAX_MC_MAX": 29,
    },
    {
        "Region": 2,
        "SD_MIN": 0.0,
        "SD_MAX": 4.5,
        "GD_MIN": 5.0,
        "GD_MAX": 10.0,
        "GI_MIN": 0.0,
        "GI_MAX": 4.5,
        "MIN_MC_MIN": 0,
        "MIN_MC_MAX": 29,
        "MAX_MC_MIN": 5,
        "MAX_MC_MAX": 29,
    },
    {
        "Region": 3,
        "SD_MIN": 5.0,
        "SD_MAX": 10.0,
        "GD_MIN": 5.0,
        "GD_MAX": 10.0,
        "GI_MIN": 0.0,
        "GI_MAX": 4.5,
        "MIN_MC_MIN": 0,
        "MIN_MC_MAX": 29,
        "MAX_MC_MIN": 5,
        "MAX_MC_MAX": 29,
    },
    {
        "Region": 4,
        "SD_MIN": 0.0,
        "SD_MAX": 4.5,
        "GD_MIN": 0.0,
        "GD_MAX": 4.5,
        "GI_MIN": 5.0,
        "GI_MAX": 9.5,
        "MIN_MC_MIN": 0,
        "MIN_MC_MAX": 29,
        "MAX_MC_MIN": 5,
        "MAX_MC_MAX": 29,
    },
    {
        "Region": 5,
        "SD_MIN": 5.0,
        "SD_MAX": 10.0,
        "GD_MIN": 0.0,
        "GD_MAX": 4.5,
        "GI_MIN": 5.0,
        "GI_MAX": 9.5,
        "MIN_MC_MIN": 0,
        "MIN_MC_MAX": 29,
        "MAX_MC_MIN": 5,
        "MAX_MC_MAX": 29,
    },
    {
        "Region": 6,
        "SD_MIN": 0.0,
        "SD_MAX": 4.5,
        "GD_MIN": 5.0,
        "GD_MAX": 10.0,
        "GI_MIN": 5.0,
        "GI_MAX": 9.5,
        "MIN_MC_MIN": 0,
        "MIN_MC_MAX": 29,
        "MAX_MC_MIN": 5,
        "MAX_MC_MAX": 29,
    },
    {
        "Region": 7,
        "SD_MIN": 5.0,
        "SD_MAX": 10.0,
        "GD_MIN": 5.0,
        "GD_MAX": 10.0,
        "GI_MIN": 5.0,
        "GI_MAX": 9.5,
        "MIN_MC_MIN": 0,
        "MIN_MC_MAX": 29,
        "MAX_MC_MIN": 5,
        "MAX_MC_MAX": 29,
    },
    {
        "Region": 8,
        "SD_MIN": 0.0,
        "SD_MAX": 4.5,
        "GD_MIN": 0.0,
        "GD_MAX": 4.5,
        "GI_MIN": 10.0,
        "GI_MAX": 15.0,
        "MIN_MC_MIN": 0,
        "MIN_MC_MAX": 29,
        "MAX_MC_MIN": 5,
        "MAX_MC_MAX": 29,
    },
    {
        "Region": 9,
        "SD_MIN": 5.0,
        "SD_MAX": 10.0,
        "GD_MIN": 0.0,
        "GD_MAX": 4.5,
        "GI_MIN": 10.0,
        "GI_MAX": 15.0,
        "MIN_MC_MIN": 0,
        "MIN_MC_MAX": 29,
        "MAX_MC_MIN": 5,
        "MAX_MC_MAX": 29,
    },
    {
        "Region": 10,
        "SD_MIN": 0.0,
        "SD_MAX": 4.5,
        "GD_MIN": 5.0,
        "GD_MAX": 10.0,
        "GI_MIN": 10.0,
        "GI_MAX": 15.0,
        "MIN_MC_MIN": 0,
        "MIN_MC_MAX": 29,
        "MAX_MC_MIN": 5,
        "MAX_MC_MAX": 29,
    },
    {
        "Region": 11,
        "SD_MIN": 5.0,
        "SD_MAX": 10.0,
        "GD_MIN": 5.0,
        "GD_MAX": 10.0,
        "GI_MIN": 10.0,
        "GI_MAX": 15.0,
        "MIN_MC_MIN": 0,
        "MIN_MC_MAX": 29,
        "MAX_MC_MIN": 5,
        "MAX_MC_MAX": 29,
    },
]


def GridBoxToRegion(
    box,
    Phase,
    region_id,
):
    """
    Converts an integer grid box back to the dictionary expected by BuildParameters / AnalyzeWindow.
    """

    config = PHASES[Phase]

    param_step = config["P_Step"]
    mc_step = config["MC_Div"]

    text = f"{float(param_step):.12f}".rstrip("0")
    if "." not in text:
        decimals = 0
    decimals = len(text.split(".")[1])

    return {
        "Region": int(region_id),
        "SD_MIN": round(
            box[0][0] * param_step,
            decimals,
        ),
        "SD_MAX": round(
            box[0][1] * param_step,
            decimals,
        ),
        "GD_MIN": round(
            box[1][0] * param_step,
            decimals,
        ),
        "GD_MAX": round(
            box[1][1] * param_step,
            decimals,
        ),
        "GI_MIN": round(
            box[2][0] * param_step,
            decimals,
        ),
        "GI_MAX": round(
            box[2][1] * param_step,
            decimals,
        ),
        "MIN_MC_MIN": int(box[3][0] * mc_step),
        "MIN_MC_MAX": int(box[3][1] * mc_step),
        "MAX_MC_MIN": int(box[4][0] * mc_step),
        "MAX_MC_MAX": int(box[4][1] * mc_step),
    }


def GridBoxIntersection(
    box_a,
    box_b,
):
    """
    Finds the intersection between two 5D integer boxes. Returns None if they do not overlap.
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
    Returns a list of non-overlapping 5D boxes and calculates box - cutter.
    The returned pieces contain every cell from `box` except cells also contained in `cutter`.
    At most 2 * dimensions = 10 pieces are generated by a single subtraction.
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

        if current_max > intersection_max:
            piece = [tuple(bounds) for bounds in current]
            piece[dimension] = (
                intersection_max + 1,
                current_max,
            )
            pieces.append(tuple(piece))
            current[dimension][1] = intersection_max

    return pieces


def CountGridBoxStrategies(
    box,
):
    """
    Counts valid strategies represented by one grid box.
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

    # Both functions act as a normalizer to prevent messy floating point math.
    def lower_grid(value, step):
        return int(math.ceil(float(value) / step - 1e-10))

    def upper_grid(value, step):
        return int(math.floor(float(value) / step + 1e-10))

    box = (
        (
            lower_grid(
                region["SD_MIN"],
                param_step,
            ),
            upper_grid(
                region["SD_MAX"],
                param_step,
            ),
        ),
        (
            lower_grid(
                region["GD_MIN"],
                param_step,
            ),
            upper_grid(
                region["GD_MAX"],
                param_step,
            ),
        ),
        (
            lower_grid(
                region["GI_MIN"],
                param_step,
            ),
            upper_grid(
                region["GI_MAX"],
                param_step,
            ),
        ),
        (
            lower_grid(
                region["MIN_MC_MIN"],
                mc_step,
            ),
            upper_grid(
                region["MIN_MC_MAX"],
                mc_step,
            ),
        ),
        (
            lower_grid(
                region["MAX_MC_MIN"],
                mc_step,
            ),
            upper_grid(
                region["MAX_MC_MAX"],
                mc_step,
            ),
        ),
    )

    for lower, upper in box:
        if lower > upper:
            print(f"Invalid region after grid conversion: {region}")
            return None

    return box


def MakeDisjointSearchRegions(
    regions,
    Phase,
):
    """
    Converts potentially overlapping search regions into non-overlapping regions covering EXACTLY the same union.
    Eg: Region A + Region B --> A + only the portion of B not already contained in A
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

    # Add each region while removing already covered space
    for box in original_boxes:
        if box is None:
            continue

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

    # Convert back to regions to analyze.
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


def StartFullAnalysis(
    windows,
    window_span,
    overlap,
    latest_window_end=DEFAULT_LATEST_WINDOW_END,
    analysis_root=DEFAULT_ANALYSIS_ROOT,
    coarse_regions=INITIAL_REGIONS,
    phases_to_skip=None,
    run_id=None,
    download_module="DownloadModule",
    regime="bullish_regime",
):
    # Guarantees that the controller and ResultsAnalysis agree about the grid used by every phase.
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

    # Validate the rolling-window configuration before starting an expensive analysis.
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

    # Build the exact historical windows once.
    window_shift = window_span - overlap

    window_ids = []
    for window_index in range(windows):
        end_date = latest_end - timedelta(days=window_index * window_shift)
        start_date = end_date - timedelta(days=window_span - 1)
        window_ids.append(f"S{start_date}E{end_date}")

    # Build the configuration used to identify this complete analysis run.
    run_configuration = {
        "Pipeline_Version": PIPELINE_VERSION,
        "Windows": int(windows),
        "Window_Span": int(window_span),
        "Overlap": int(overlap),
        "Latest_Window_End": str(latest_window_end),
        "Window_IDs": list(window_ids),
        "Phases": PHASES,
        "Initial_Region": coarse_regions,
    }

    # Generates a deterministic Run_ID. (StrategySearch_ + Pipeline Version + encoding)
    if run_id is None:
        canonical = json.dumps(
            run_configuration,
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
        run_id = f"StrategySearch_" f"V{PIPELINE_VERSION}_" f"{digest}"

    # Creates the isolated result folder and validates its manifest.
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

    # Coarse Search Region
    regions = [region.copy() for region in coarse_regions]

    for Phase, phase_config in PHASES.items():
        if phases_to_skip and Phase in phases_to_skip:
            continue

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

        if len(regions) == 0:
            raise RuntimeError(f"No searchable regions remained for phase {Phase}.")

        # Save searchable regions to separate file
        output = Path(run_root) / f"{Phase}_ActualSearchRegions.parquet"
        pd.DataFrame(regions).to_parquet(
            output,
            index=False,
        )

        regions = sorted(
            regions,
            key=lambda region: int(region["Region"]),
        )

        for region in regions:
            PARAMETERS = (
                region["SD_MIN"],
                region["GD_MIN"],
                region["GI_MIN"],
                region["SD_MAX"],
                region["GD_MAX"],
                region["GI_MAX"],
                region["MIN_MC_MIN"],
                region["MIN_MC_MAX"],
                region["MAX_MC_MIN"],
                region["MAX_MC_MAX"],
            )

            batch_id = int(region["Region"])

            print()
            print("-" * 80)
            print(f"{Phase} REGION {batch_id}")
            print("-" * 80)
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
                    download_module=download_module,
                    regime=regime,
                )

        # Score + Find the best next 5D regions
        regions = ResultBias(
            Phase=Phase,
            top_n=phase_config["Top_Regions"],
            analysis_root=str(run_root),
            window_ids=window_ids,
            regime=regime,
        )

        # Save the promising regions to separate file
        source = (
            Path("AnalysisModule/TempFiles") / f"{Phase}_PromisingRegions5D.parquet"
        )
        if not source.exists():
            return
        destination = run_root / f"{Phase}_PromisingRegions5D.parquet"
        shutil.copy2(
            source,
            destination,
        )

        if len(regions) == 0:
            raise RuntimeError(f"{Phase} completed, but no promising regions survived.")

    return run_root, window_ids


if __name__ == "__main__":
    StartFullAnalysis(
        windows=1,
        window_span=1,
        overlap=0,
    )
