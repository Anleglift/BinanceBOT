from HistoricalAnalysis import AnalyzeWindow
from datetime import datetime, timedelta
from ResultsAnalysis import ResultBias


def StartFullAnalysis(windows, window_span, overlap):
    # Calibrating the indexes to better represent what they mean.
    overlap = window_span - overlap
    window_span -= 1

    Phases = {
        "Coarse": {
            "P_Step": 0.5,
            "MC_Div": 5,
            "Top_Percentage": 10,
            "Last_Phase": None,
            "TOP_N": 100000,
        },
        "Detailed": {
            "P_Step": 0.1,
            "MC_Div": 3,
            "Top_Percentage": 10,
            "Last_Phase": "Coarse",
            "TOP_N": 50000,
        },
        "Fine": {
            "P_Step": 0.05,
            "MC_Div": 1,
            "Top_Percentage": 10,
            "Last_Phase": "Detailed",
            "TOP_N": 10000,
        },
    }

    clusters = [
        {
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
    ]
    FOLDER = ""
    for Phase in Phases:
        for cluster in clusters:
            PARAMETERS = (
                cluster["SD_Min"],
                cluster["GD_Min"],
                cluster["GI_Min"],
                cluster["SD_Max"],
                cluster["GD_Max"],
                cluster["GI_Max"],
                cluster["MIN_MC_Min"],
                cluster["MIN_MC_Max"],
                cluster["MAX_MC_Min"],
                cluster["MAX_MC_Max"],
            )
            for i in range(1, windows + 1):
                offset = timedelta(days=i * overlap)
                end_date = datetime.strptime("2026-09-03", "%Y-%m-%d").date() - offset
                start_date = end_date - timedelta(days=window_span)

                FOLDER = f"S{start_date}E{end_date}"
                print(f"ANALYZING WINDOW: {FOLDER}")
                AnalyzeWindow(
                    FOLDER,
                    Phases[Phase]["P_Step"],
                    Phases[Phase]["MC_Div"],
                    Phases[Phase]["TOP_N"],
                    PARAMETERS,
                    Phase,
                    cluster["Region"],
                )
        clusters = ResultBias(Phase, Phases[Phase]["Top_Percentage"])


if __name__ == "__main__":
    StartFullAnalysis(25, 14, 7)
