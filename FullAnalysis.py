from datetime import datetime, timedelta, timezone
from HistoricalAnalysis import AnalyzeWindow
from ResultsAnalysis import ResultBias


def StartFullAnalysis(windows, window_span, overlap):
    # Calibrating the indexes to better represent what they mean.
    window_span -= 1
    windows += 1

    Phases = {
        "Coarse": {
            "P_Step": 0.5,
            "MC_Div": 5,
            "Top_Percentage": 100,
            "Last_Phase": None,
            "TOP_N": 100000,
        },
        "Detailed": {
            "P_Step": 0.1,
            "MC_Div": 3,
            "Top_Percentage": 500,
            "Last_Phase": "Coarse",
            "TOP_N": 50000,
        },
        "Fine": {
            "P_Step": 0.05,
            "MC_Div": 1,
            "Top_Percentage": 1000,
            "Last_Phase": "Detailed",
            "TOP_N": 10000,
        },
    }

    PARAMETERS = (
        0.0,
        0.0,
        0.0,
        10.0,
        5.0,
        5.0,
    )
    FOLDER = ""
    for Phase in Phases:
        for i in range(1, windows + 1, overlap):
            offset = timedelta(days=i)
            end_date = datetime.now(timezone.utc).date() - offset
            start_date = end_date - timedelta(days=window_span)

            FOLDER = f"S{start_date}E{end_date}"
            AnalyzeWindow(
                FOLDER,
                Phases[Phase]["P_Step"],
                Phases[Phase]["MC_Div"],
                Phases[Phase]["TOP_N"],
                PARAMETERS,
                Phase,
            )

        PARAMETERS = ResultBias(Phase, Phases[Phase]["Top_Percentage"])


if __name__ == "__main__":
    StartFullAnalysis(2, 7, 3)
