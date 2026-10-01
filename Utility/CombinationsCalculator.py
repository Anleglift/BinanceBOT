import pyarrow.parquet as pq
import os

PHASES = {
    "Coarse": {
        "P_Step": 0.5,
        "MC_Div": 5,
    },
    "Detailed": {
        "P_Step": 0.1,
        "MC_Div": 3,
    },
    "Fine": {
        "P_Step": 0.05,
        "MC_Div": 1,
    },
}


def CalculateTotalCombinations(phase):
    file_path = ""
    for root, dirs, files in os.walk(
        "C:/Users/a/OneDrive/Documente/GitHub/BinanceBOT/AnalysisResults"
    ):
        for file in files:
            if f"{phase}_ActualSearchRegions.parquet" == file:
                file_path = root + f"/{phase}_ActualSearchRegions.parquet"

    data = pq.read_table(file_path).to_pandas()

    total = 0

    step = PHASES[phase]["P_Step"]
    mc_step = PHASES[phase]["MC_Div"]
    for i in range(len(data["Region"])):
        sd = int((data["SD_Max"][i] - data["SD_Min"][i] + step) / step)
        gd = int((data["GD_Max"][i] - data["GD_Min"][i] + step) / step)
        gi = int((data["GI_Max"][i] - data["GI_Min"][i] + step) / step)
        min_mc = int(
            (data["MIN_MC_Max"][i] - data["MIN_MC_Min"][i] + mc_step) / mc_step
        )
        max_mc = int(
            (data["MAX_MC_Max"][i] - data["MAX_MC_Min"][i] + mc_step) / mc_step
        )
        total += sd * gd * gi * min_mc * max_mc

    print(total)


if __name__ == "__main__":
    CalculateTotalCombinations(
        "Fine",
    )
