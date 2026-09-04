import os


def ResultBias(DirectoryPath):
    Files = os.listdir(DirectoryPath)

    minimum_SD = 100
    minimum_GD = 100
    minimum_GI = 100

    maximum_SD = 0
    maximum_GD = 0
    maximum_GI = 0

    Combinations = []

    for file in Files:
        if file.endswith(".parquet"):
            file_name = file.split(".parquet")[0]

            parts = file_name.split("_")
            P = float(parts[0][1:])
            SD = float(parts[1][2:])
            GD = float(parts[2][2:])
            GI = float(parts[3][2:])

            Combinations.append((P, SD, GD, GI))

    Combinations.sort(key=lambda x: x[0], reverse=True)

    for i, _ in enumerate(Combinations):
        if Combinations[i][0] <= 0.0:
            Combinations = Combinations[:i]
            break

    for combination in Combinations[: len(Combinations) // 100]:
        if combination[1] < minimum_SD:
            minimum_SD = combination[1]
        if combination[2] < minimum_GD:
            minimum_GD = combination[2]
        if combination[3] < minimum_GI:
            minimum_GI = combination[3]

        if combination[1] > maximum_SD:
            maximum_SD = combination[1]
        if combination[2] > maximum_GD:
            maximum_GD = combination[2]
        if combination[3] > maximum_GI:
            maximum_GI = combination[3]

    print(minimum_SD, minimum_GD, minimum_GI)
    print(maximum_SD, maximum_GD, maximum_GI)


if __name__ == "__main__":
    ResultBias("ComputationalAnalysis_SD1.5-4.0_GD0.5-2.5_GI0.0-1.5_Step0.1")
