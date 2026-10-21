import json


def Check():
    with open("TradingModule/Jobs/coins_regimes.json", "r") as f:
        REGIME_CONFIGS = json.load(f)

    regimes = [
        "bearish_regime",
        "stagnant_regime",
        "overheated_regime",
        "bullish_regime",
    ]
    for regime in regimes:
        for id, coin in enumerate(REGIME_CONFIGS[regime]["coins"]):
            REGIME_CONFIGS[regime]["coins"][coin] = {
                "id": id,
                "active": REGIME_CONFIGS[regime]["coins"][coin]["active"],
            }

    print(
        str(REGIME_CONFIGS)
        .replace("'", '"')
        .replace("False", "false")
        .replace("True", "true")
    )


if __name__ == "__main__":
    Check()
