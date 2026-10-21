import json


def Check():
    with open("TradingModule/Jobs/coins_regimes.json", "r") as f:
        REGIME_CONFIGS = json.load(f)

    coins = [""] * 29
    for id, coin in enumerate(REGIME_CONFIGS["bearish_regime"]["coins"]):
        coins[id] = coin

    for i in range(29):
        stagnant_coin = list(REGIME_CONFIGS["stagnant_regime"]["coins"])[i]
        bullish_coin = list(REGIME_CONFIGS["bullish_regime"]["coins"])[i]
        overheated_coin = list(REGIME_CONFIGS["overheated_regime"]["coins"])[i]
        if (
            coins[i] != stagnant_coin
            or coins[i] != bullish_coin
            or coins[i] != overheated_coin
        ):
            print("No")


if __name__ == "__main__":
    Check()
