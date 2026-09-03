from binance_sdk_spot.spot import Spot, ConfigurationRestAPI
import matplotlib.animation as animation
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from datetime import datetime
import os 

# Load environment variables from .env file
load_dotenv()

# REST API for Binance Spot client configuration
configuration_rest_api = ConfigurationRestAPI(
    api_key=os.environ["API_KEY"],
    api_secret=os.environ["SECRET_KEY"],
)

# Client for Binance Spot API
client = Spot(configuration_rest_api)

# Create a figure and axis for plotting
fig = plt.figure()
ax = fig.add_subplot(1, 1, 1)
xs = []
ys = []

def agg_trades(i, xs, ys):
    try:
        # Historical trades for BNBUSDT, taken in a very short time frame to get the most recent trades.
        agg_trades_response = client.rest_api.agg_trades(
            symbol="BNBUSDT",
            start_time=int(datetime.now().timestamp() * 1000), 
        )

        data = agg_trades_response.data()
        first_trade_id = data[0].f

        historical_trades_response = client.rest_api.historical_trades(
            symbol="BNBUSDT",
            from_id=first_trade_id,
            limit=100,
        )

        # Average price calculation
        price = 0
        for trade in historical_trades_response.data():    
            print(float(trade.price))        
            price += float(trade.price)

        average = price/len(historical_trades_response.data())

        # Add x and y to lists
        xs.append(datetime.now().strftime('%H:%M:%S.%f'))
        ys.append(average)

        print(average)

        # Limit x and y lists to 20 items
        xs = xs[-200:]
        ys = ys[-200:]

        ax.clear()
        ax.plot(xs, ys)

        plt.xticks(rotation=90, ha='right')
        plt.subplots_adjust(bottom=0.30)
        plt.title('Graph of BNBUSDT Average Price')
        plt.ylabel('Average Price')

    except Exception as e:
        print(f"agg_trades() error: {e}")

if __name__ == "__main__":
    # Plot animation of the average price of BNBUSDT trades
    ani = animation.FuncAnimation(fig, agg_trades, fargs=(xs, ys), interval=10)
    plt.show()