"""Stocks that are saved every week. Any other Yahoo Finance symbol is loaded when someone asks for it."""

# The neural network learns from these
TRAINING = [
    "SPY", "QQQ", "IWM", "EEM", "TLT", "GLD", "AAPL", "MSFT", "JPM", "BAC", "XOM", "JNJ", "PG", "KO", "WMT", "DIS", "INTC", "CSCO", "IBM", "GE",
    "F", "CAT", "BA", "PFE", "T", "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ITC.NS", "SBIN.NS", "TATASTEEL.NS", "MARUTI.NS", "SUNPHARMA.NS",
]
# It never sees these, so the benchmark uses them
TEST = ["AMZN", "NVDA", "GOOGL", "MCD", "NKE", "GS", "HD", "CVX", "ICICIBANK.NS", "LT.NS", "HINDUNILVR.NS", "BHARTIARTL.NS"]
# Popular, but with too little history for either list
OTHERS = ["TSLA", "META", "NFLX", "AMD", "AVGO", "V", "COST", "WIPRO.NS", "TITAN.NS", "ADANIENT.NS", "BAJFINANCE.NS", "AXISBANK.NS", "KOTAKBANK.NS",
          "ONGC.NS", "NTPC.NS", "^NSEI", "^BSESN", "^GSPC", "BTC-USD", "ETH-USD", "USDINR=X"]
SAVED = TRAINING + TEST + OTHERS
