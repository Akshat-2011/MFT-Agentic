import pandas_datareader as pdr
from datetime import datetime, timedelta

def get_yield_differentials() -> str:
    end = datetime.now()
    start = end - timedelta(days=30)
    try:
        us_10y = pdr.get_data_fred('DGS10', start, end).iloc[-1]['DGS10']
        de_10y = pdr.get_data_fred('IRLTLT01EZM156N', start, end).iloc[-1]['IRLTLT01EZM156N']
        spread = us_10y - de_10y
        return f"US-Germany 10Y spread: {spread:.2f}% (US: {us_10y:.2f}%, DE: {de_10y:.2f}%)"
    except Exception as e:
        return f"Yield data unavailable: {e}"

def get_dxy_summary() -> str:
    end = datetime.now()
    start = end - timedelta(days=30)
    try:
        dxy = pdr.get_data_fred('DTWEXBGS', start, end)
        latest = dxy.iloc[-1]['DTWEXBGS']
        prev = dxy.iloc[0]['DTWEXBGS']
        change = ((latest - prev) / prev) * 100
        return f"DXY: {latest:.2f} ({change:+.2f}% over 1mo)"
    except Exception as e:
        return f"DXY data unavailable: {e}"

def get_macro_summary() -> str:
    return "\n".join([get_yield_differentials(), get_dxy_summary()])
