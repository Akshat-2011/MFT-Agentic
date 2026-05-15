import os
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.environ["OPENROUTER_API_KEY"]
TAVILY_API_KEY = os.environ["TAVILY_API_KEY"]

BACKTEST_TIMEOUT = 30
MAX_REFLEXION_ATTEMPTS = 3
SPREAD_COST_PIPS = 0.5
DEFAULT_MODEL = "inclusionai/ring-2.6-1t:free"
