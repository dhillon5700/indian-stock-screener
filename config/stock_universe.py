"""Nifty index constituent lists. Updated for NSE June 2026."""
from __future__ import annotations
import requests
import csv
import io
from pathlib import Path

_CACHE_FILE = Path(__file__).parent.parent / "cache" / "nifty500_symbols.txt"

NIFTY_50 = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK",
    "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV", "BPCL", "BHARTIARTL",
    "BRITANNIA", "CIPLA", "COALINDIA", "DIVISLAB", "DRREDDY",
    "EICHERMOT", "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE",
    "HEROMOTOCO", "HINDALCO", "HINDUNILVR", "ICICIBANK", "ITC",
    "INDUSINDBK", "INFY", "JSWSTEEL", "KOTAKBANK", "LT",
    "LTIMINDUS", "M&M", "MARUTI", "NESTLEIND", "NTPC",
    "ONGC", "POWERGRID", "RELIANCE", "SBILIFE", "SBIN",
    "SUNPHARMA", "TCS", "TATACONSUM", "TATAMTRDVR", "TATASTEEL",
    "TECHM", "TITAN", "ULTRACEMCO", "WIPRO", "ETERNAL",
]

NIFTY_NEXT50 = [
    "ABB", "ADANIGREEN", "ADANIPOWER", "AMBUJACEM", "ATGL",
    "BAJAJHLDNG", "BANKBARODA", "BEL", "BERGEPAINT", "BOSCHLTD",
    "CANBK", "CHOLAFIN", "COLPAL", "DABUR", "DLF",
    "GAIL", "GODREJCP", "GODREJPROP", "HAL", "HAVELLS",
    "ICICIGI", "ICICIPRULI", "IOC", "IRFC", "JIOFIN",
    "LICI", "LODHA", "MARICO", "MCDOWELL-N", "MOTHERSON",
    "MUTHOOTFIN", "NHPC", "NAUKRI", "OBEROIRLTY", "OFSS",
    "PFC", "PIDILITIND", "PGHH", "RECLTD", "SBICARD",
    "SHREECEM", "SIEMENS", "TATAPOWER", "TORNTPHARM", "TRENT",
    "TVSMOTOR", "UNOMINDA", "VBL", "VEDL", "ZYDUSLIFE",
]

NIFTY_MIDCAP100_SAMPLE = [
    "ABFRL", "ACC", "AIAENG", "APLAPOLLO", "ASTRAL",
    "ATUL", "AUBANK", "BALKRISIND", "BANDHANBNK", "BATAINDIA",
    "BIOCON", "BLUESTARCO", "CAMS", "CANFINHOME", "CARBORUNIV",
    "CEATLTD", "COFORGE", "CONCOR", "CROMPTON", "CUB",
    "DALBHARAT", "DEEPAKFERT", "DEEPAKNTR", "DIXON", "ELGIEQUIP",
    "ENGINERSIN", "ESCORTS", "EXIDEIND", "FEDERALBNK", "GMRINFRA",
    "GNFC", "GPIL", "GRANULES", "GSPL", "HAPPSTMNDS",
    "HFCL", "HONAUT", "IDFCFIRSTB", "IEX", "INDHOTEL",
    "INDUSTOWER", "INOXWIND", "IRCTC", "JKCEMENT", "JSL",
    "JUBLFOOD", "KAJARIACER", "KANSAINER", "KEC", "KPITTECH",
    "LALPATHLAB", "LAURUSLABS", "LICHSGFIN", "LUPIN", "MANAPPURAM",
    "MAXHEALTH", "MCX", "MEDANTA", "METROPOLIS", "MFSL",
    "MGL", "MOTILALOFS", "MRPL", "NAVINFLUOR", "NMDC",
    "NYKAA", "OIL", "PAGEIND", "PERSISTENT", "PETRONET",
    "PHOENIXLTD", "PIIND", "POLYCAB", "PRAJ", "PRESTIGE",
    "PRINCEPIPE", "PVR", "RAMCOCEM", "RAYMOND", "RITES",
    "SAIL", "SCHAEFFLER", "SJVN", "SKFINDIA", "SONACOMS",
    "STARHEALTH", "SUNTV", "SUPREMEIND", "SYNGENE", "TANLA",
    "TATACHEM", "TATAELXSI", "TIMKEN", "TORNTPOWER", "TRIDENT",
    "UBLLTD", "UJJIVANSF", "UNIONBANK", "VOLTAS", "WHIRLPOOL",
]

NIFTY_SMALLCAP_SAMPLE = [
    "AARTIIND", "ABSLAMC", "AETHER", "AGROPHOS", "AHLUCONT",
    "AIAENG", "AJANTPHARM", "ALEMBICLTD", "ALKYLAMINE", "ALLCARGO",
    "AMARAJABAT", "AMBER", "ANGELONE", "ANUPAM", "APTUS",
    "ARVINDFASN", "ASAHIINDIA", "ASHOKA", "ASKAUTOLTD", "ASTRAZEN",
    "AVANTIFEED", "BALRAMCHIN", "BASF", "BAYERCROP", "BCG",
    "BFINVEST", "BIBCL", "BIRLACORPN", "BLKASHYAP", "BOROLTD",
    "CAMPUS", "CAPLIPOINT", "CARTRADE", "CCL", "CDSL",
    "CELESTIAL", "CESC", "CLEAN", "CMSINFO", "CRISIL",
    "DHANUKA", "DMART", "EDELWEISS", "EPIGRAL", "EQUITASBNK",
    "FINEORG", "FINOLEX", "FLAIR", "FLUOROCHEM", "GALAXY",
]

NIFTY_100 = NIFTY_50 + NIFTY_NEXT50

NIFTY_200 = NIFTY_100 + NIFTY_MIDCAP100_SAMPLE

NIFTY_500 = NIFTY_200 + NIFTY_SMALLCAP_SAMPLE

UNIVERSE_MAP: dict[str, list[str]] = {
    "nifty50": NIFTY_50,
    "nifty100": NIFTY_100,
    "nifty200": NIFTY_200,
    "nifty500": NIFTY_500,
}

_NSE_CSV_URL = (
    "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"
)


def _fetch_nifty500_from_nse() -> list[str] | None:
    """Try to download the live Nifty 500 constituent list from NSE."""
    try:
        headers = {
            "User-Agent": "Mozilla/5.0",
            "Referer": "https://www.nseindia.com/",
            "Accept": "text/csv,*/*",
        }
        resp = requests.get(_NSE_CSV_URL, headers=headers, timeout=10)
        resp.raise_for_status()
        reader = csv.DictReader(io.StringIO(resp.text))
        symbols = [row["Symbol"].strip() for row in reader if row.get("Symbol")]
        return symbols
    except Exception:
        return None


def get_symbols(universe: str = "nifty200", market: str = "NSE") -> list[str]:
    """Return fully-qualified symbols (e.g. 'RELIANCE.NS') for the given universe."""
    suffix = ".NS" if market == "NSE" else ".BO"
    base = UNIVERSE_MAP.get(universe, NIFTY_200)

    # For nifty500 try live NSE download (cached to disk permanently)
    if universe == "nifty500":
        if _CACHE_FILE.exists():
            base = _CACHE_FILE.read_text().splitlines()
        else:
            live = _fetch_nifty500_from_nse()
            if live:
                _CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
                _CACHE_FILE.write_text("\n".join(live))
                base = live

    return [f"{s}{suffix}" for s in base]


def symbol_to_nse(symbol: str) -> str:
    """Strip .NS / .BO suffix and return bare NSE symbol."""
    return symbol.replace(".NS", "").replace(".BO", "")
