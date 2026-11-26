"""
Shared settings for the MHW-acceleration analysis.

Every notebook imports this file, so paths, periods and product definitions
only need to be changed in one place.

Edit DATA_ROOT (and, if needed, the individual product paths below) to point
at your local copies of the SST products before running notebook 01.
"""

from pathlib import Path

# ============================================================
# Folders
# ============================================================

REPO_ROOT = Path(__file__).resolve().parent

# Raw SST products (not included in the repository; see README for sources)
DATA_ROOT = Path("/path/to/observational_data")

# Small inputs that ship with / are added to the repository
INPUT_DIR = REPO_ROOT / "data"

# Everything the notebooks produce
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"

MHW_DIR = RESULTS_DIR / "mhw_days"          # per-product MHW-day files
SST_DIR = RESULTS_DIR / "annual_sst"        # per-product annual-mean SST files
THRESHOLD_DIR = RESULTS_DIR / "thresholds"  # per-product daily 99th-percentile thresholds
TREND_DIR = RESULTS_DIR / "trends"          # trend-model output used by the figures

for folder in (RESULTS_DIR, FIGURES_DIR, MHW_DIR, SST_DIR, THRESHOLD_DIR, TREND_DIR):
    folder.mkdir(parents=True, exist_ok=True)

# ============================================================
# Analysis periods and domain
# ============================================================

START_YEAR = 1982
END_YEAR = 2025

REFERENCE_PERIOD = (1985, 2014)       # climatology and 99th-percentile threshold
PREINDUSTRIAL_PERIOD = (1850, 1900)   # baseline for the ERSSTv6 offset

LAT_MIN, LAT_MAX = -60, 60            # non-polar ocean

PERCENTILE = 0.99                     # MHW threshold percentile
WINDOW_HALF_WIDTH = 5                 # 11-day window centred on each calendar day

# ============================================================
# Statistical settings (Sections 2.4-2.7 of the paper)
# ============================================================

MIN_SEGMENT = 5                       # min. years before/after a piecewise breakpoint
MIN_SEGMENT_SENSITIVITY = [4, 5, 6, 7, 8]
N_SIMULATIONS = 5000                  # Monte Carlo significance tests
N_BOOTSTRAP = 5000                    # parametric bootstrap for rate intervals
ALPHA = 0.05                          # significance level
SUPPORT_THRESHOLD = 2.0               # AICc/BIC difference treated as comparable support
WINDOW_LENGTH = 30                    # moving-window length for the factor increase
RANDOM_SEED = 42

# ============================================================
# SST products
#
# files      : glob pattern (or list of patterns) for the daily files
# variable   : SST variable name in the files
# rename     : coordinate names to rename to time/lat/lon
# kelvin     : True if SST is stored in Kelvin
# first_year : first year with data
# ============================================================

PRODUCTS = ["OISST", "OSTIA", "ERA5", "CRW"]

PRODUCT_INFO = {
    "OISST": {
        "files": [str(DATA_ROOT / "OISST_V2.1" / "sst.day.mean.*.nc")],
        "variable": "sst",
        "rename": {},
        "kelvin": False,
        "first_year": 1982,
    },
    "OSTIA": {
        # Reprocessed (REP) files, extended with near-real-time (NRT) files for
        # the most recent years, both regridded to 0.25 degrees.
        "files": [str(DATA_ROOT / "OSTIA" / "0.25deg_regridded"
                      / "SST_GLO_SST_L4_*_OBSERVATIONS_*_0.25deg_remapbil.nc")],
        "variable": "analysed_sst",
        "rename": {},
        "kelvin": True,
        "first_year": 1982,
    },
    "ERA5": {
        "files": [str(DATA_ROOT / "ERA5" / "sea_surface_temperature" / "*"
                      / "daily_mean" / "sea_surface_temperature_*.nc")],
        "variable": "sst",
        "rename": {"valid_time": "time", "latitude": "lat", "longitude": "lon"},
        "kelvin": True,
        "first_year": 1982,
    },
    "CRW": {
        # CoralTemp v3.1, regridded to 0.25 degrees
        "files": [str(DATA_ROOT / "CoralTemp" / "*" / "coraltemp_v3.1_*_0.25deg_remapbil.nc")],
        "variable": "analysed_sst",
        "rename": {},
        "kelvin": False,
        "first_year": 1985,
    },
}

ERSST_FILE = DATA_ROOT / "ERSST" / "ersst.v6.mnmean.nc"
OFFSET_FILE = RESULTS_DIR / "sst_offset_ERSSTv6.nc"

# IPCC WGI reference regions (Iturbide et al., 2020); see data/README.md
REGION_FILE = INPUT_DIR / "IPCC-WGI-reference-regions-v4.shp"

REGIONS = ["MED", "ARS", "BOB", "EIO", "SPO", "SIO",
           "SOO", "SAO", "EAO", "NAO", "EPO", "NPO"]

# ============================================================
# Plot styling shared by all figures
# ============================================================

PRODUCT_COLOURS = {
    "mean": "black",
    "OISST": "#E69F00",
    "OSTIA": "#3B5BA7",
    "ERA5": "#238B45",
    "CRW": "#8E4A9B",
}

TREND_COLOURS = {
    "linear": "#377EB8",
    "quadratic": "#E69F00",
    "cubic": "#009E73",
    "piecewise": "#D55E00",
}


# ============================================================
# Standard file names
# ============================================================

def threshold_file(product):
    return THRESHOLD_DIR / f"threshold_99_{product}.nc"


def mhw_spatial_file(product):
    return MHW_DIR / f"MHW_days_per_year_{product}_spatial.nc"


def mhw_global_file(product):
    return MHW_DIR / f"MHW_days_per_year_{product}_global.nc"


def sst_spatial_file(product):
    return SST_DIR / f"annual_sst_{product}_spatial.nc"


def sst_global_file(product):
    return SST_DIR / f"annual_sst_{product}_global.nc"


MHW_COMBINED_CSV = RESULTS_DIR / "MHW_days_per_year_combined.csv"
SST_COMBINED_CSV = RESULTS_DIR / "annual_sst_combined.csv"
