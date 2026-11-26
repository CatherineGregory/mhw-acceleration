# Marine heatwave days are increasing at an accelerating rate across the global ocean

Code accompanying

> Gregory, C. H., Hofmann Elizondo, U., Burger, F. A., Frölicher, T. L. *Marine heatwave days are
> increasing at an accelerating rate across the global ocean.* (submitted)

The notebooks calculate annual marine heatwave (MHW) days from four daily SST products
(OISST, OSTIA, ERA5, CoralTemp/CRW) between 60°S and 60°N for 1982–2025, test whether their
increase departs from a linear trend, and make all figures of the paper.

## Repository structure

```
├── config.py                       paths, periods, products and statistical settings
├── sst_data.py                     loading of the daily SST products and the ERSSTv6 offset
├── mhw_utils.py                    trend models, AR(1) Monte Carlo tests, bootstraps
├── 01_preindustrial_offset_ERSSTv6.ipynb
├── 02_mhw_days.ipynb
├── 03_sst_distributions_and_statistical_model.ipynb
├── 04_global_trends.ipynb
├── 05_regional_and_gridcell_trends.ipynb
├── 06_figures.ipynb
├── data/                           small inputs (IPCC region shapefile, see data/README.md)
├── results/                        created by the notebooks (not tracked by git)
└── figures/                        created by notebook 06 (not tracked by git)
```

## Workflow

Run the notebooks in order. Each notebook only reads files written by earlier ones.

| notebook | what it does | paper |
|---|---|---|
| `01_preindustrial_offset_ERSSTv6` | ERSSTv6 SST change between 1850–1900 and 1985–2014 at each grid cell | Sect. 2.1–2.2 |
| `02_mhw_days` | daily 99th-percentile thresholds (1985–2014, 11-day window, lowered by the offset), annual MHW days and annual-mean SST for each product; each product is saved separately | Sect. 2.2 |
| `03_sst_distributions_and_statistical_model` | yearly OISST histograms (Fig. 1a) and the statistical model of expected MHW days (Fig. 1b) | Sect. 2.3 |
| `04_global_trends` | linear, quadratic, cubic and piecewise fits with AR(1) errors, omnibus and Holm-adjusted tests, bootstrap rate intervals, AICc/BIC, moving 30-year factor increase, breakpoint sensitivity; for MHW days and SST | Sect. 2.4–2.6 |
| `05_regional_and_gridcell_trends` | regional trend tests for 12 IPCC ocean regions (MHW days and SST) and the grid-cell trend classification with ocean-area fractions | Sect. 2.7 |
| `06_figures` | Fig. 1–3, Supplementary Figs. 1–2, Supplementary Tables 1–2 | |

Notebooks 02 and 03 process the full daily 0.25° fields and need a machine with plenty of
memory (they were run on a compute node with a 24-worker Dask cluster). Notebooks 04–06 run on
a laptop; 04 and 05 take a while with 5000 Monte Carlo simulations (set `QUICK_TEST = True`
to check the workflow first).

## Setup

```bash
conda env create -f environment.yml
conda activate mhw-acceleration
jupyter lab
```

Then edit `DATA_ROOT` (and, if necessary, the file patterns in `PRODUCT_INFO`) in `config.py`
to point to your copies of the SST data.

## Data

All SST datasets are freely available:

| product | source |
|---|---|
| OISST v2.1 | NOAA NCEI, <https://www.ncei.noaa.gov/products/optimum-interpolation-sst> |
| CoralTemp v3.1 (CRW) | NOAA Coral Reef Watch, <https://oceanwatch.pifsc.noaa.gov/erddap/griddap/CRW_sst_v3_1.html> (variable `analysed_sst`, 1985–2025, 60°S–60°N) |
| ERA5 daily SST | Copernicus Climate Data Store, post-processed daily statistics on single levels, <https://doi.org/10.24381/cds.4991cf48> |
| OSTIA | Copernicus Marine Service, Global Ocean OSTIA SST and Sea Ice Reprocessed, <https://doi.org/10.48670/moi-00168> |
| ERSSTv6 | NOAA NCEI, <https://www.ncei.noaa.gov/products/extended-reconstructed-sst> |

CRW and OSTIA were regridded to the 0.25° OISST resolution (bilinear, e.g. `cdo remapbil`)
before running notebook 02. The IPCC WGI reference regions are described in `data/README.md`.

## Method summary

- **Threshold:** daily SST anomalies relative to the 1985–2014 mean seasonal cycle; 99th
  percentile over an 11-day window centred on each calendar day, calculated after subtracting
  the ERSSTv6 preindustrial offset (so the threshold is lowered by that offset).
- **MHW day:** a day on which the SST anomaly exceeds the threshold. Annual counts are averaged
  with cosine-latitude (area) weights; the multi-product mean uses the products available in
  each year (CRW starts in 1985).
- **Global trends:** exact AR(1) likelihood; significance from 5000 series simulated under the
  null model; omnibus (max-statistic) test across the three nonlinear models plus Holm-adjusted
  model-specific p-values; 5000 parametric bootstrap replicates for rates; piecewise breakpoints
  need ≥ 5 years on each side and are re-searched in every simulation.
- **Regional / grid-cell trends:** least-squares fits with an AR(1) parametric Monte Carlo test
  (5000 simulations, p < 0.05); supported nonlinear models are those individually significant
  and within 2 AICc or BIC units of the best significant nonlinear model.

## Citation

If you use this code, please cite the paper above.
