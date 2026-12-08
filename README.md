# Topic 22: Night-Time Policing in Indian Cities: Deployment, Vulnerability and Service-Delivery Gaps

**Course:** Data Mining and Visualisation (UDS051), Part 1
**Student:** Samarth Srivastava  **Roll No.:** 12413003  **Submitted to:** Dr. Mukesh Mann

## How to run

```bash
pip install -r requirements.txt
python run_all.py
```

This runs `t22_generate_data.py` (builds `data/raw/`) and then `t22_analysis.py` (everything else). The console output goes to `outputs/console_output.txt`, the charts to `figures/` (300 dpi PNG) and the cleaned tables and OLAP cube to `data/processed/`. The whole run takes under 30 seconds.

## Data

No public dataset at this level of detail exists for India, so the data are **synthetic, generated in Python and seeded with my roll number** (`np.random.seed(12413003)`). Every run gives identical numbers. Scale and ratios are anchored to BPR&D *Data on Police Organisations* (police-population ratio, share of women in the force).

* `data/raw/stations_master.csv`: structured, one row per police station (150 stations, 10 cities)
* `data/raw/erss_night_calls_2025.json`: nested, semi-structured Dial-112 (ERSS) call log, about 43k records
* `data/raw/ngo_safety_audit.csv`: NGO night-safety audit with different station names, old city names and population in lakh

Missing values, unit errors, duplicates and typos are injected on purpose so that the cleaning steps have real work to do.

## Files

```
t22_generate_data.py   builds the raw source files
t22_analysis.py        exploration, veracity audit, imputation, outliers, binning,
                       integration, redundancy, leakage-free pipeline, PCA, Haar
                       wavelets, regression, k-Means, stratified sampling, robust
                       scaling, supervised discretisation, OLAP cube, ANOVA and
                       chi-square tests, charts, dashboard, framework
common/style.py        shared chart style
run_all.py             runs both scripts
make_qr.py             QR code for the report cover
data/ figures/ outputs/
```
