# Calibrated to Charge: code and results

Code and result files for the paper "Calibrated to Charge: Safely learning drivers' price response in competitive electric vehicle charging".

## What produces what
| In the paper | Script | Results |
|---|---|---|
| Table 4 | `code/01_forecasts_and_bounds.ipynb` | `results/first_run_ten_seeds/` |
| Tables 5, 6, 8; Figure 5 | `code/02_response_learning.ipynb` | `results/ten_seed_learning_run/` |
| Figures 6, 7 (one seed) | `code/03_learning_path.py` | `results/checks/learning_path.pkl.xz` (unpack with `xz -d`) |
| Tables 7 and 10 (ten seeds) | `code/11_ten_seed_checks.ipynb` (Kaggle, GPU) | `results/ten_seed_robustness_run/robustness_summary.csv` |
| Earlier one-seed version of Table 7 (not in the paper) | `code/04_urbanev_without_filled_blocks.py` | `results/checks/urbanev_without_filled_blocks.csv` |
| Checks in Section 6 | `code/05_theory_checks.py` | printed |
| Table 9, Figure 8 | `code/06_palo_alto_replay.py` | `results/checks/palo_alto_*.csv`, `figure_8_data.csv` |
| Section 8.8 | `code/07_urbanev_price_regression.py` | printed |
| Earlier one-seed version of Table 10 (not in the paper) | `code/08_assumption_stress.py A` and `... B` | `results/checks/assumption_stress_*.csv` |
| Table 11 (ten seeds) | `code/10_feeder_check.py results/ten_seed_robustness_run/grid_load_workplace.npz results/ten_seed_robustness_run/grid_load_urbanev.npz` | `results/checks/feeder_check.csv` |
| Starting values in Section 8.9 | `code/09_palo_alto_starting_values.py` | `results/checks/palo_alto_starting_values.csv` |

`code/lib/` holds parts of notebook 02 that scripts 03, 04 and 08 reuse. The scripts that only draw the figures are not included; the data behind Figures 6, 7 and 8 are.

## How to run
- Notebooks 01 and 02: on Kaggle with a GPU and internet access, in full mode. Notebook 01 took about 94 minutes.
- Scripts 03 to 09: Python 3.13 with numpy, pandas, scipy, matplotlib, torch, lightgbm, scikit-learn and pyreadr. Script 10 needs pandapower with pandas 2. Run from this folder, for example `python code/03_learning_path.py`.
- Scripts 06 and 09 need the Palo Alto file: `python code/06_palo_alto_replay.py "ChargePoint Data CY20Q4.csv"`.
- Script 07 needs a folder with UrbanEV's `volume.csv`, `e_price.csv` and `s_price.csv`: `python code/07_urbanev_price_regression.py FOLDER`.

Versions in the ten-seed run of notebook 01: torch 2.11.0, lightgbm 4.6.0, numpy 2.1.3, pandas 2.3.3.

## Data (not included)
- Workplace sessions: Harvard Dataverse (reference in the paper). The runs used the copy in GitHub speegled/fosdata.
- UrbanEV: Dryad, doi:10.5061/dryad.np5hqc04z. The runs used GitHub IntelligentSystemsLab/UrbanEV.
- Palo Alto: City of Palo Alto Open Data, dataset 194693. Script 06 never reads user IDs or driver postal codes.
- Solar irradiance: NASA POWER.

`data/forecasts_one_seed.pkl` holds the forecasts of one training seed, used by scripts 03, 04 and 08. Load pickle files only from a source you trust.

## Known limits
- The forecasts in `data/` come from shorter training than the ten-seed runs.
- If NASA POWER cannot be reached, scripts 03, 04 and 08 use simulated solar output. Figures 6 and 7 in the paper were made that way.
- `results/ten_seed_robustness_run/` holds the output of notebook 11. The forecasts of all ten seeds are split into parts in `forecasts_all_seeds/`; join them with `cat forecasts_all_seeds.pkl.xz.part* | xz -d > forecasts_all_seeds.pkl`. The feeder loads are split into two files. `results/checks/robustness_summary_ten_seeds.csv` is a rounded copy of `robustness_summary.csv`, and `grid_load_one_seed.npz` belongs to an earlier one-seed version.

## Licence
The code is under the MIT licence (see `LICENSE`). The public demand records keep their own licences.
