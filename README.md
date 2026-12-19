# Desert pipeline sensor network design

Code for the paper "Wind- and Dust-Aware Design of Satellite-Connected Industrial IoT Sensor Networks for Desert Pipelines" by Muhammad Asghar Khan.

The script models a 50 km pipeline line monitored by 250 sensor nodes, a relay chain and satellite (SBD) uplinks. It uses real hourly weather from two Saudi stations to size the alarm fusion rule, the network topology and the energy system, then checks the selected designs by Monte Carlo simulation.

## Run

    pip install -r requirements.txt
    python desert_design_sim.py

A full run takes about 10 minutes on one core.

Step 1 downloads the public NOAA Integrated Surface Database records (AWS open data) for Sharurah (411360-99999) and Al Ahsa (404200-99999), 2023-2024, into `data/wx/`. The script then runs:

1. Stage 1: fusion-policy search (static and wind/dust-gated voting rules).
2. Stage 2: network and energy sizing for the best policies.
3. Stage 3: Monte Carlo verification with repair.
4. The four baselines (B1-B4), 20 replications each.
5. The 14 sensitivity cases.
6. Figures 3-5 of the paper.

Results are saved to `results/`, and figures to the working folder.

## Files

- `desert_design_sim.py`: model, design procedure, baselines, sensitivity analysis and figures.
- `sensitivity_gating.csv`: the 14 sensitivity cases behind Fig. 5.
- `requirements.txt`: Python packages.

All model parameters are listed in Table II of the paper. Values marked as assumptions there are set at the top of the step that uses them.

## Data

NOAA Integrated Surface Database, https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database
