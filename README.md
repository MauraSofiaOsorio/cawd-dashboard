# CAWD Sanitary Sewer Overflow (SSO) Decision Support Framework

## Stanford MS&E 250B — Decision Analysis Project

A probabilistic decision-support tool for the **Carmel Area Wastewater District (CAWD)** to minimize Sanitary Sewer Overflow (SSO) frequency and costs across its 90-mile, 1,800-segment collection system.

## Problem

CAWD operates an aging wastewater collection network — predominantly vitrified clay pipe (VCP) installed between 1908–1953 — in a coastal environment with high groundwater and strict environmental regulations protecting the **Carmel Bay Area of Special Biological Significance (ASBS)** and the **Carmel River**. The district faces recurring SSOs driven by root intrusion (56% of historical spills), grease/grit blockages (27%), and Inflow & Infiltration (I&I) during wet weather. With a limited annual O&M budget (~$1.5M), the district needs a systematic framework to prioritize where and how to spend.

## Approach — Four-Level Modeling Framework

### Level 1: Prediction (System State)
Calculates condition scores for each pipe segment using weighted factors:
- **Age** (30%) — years since installation
- **Material** (25%) — VCP, PVC, ductile iron, etc.
- **Diameter** (15%) — smaller pipes clog more easily
- **Groundwater Depth** (15%) — shallow water drives I&I
- **Soil Corrosivity** (15%) — accelerates pipe degradation

Integrates real CAWD cleaning inspection data (Debris, Grease, and Root scores on a 1–4 scale) using Bayesian adjustment.

### Level 2: Evolution (Failure Probability)
Estimates annual SSO probability per segment using a **Fault Tree / Rare Event Approximation**:

P(SSO) = P(I&I/Capacity) + P(Wet Well Backup) + P(Power Failure)×P(Generator Failure) + P(Structural Failure) + P(Blockage)


- **Blockage probability** calibrated to CAWD historical data (Roots 56%, Grease/Grit 27%)
- **Structural failure** modeled with a **Weibull hazard function** with material-specific shape/scale parameters (e.g., VCP β=2.0, η=80 years)

### Level 3: Simulation (Consequences)
**Monte Carlo simulation** (500 iterations) estimates 10-year spill volumes and costs per segment:
- Cleanup costs: $5K–$50K per event
- Environmental remediation: up to $500K near sensitive waters
- Regulatory fines: $1–$25/gallon based on proximity to Carmel Bay ASBS or Carmel River
- Average SSO cost: ~$25K

### Level 4: Decision (Risk Optimization)
**Lagrangian optimization** (SciPy SLSQP) minimizes total cost = O&M spending + expected SSO damages by allocating budget across:
- **Pipe Surveillance** — CCTV inspection rate (2–35%)
- **Source Control** — root foaming, FOG programs
- **Repairs & Maintenance** — cleaning rate (5–60%), crew sizing (2–7), CIPP lining

Computes **shadow prices** (λ) showing the marginal risk reduction per additional dollar of budget — directly informing budget justification to CAWD management.

## Interactive Dashboard

Built with **Dash/Plotly**, the dashboard provides:
- Policy lever sliders (cleaning rate, CCTV rate, crew count, budget allocation)
- Fault Tree breakdown visualization of P(SSO) components
- Spatial risk heat map of the collection system
- Current vs. optimal resource allocation comparison
- Shadow price analysis for budget optimization
- 10-year cost projection

## Data

- **Real CAWD cleaning inspection logs** (~1,800 segments) with Asset IDs, install years, and condition scores
- **Synthetic segment generator** (800 segments) for network coverage where inspection data is sparse
- Cost parameters: $350/segment cleaning, $500/segment CCTV, $85K/crew salary, $45/ft CIPP lining

## Tech Stack

- Python 3.x
- Dash / Plotly
- NumPy / Pandas
- SciPy (optimization)

## Run

```bash
pip install dash plotly numpy pandas scipy
python cawd_dashboard.py

---

## Running the Dashboard

```bash
pip install dash plotly numpy pandas
python cawd_dashboard.py
# Open browser to http://127.0.0.1:8050
