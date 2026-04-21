# CAWD Sanitary Sewer Overflow (SSO) Risk Decision Support Tool

## What This Tool Does

An interactive dashboard that helps the Carmel Area Wastewater District
evaluate maintenance and capital investment strategies to minimize sewer
overflows across its 90-mile collection system. Users adjust four decision
levers (cleaning rate, inspection rate, crew staffing, replacement budget)
and instantly see how each policy affects predicted SSO frequency, spill
volume, regulatory fines, and total 10-year cost.

---

## How Probabilities Are Calculated

The model uses a **four-level probabilistic framework**:

### Level 1 — Pipe Condition Score (0–100)
Each pipe segment gets a vulnerability score based on weighted physical
and environmental attributes:

| Factor             | Weight | Logic                                      |
|--------------------|--------|---------------------------------------------|
| Age                | 30%    | Older pipes score higher (normalized 0–1)   |
| Material           | 25%    | VCP = 0.7, DI = 0.4, PVC/HDPE = 0.2       |
| Diameter           | 15%    | Smaller pipes clog more easily              |
| Groundwater depth  | 15%    | Shallow water table → more I&I infiltration |
| Soil corrosivity   | 15%    | Higher corrosivity → faster degradation     |
condition_score = 100 × (0.30·age + 0.25·material + 0.15·diameter + 0.15·groundwater + 0.15·soil)



### Level 2 — Annual Failure Probability (Weibull Survival Model)
Each segment's time-to-failure follows a **Weibull distribution**:
P(fail by year t) = 1 − exp(−(t / η)^β)
Where:
- **β (shape)** = 1.5–3.0 depending on material (VCP degrades faster)
- **η (scale)** = effective remaining life, derived from condition score
η = max_life × (1 − condition_score / 100)

**Bayesian adjustment for maintenance:**
- If a segment has NOT been cleaned → multiply failure probability × 1.3
- If a segment has NOT been inspected → widen uncertainty (increase
  variance on β by 20%) because true condition is unknown

This means neglected pipes have both higher risk AND more uncertain risk.

### Level 3 — Consequence Simulation (Monte Carlo)
For each predicted failure, the model runs 5,000+ Monte Carlo iterations
to estimate:

1. **Spill volume** = pipe_diameter² × flow_factor × response_time
   - Response time depends on crew staffing (more crews → faster response)
   - Typical range: 45 min (6 crews) to 180 min (1 crew)

2. **SSO Category assignment:**
   - Category 1: Reaches surface water (Carmel River, Pacific Ocean)
   - Category 2: >1,000 gallons not reaching water
   - Category 3: <1,000 gallons contained

3. **Cost per event:**
   - Cleanup: $5K–$50K based on volume
   - Regulatory fines: $10/gal standard, $25/gal if near ASBS/Carmel Bay
   - Environmental remediation: up to $500K for Category 1 events
   - Proximity to sensitive waters (Carmel Bay ASBS) amplifies fines

### Level 4 — Policy Evaluation (10-Year EAUC)
All costs are rolled into **Equivalent Annual Uniform Cost**:
EAUC = (Maintenance + Capital + Expected_SSO_Damages) / 10

The dashboard compares five pre-built scenarios plus any custom
slider combination:

| Scenario            | Cleaning | Inspection | Crews | Replacement |
|---------------------|----------|------------|-------|-------------|
| Status Quo          | 10%      | 5%         | 2     | $200K/yr    |
| Enhanced Maint.     | 40%      | 30%        | 4     | $200K/yr    |
| Capital Heavy       | 10%      | 5%         | 2     | $3M/yr      |
| Balanced Portfolio  | 30%      | 25%        | 3     | $1M/yr      |
| Maximum Prevention  | 60%      | 50%        | 6     | $5M/yr      |

---

## Current Data Status

⚠️ **The model currently runs on a synthetic 800-segment network** centered
on Carmel-by-the-Sea (36.555°N, 121.925°W). Pipe ages, materials, and
locations are randomly generated to approximate CAWD's known system
characteristics (predominantly 1950s–60s VCP).

**To make this production-ready, we need from CAWD:**
- GIS pipe inventory (material, diameter, age, location per segment)
- CIWQS SSO incident history (dates, volumes, locations, categories)
- NASSCO PACP CCTV inspection grades (if available)
- Maintenance logs (cleaning and repair dates per segment)
- Groundwater monitoring data

---

## Running the Dashboard

```bash
pip install dash plotly numpy pandas
python cawd_dashboard.py
# Open browser to http://127.0.0.1:8050
