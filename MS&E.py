"""
CAWD Sewer System Risk & Decision Support Model
Stanford MS&E 250B

Interactive Dashboard with:
- Spatial risk heat map
- Real-time Monte Carlo simulation
- Fault Tree spill probability decomposition (Slide 39)
- Lagrangian Budget Optimizer (Slide 40)
- Policy comparison

To run:
    python cawd_dashboard.py
Then open browser to http://127.0.0.1:8050/
"""

import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from dash import Dash, html, dcc, Input, Output, State, callback
import json
from scipy.optimize import minimize

# ============================================================================
# CONFIGURATION
# ============================================================================

RANDOM_SEED = 42
CURRENT_YEAR = 2025
PLANNING_HORIZON = 10

COSTS = {
    'cleaning_per_segment': 350,
    'cctv_per_segment': 500,
    'emergency_response_base': 5000,
    'repair_minor': 15000,
    'repair_major': 75000,
    'cipp_lining_per_ft': 45,
    'fine_cat3_per_gallon': 1.0,
    'fine_cat2_per_gallon': 5.0,
    'fine_cat1_per_gallon': 10.0,
    'fine_cat1_asbs_per_gallon': 25.0,
    'environmental_remediation_cat1': 50000,
    'environmental_remediation_asbs': 200000,
    'crew_annual_salary': 85000,
}


# ============================================================================
# NETWORK GENERATOR — Synthetic with spatial coordinates for heat map
# ============================================================================

def generate_network(n_segments=800, seed=RANDOM_SEED):
    """
    Generate synthetic CAWD network with geographic coordinates.
    Centered on Carmel-by-the-Sea area.
    """
    rng = np.random.RandomState(seed)

    center_lat = 36.555
    center_lon = -121.925

    segments = []

    for i in range(n_segments):
        lat = center_lat + rng.normal(0, 0.012)
        lon = center_lon + rng.normal(0, 0.010)

        dist_to_river_ft = max(100, abs(lat - 36.537) * 364000)
        dist_to_bay_ft = max(100, abs(lon - (-121.935)) * 288000)

        era_roll = rng.random()
        if era_roll < 0.60:
            install_year = rng.randint(1950, 1970)
        elif era_roll < 0.80:
            install_year = rng.randint(1970, 1995)
        elif era_roll < 0.92:
            install_year = rng.randint(1995, 2015)
        else:
            install_year = rng.randint(2015, 2025)

        if install_year < 1975:
            material = 'VCP'
        elif install_year < 2000:
            material = rng.choice(['VCP', 'PVC'], p=[0.3, 0.7])
        else:
            material = 'PVC'

        diameter = rng.choice([6, 8, 10, 12, 15, 18, 24],
                              p=[0.15, 0.35, 0.15, 0.15, 0.10, 0.05, 0.05])
        length_ft = rng.uniform(150, 400)

        if dist_to_bay_ft < 1500 or dist_to_river_ft < 500:
            gw = rng.choice(['high', 'moderate', 'low'], p=[0.7, 0.25, 0.05])
        elif dist_to_bay_ft < 4000:
            gw = rng.choice(['high', 'moderate', 'low'], p=[0.3, 0.5, 0.2])
        else:
            gw = rng.choice(['high', 'moderate', 'low'], p=[0.1, 0.4, 0.5])

        root_risk = rng.choice(['high', 'moderate', 'low'], p=[0.35, 0.40, 0.25])
        soil_corr = rng.choice(['high', 'moderate', 'low'], p=[0.3, 0.45, 0.25])
        connects_storm = rng.random() < 0.15

        age = CURRENT_YEAR - install_year
        if age > 50:
            cctv = rng.choice([0, 2, 3, 4, 5], p=[0.40, 0.05, 0.20, 0.25, 0.10])
        elif age > 30:
            cctv = rng.choice([0, 1, 2, 3, 4], p=[0.50, 0.10, 0.15, 0.15, 0.10])
        else:
            cctv = rng.choice([0, 1, 2, 3], p=[0.60, 0.20, 0.15, 0.05])

        n_past_failures = 0
        if age > 40 and rng.random() < 0.15:
            n_past_failures = rng.randint(1, 4)

        last_cleaned = rng.randint(max(install_year, CURRENT_YEAR - 8), CURRENT_YEAR)
        last_inspected = rng.randint(max(install_year, CURRENT_YEAR - 12), CURRENT_YEAR)

        # Generate cleaning scores (1-4 scale) for synthetic data
        if age > 50 and material == 'VCP':
            last_roots = rng.choice([1, 2, 3, 4], p=[0.15, 0.25, 0.35, 0.25])
            last_grease = rng.choice([1, 2, 3, 4], p=[0.30, 0.30, 0.25, 0.15])
        elif age > 30:
            last_roots = rng.choice([1, 2, 3, 4], p=[0.30, 0.35, 0.25, 0.10])
            last_grease = rng.choice([1, 2, 3, 4], p=[0.40, 0.30, 0.20, 0.10])
        else:
            last_roots = rng.choice([1, 2, 3, 4], p=[0.60, 0.25, 0.10, 0.05])
            last_grease = rng.choice([1, 2, 3, 4], p=[0.55, 0.30, 0.10, 0.05])
        last_debris = rng.choice([1, 2, 3, 4], p=[0.50, 0.30, 0.15, 0.05])
        last_max = max(last_roots, last_grease, last_debris)

        total_spills = 0
        if n_past_failures > 0:
            total_spills = rng.choice([0, 1, 2, 3], p=[0.5, 0.3, 0.15, 0.05])
        total_cleanings = rng.randint(1, max(2, (CURRENT_YEAR - last_cleaned) + 2))

        segments.append({
            'id': i,
            'lat': lat,
            'lon': lon,
            'install_year': install_year,
            'age': age,
            'material': material,
            'diameter': diameter,
            'length_ft': length_ft,
            'dist_to_river_ft': dist_to_river_ft,
            'dist_to_bay_ft': dist_to_bay_ft,
            'connects_storm_drain': connects_storm,
            'groundwater': gw,
            'root_risk': root_risk,
            'soil_corrosivity': soil_corr,
            'cctv_grade': cctv,
            'n_past_failures': n_past_failures,
            'last_cleaned': last_cleaned,
            'last_inspected': last_inspected,
            'last_roots': last_roots,
            'last_grease': last_grease,
            'last_debris': last_debris,
            'last_max': last_max,
            'total_spills': total_spills,
            'total_cleanings': total_cleanings,
        })

    return pd.DataFrame(segments)


# ============================================================================
# SPILL PROBABILITY MODEL — Fault Tree (Slide 39)
# P(T) = P(K) + P(J) + P(H)·P(I|H) + P(N) + P(O)
# ============================================================================

def calculate_spill_probability(segment, year, cleaning_rate, inspection_rate,
                                fog_program=False, root_program=False):
    """
    Implements Slide 39 rare-event approximation:
    P(T) = P(K) + P(J) + P(H)·P(I|H) + P(N) + P(O)

    Where:
        K = Pipe Capacity Overload (I&I driven)
        J = Wet well backup
        H·I = Power failure cascade (main power × generator failure)
        N = Pipe failure (structural + landslide + accident)
        O = Pipe blockage (grease + debris + roots)

    Returns: (total_probability, component_dict)
    """
    current_year = 2025
    pipe_age = current_year + year - segment.get('install_year', 1960)
    material = segment.get('material', 'VCP')
    gw_depth = segment.get('groundwater_depth', 10)

    # Scoring from cleaning data (1-4 scale)
    last_debris = segment.get('last_debris', 1)
    last_grease = segment.get('last_grease', 1)
    last_roots = segment.get('last_roots', 1)
    total_spills = segment.get('total_spills', 0)

    # Time since last cleaning (years)
    last_cleaning_year = segment.get('last_cleaning_year',
                                     segment.get('last_cleaned', 2020))
    years_since_cleaning = max(0, current_year + year - last_cleaning_year)

    # Material vulnerability factors
    material_factors = {
        'VCP': {'root': 1.0, 'grease': 0.8, 'structural': 0.7, 'ii': 0.8},
        'PVC': {'root': 0.3, 'grease': 0.6, 'structural': 0.3, 'ii': 0.3},
        'CIPP': {'root': 0.2, 'grease': 0.5, 'structural': 0.2, 'ii': 0.2},
        'HDPE': {'root': 0.2, 'grease': 0.5, 'structural': 0.2, 'ii': 0.2},
        'STEEL': {'root': 0.4, 'grease': 0.7, 'structural': 0.8, 'ii': 0.6},
        'TRUSS': {'root': 0.5, 'grease': 0.7, 'structural': 0.6, 'ii': 0.5},
        'DI': {'root': 0.3, 'grease': 0.6, 'structural': 0.4, 'ii': 0.3},
    }
    mat_key = str(material).upper().strip()
    if 'VCP' in mat_key:
        mat_key = 'VCP'
    elif 'PVC' in mat_key:
        mat_key = 'PVC'
    elif 'HDPE' in mat_key:
        mat_key = 'HDPE'
    elif 'CIPP' in mat_key:
        mat_key = 'CIPP'
    elif 'DUCTILE' in mat_key or mat_key == 'DI':
        mat_key = 'DI'
    mf = material_factors.get(mat_key, material_factors['VCP'])

    # --- P(K): I&I Overload ---
    base_ii = 0.008
    gw_factor = np.clip(1.0 + (15 - gw_depth) * 0.05, 0.5, 2.0)
    age_joint_factor = np.clip(1.0 + (pipe_age - 40) * 0.01, 0.8, 2.0)
    p_k = base_ii * gw_factor * age_joint_factor * mf['ii']
    if inspection_rate > 0.15:
        p_k *= 0.85

    # --- P(J): Wet well backup ---
    p_j = 0.003

    # --- P(H)·P(I|H): Power failure cascade ---
    p_h = 0.015
    p_i_given_h = 0.05
    p_hi = p_h * p_i_given_h

    # --- P(N): Pipe Failure ---
    beta_map = {'VCP': 2.0, 'PVC': 1.5, 'CIPP': 1.5, 'HDPE': 1.5,
                'STEEL': 2.5, 'TRUSS': 2.2, 'DI': 1.8}
    beta = beta_map.get(mat_key, 2.0)

    base_life = {'VCP': 80, 'PVC': 100, 'CIPP': 50, 'HDPE': 100,
                 'STEEL': 60, 'TRUSS': 55, 'DI': 90}
    eta = base_life.get(mat_key, 75)

    t = pipe_age
    if t > 0 and eta > 0:
        p_structural = 1.0 - np.exp(-((t / eta) ** beta))
        if t > 1:
            p_prev = 1.0 - np.exp(-(((t - 1) / eta) ** beta))
            p_structural_annual = (p_structural - p_prev) / (1 - p_prev + 1e-10)
        else:
            p_structural_annual = p_structural
    else:
        p_structural_annual = 0.001

    p_structural_annual = float(np.clip(p_structural_annual, 0.0005, 0.15)) * mf['structural']
    if inspection_rate < 0.1:
        p_structural_annual *= 1.2

    p_landslide = 0.001
    p_accident = 0.0005
    p_n = p_structural_annual + p_landslide + p_accident

    # --- P(O): Blockage = roots + grease + debris ---
    # Root intrusion (56% of CAWD spills per Slide 27)
    base_root = 0.015
    root_score_multiplier = {1: 0.3, 2: 0.8, 3: 1.5, 4: 3.0}
    root_mult = root_score_multiplier.get(int(last_roots), 1.0)
    time_factor = float(np.clip(years_since_cleaning / 2.0, 0.5, 3.0))
    cleaning_effect = float(np.clip(1.0 - cleaning_rate * 1.5, 0.3, 1.0))
    root_program_effect = 0.6 if root_program else 1.0
    p_roots = base_root * root_mult * time_factor * mf['root'] * cleaning_effect * root_program_effect
    if total_spills > 0:
        p_roots *= (1.0 + 0.3 * min(total_spills, 3))

    # Grease buildup (27% of CAWD spills)
    base_grease = 0.008
    grease_score_multiplier = {1: 0.3, 2: 0.8, 3: 1.8, 4: 3.5}
    grease_mult = grease_score_multiplier.get(int(last_grease), 1.0)
    grease_time_factor = float(np.clip(years_since_cleaning / 1.5, 0.5, 3.5))
    fog_effect = 0.5 if fog_program else 1.0
    p_grease = base_grease * grease_mult * grease_time_factor * mf['grease'] * cleaning_effect * fog_effect

    # Debris
    base_debris = 0.004
    debris_score_multiplier = {1: 0.3, 2: 0.7, 3: 1.5, 4: 2.5}
    debris_mult = debris_score_multiplier.get(int(last_debris), 1.0)
    p_debris = base_debris * debris_mult * float(np.clip(years_since_cleaning / 2.5, 0.5, 2.5)) * cleaning_effect

    p_o = p_roots + p_grease + p_debris

    # --- Total ---
    p_total = p_k + p_j + p_hi + p_n + p_o
    p_total = min(p_total, 0.95)

    components = {
        'ii_overload': round(float(p_k), 6),
        'wetwell_backup': round(float(p_j), 6),
        'power_cascade': round(float(p_hi), 6),
        'pipe_failure': round(float(p_n), 6),
        'pipe_failure_structural': round(float(p_structural_annual), 6),
        'pipe_failure_landslide': round(float(p_landslide), 6),
        'pipe_failure_accident': round(float(p_accident), 6),
        'blockage': round(float(p_o), 6),
        'blockage_roots': round(float(p_roots), 6),
        'blockage_grease': round(float(p_grease), 6),
        'blockage_debris': round(float(p_debris), 6),
        'total': round(float(p_total), 6),
    }

    return p_total, components


def prepare_segment_from_row(row):
    """
    Converts a row from either the CAWD cleaning CSV or synthetic network
    into the dict expected by calculate_spill_probability().
    Works with both column naming conventions.
    """
    def safe_int(val, default=1):
        try:
            if pd.notna(val):
                return int(val)
        except (ValueError, TypeError):
            pass
        return default

    # Try multiple column name variants
    install_year = safe_int(
        row.get('install_year', row.get('InstallYear', 1960)), 1960)
    diameter = safe_int(
        row.get('diameter', row.get('Diameter\n(in)', row.get('Diameter', 8))), 8)
    length = row.get('length_ft', row.get('Length\n(ft)', row.get('Length', 300)))

    material = str(row.get('material', row.get('Material', 'VCP'))).strip()

    last_cleaned = row.get('last_cleaned', None)
    if last_cleaned is None:
        last_clean_raw = row.get('LastCleaning', None)
        if pd.notna(last_clean_raw):
            try:
                last_cleaned = pd.to_datetime(last_clean_raw).year
            except Exception:
                last_cleaned = 2020
        else:
            last_cleaned = 2015
    last_cleaned = safe_int(last_cleaned, 2020)

    return {
        'install_year': install_year,
        'diameter': diameter,
        'length': length,
        'material': material,
        'last_cleaned': last_cleaned,
        'last_cleaning_year': last_cleaned,
        'total_cleanings': safe_int(
            row.get('total_cleanings', row.get('Total\nCleanings',
                    row.get('TotalCleanings', 1))), 1),
        'total_spills': safe_int(
            row.get('total_spills', row.get('Total\nSpills',
                    row.get('TotalSpills', 0))), 0),
        'last_debris': safe_int(
            row.get('last_debris', row.get('Last\nDebris',
                    row.get('LastDebris', 1))), 1),
        'last_grease': safe_int(
            row.get('last_grease', row.get('Last\nGrease',
                    row.get('LastGrease', 1))), 1),
        'last_roots': safe_int(
            row.get('last_roots', row.get('Last\nRoots',
                    row.get('LastRoots', 1))), 1),
        'last_max': safe_int(
            row.get('last_max', row.get('Last\nMax',
                    row.get('LastMax', 1))), 1),
        'groundwater_depth': row.get('groundwater_depth', 10),
    }


# ============================================================================
# LEVEL 1 & 2 — Condition Score + Failure Probability (Original Model)
# ============================================================================

def compute_pipe_risk(df, year, cleaning_rate, inspection_rate,
                      root_treatment, grease_program):
    """
    Compute condition score and failure probability for every pipe.
    Uses the original Weibull + condition model for the main dashboard,
    PLUS the fault tree model for the decomposition panel.
    """
    results = df.copy()
    rng = np.random.RandomState(42)

    if cleaning_rate > 0:
        avg_clean_interval = 1.0 / cleaning_rate
    else:
        avg_clean_interval = 20

    if inspection_rate > 0:
        avg_inspect_interval = 1.0 / inspection_rate
    else:
        avg_inspect_interval = 20

    base_ysc = year - df['last_cleaned']
    policy_ysc = np.minimum(base_ysc, avg_clean_interval + rng.exponential(1, len(df)))
    results['years_since_cleaning'] = np.maximum(0, policy_ysc)

    base_ysi = year - df['last_inspected']
    policy_ysi = np.minimum(base_ysi, avg_inspect_interval + rng.exponential(1, len(df)))
    results['years_since_inspection'] = np.maximum(0, policy_ysi)

    # --- Condition Score ---
    score = np.zeros(len(df))
    material_rate = df['material'].map({'VCP': 0.012, 'PVC': 0.005, 'DI': 0.008})
    material_rate = material_rate.fillna(0.010)
    score += df['age'] * material_rate

    gw_factor = df['groundwater'].map({'high': 0.15, 'moderate': 0.08, 'low': 0.02})
    score += gw_factor

    root_factor = df['root_risk'].map({'high': 0.12, 'moderate': 0.06, 'low': 0.01})
    if root_treatment:
        root_factor = root_factor * 0.4
    score += root_factor

    soil_factor = df['soil_corrosivity'].map({'high': 0.10, 'moderate': 0.05, 'low': 0.01})
    score += soil_factor

    ysc = results['years_since_cleaning']
    score += np.where(ysc > 5, 0.05 * (ysc - 5), 0)
    score += np.where(ysc > 3, 0.02, 0)

    if grease_program:
        score -= 0.03

    known_mask = df['cctv_grade'] > 0
    score += np.where(known_mask, (df['cctv_grade'] - 1) * 0.08, 0)
    score += df['n_past_failures'] * 0.10
    score += np.where(df['diameter'] <= 8, 0.05, 0)

    condition = 1.0 / (1.0 + np.exp(-2.0 * (score - 0.5)))
    results['condition_score'] = np.clip(condition, 0.01, 0.99)

    # --- Weibull Failure Probability ---
    beta_map = {'VCP': 2.5, 'PVC': 2.0, 'DI': 2.2}
    eta_map = {'VCP': 70, 'PVC': 100, 'DI': 80}

    beta = df['material'].map(beta_map).fillna(2.5).values
    eta = df['material'].map(eta_map).fillna(70).values

    gw_mult = df['groundwater'].map({'high': 0.75, 'moderate': 0.90, 'low': 1.0}).values
    root_mult = df['root_risk'].map({'high': 0.80, 'moderate': 0.90, 'low': 1.0}).values
    soil_mult = df['soil_corrosivity'].map({'high': 0.85, 'moderate': 0.95, 'low': 1.0}).values

    eta_adj = eta * gw_mult * root_mult * soil_mult

    maint_adder = np.where(ysc > 5, (ysc - 5) * 1.5, 0)
    maint_adder += np.where(ysc > 3, (ysc - 3) * 0.5, 0)
    effective_age = df['age'].values + maint_adder

    hazard = (beta / eta_adj) * (np.maximum(effective_age, 1) / eta_adj) ** (beta - 1)
    annual_prob = 1.0 - np.exp(-hazard)

    ysi = results['years_since_inspection']
    inspection_known = ysi <= 3
    annual_prob = np.where(
        inspection_known,
        annual_prob * (0.5 + results['condition_score']),
        annual_prob * 1.3 + 0.005
    )

    results['failure_prob'] = np.clip(annual_prob, 0.001, 0.50)

    # --- Consequence Score ---
    consequence = np.ones(len(df))
    consequence = np.where(df['dist_to_river_ft'] < 200, 10.0, consequence)
    consequence = np.where(
        (df['dist_to_river_ft'] >= 200) & (df['dist_to_river_ft'] < 1000),
        5.0, consequence)
    consequence = np.where(
        (df['dist_to_river_ft'] >= 1000) & (df['dist_to_river_ft'] < 3000),
        2.0, consequence)
    consequence = np.where(df['dist_to_bay_ft'] < 500,
                           np.maximum(consequence, 15.0), consequence)
    consequence = np.where(
        (df['dist_to_bay_ft'] >= 500) & (df['dist_to_bay_ft'] < 2000),
        np.maximum(consequence, 6.0), consequence)
    consequence = np.where(df['connects_storm_drain'], consequence * 1.5, consequence)
    consequence *= (df['diameter'] / 8.0) ** 0.5

    results['consequence_score'] = consequence
    results['risk_score'] = results['failure_prob'] * results['consequence_score']

    return results


# ============================================================================
# MONTE CARLO SIMULATION
# ============================================================================

def run_monte_carlo(df_risk, num_crews, replacement_budget, n_sims=500):
    """
    Quick Monte Carlo for dashboard responsiveness.
    Returns distribution of annual costs and SSO events.
    """
    rng = np.random.RandomState(42)

    fail_probs = df_risk['failure_prob'].values
    diameters = df_risk['diameter'].values
    dist_river = df_risk['dist_to_river_ft'].values
    dist_bay = df_risk['dist_to_bay_ft'].values
    connects_storm = df_risk['connects_storm_drain'].values
    lengths = df_risk['length_ft'].values
    risk_scores = df_risk['risk_score'].values

    n_pipes = len(df_risk)

    replaced = np.zeros(n_pipes, dtype=bool)
    if replacement_budget > 0:
        replace_costs = lengths * COSTS['cipp_lining_per_ft']
        sorted_idx = np.argsort(-risk_scores)
        budget_remaining = replacement_budget
        for idx in sorted_idx:
            if budget_remaining >= replace_costs[idx]:
                budget_remaining -= replace_costs[idx]
                replaced[idx] = True

    base_response = {1: 2.5, 2: 1.5, 3: 1.0, 4: 0.75, 5: 0.5, 6: 0.4}
    base_rt = base_response.get(num_crews, max(0.3, 3.0 / num_crews))

    annual_results = []

    for sim_idx in range(n_sims):
        total_cost = 0
        total_ssos = 0
        total_volume = 0
        total_cat1 = 0
        total_fines = 0

        for year_offset in range(PLANNING_HORIZON):
            year_cost = num_crews * COSTS['crew_annual_salary']
            year_cost += replacement_budget / PLANNING_HORIZON
            year_sso = 0

            random_draws = rng.random(n_pipes)
            failures = (random_draws < fail_probs) & (~replaced)

            for pipe_idx in np.where(failures)[0]:
                year_sso += 1
                rt = max(0.15, rng.lognormal(np.log(base_rt), 0.4))
                detection_delay = rng.exponential(0.5)
                total_hours = rt + detection_delay

                diam_factor = (diameters[pipe_idx] / 8.0) ** 1.5
                base_flow = 50 * diam_factor
                volume = base_flow * 60 * total_hours * rng.lognormal(0, 0.5)

                if rng.random() < 0.4:
                    volume *= rng.uniform(1.5, 4.0)

                volume = max(10, volume)
                total_volume += volume

                reaches_water = False
                reaches_asbs = False

                if dist_river[pipe_idx] < 200:
                    reaches_water = rng.random() < 0.80
                elif dist_river[pipe_idx] < 1000:
                    reaches_water = rng.random() < 0.30
                elif connects_storm[pipe_idx]:
                    reaches_water = rng.random() < 0.50

                if dist_bay[pipe_idx] < 500:
                    reaches_asbs = rng.random() < 0.60
                elif dist_bay[pipe_idx] < 2000 and connects_storm[pipe_idx]:
                    reaches_asbs = rng.random() < 0.20

                if reaches_water or reaches_asbs:
                    total_cat1 += 1

                repair = (COSTS['repair_major'] if rng.random() < 0.3
                          else COSTS['repair_minor'])
                repair += COSTS['emergency_response_base']

                if reaches_asbs:
                    fine = volume * COSTS['fine_cat1_asbs_per_gallon']
                    env_cost = COSTS['environmental_remediation_asbs']
                elif reaches_water:
                    fine = volume * COSTS['fine_cat1_per_gallon']
                    env_cost = COSTS['environmental_remediation_cat1']
                elif volume > 1000:
                    fine = volume * COSTS['fine_cat2_per_gallon']
                    env_cost = rng.uniform(5000, 20000)
                else:
                    fine = volume * COSTS['fine_cat3_per_gallon']
                    env_cost = rng.uniform(0, 5000)

                year_cost += repair + fine + env_cost
                total_fines += fine

            total_cost += year_cost
            total_ssos += year_sso

        annual_results.append({
            'total_cost': total_cost,
            'sso_events': total_ssos,
            'spill_volume': total_volume,
            'cat1_events': total_cat1,
            'total_fines': total_fines,
            'pipes_replaced': replaced.sum(),
        })

    return pd.DataFrame(annual_results)


# ============================================================================
# LAGRANGIAN OPTIMIZATION (Slide 40)
# ============================================================================

def lagrangian_optimize(network_segments, total_om_budget):
    """
    Minimize: Expected Annual SSO Damage + O&M Cost
    Subject to: I_PS + I_SC + I_RM <= total_om_budget

    Decision variables (x):
        x[0] = cleaning_rate
        x[1] = inspection_rate
        x[2] = crew_count
        x[3] = root_program_spend
        x[4] = fog_program_spend
    """
    n_segments = len(network_segments)
    COST_CLEAN = 350
    COST_CCTV = 500
    COST_CREW = 85000
    ROOT_THRESHOLD = 25000
    FOG_THRESHOLD = 15000

    def compute_expected_damage(x):
        cleaning_rate, inspection_rate, crew_count, root_spend, fog_spend = x
        root_program = root_spend >= ROOT_THRESHOLD
        fog_program = fog_spend >= FOG_THRESHOLD

        response_minutes = {1: 180, 2: 120, 3: 90, 4: 60, 5: 50, 6: 45, 7: 40}
        resp_time = response_minutes.get(int(round(np.clip(crew_count, 1, 7))), 90)

        total_damage = 0
        sample_size = min(200, n_segments)
        rng = np.random.RandomState(42)
        indices = rng.choice(n_segments, sample_size, replace=False)

        for idx in indices:
            seg = network_segments[idx]
            p_spill, _ = calculate_spill_probability(
                seg, year=0,
                cleaning_rate=cleaning_rate,
                inspection_rate=inspection_rate,
                fog_program=fog_program,
                root_program=root_program
            )
            diam = seg.get('diameter', 8)
            spill_volume = (diam ** 2) * 0.5 * (resp_time / 60.0) * 7.48
            spill_cost = min(spill_volume * 15 + 5000, 500000)
            total_damage += p_spill * spill_cost

        return total_damage * (n_segments / sample_size)

    def total_cost(x):
        i_ps = x[1] * COST_CCTV * n_segments
        i_sc = x[3] + x[4]
        i_rm = x[0] * COST_CLEAN * n_segments + x[2] * COST_CREW
        return i_ps + i_sc + i_rm + compute_expected_damage(x)

    def budget_constraint(x):
        i_ps = x[1] * COST_CCTV * n_segments
        i_sc = x[3] + x[4]
        i_rm = x[0] * COST_CLEAN * n_segments + x[2] * COST_CREW
        return total_om_budget - (i_ps + i_sc + i_rm)

    bounds = [
        (0.05, 0.60), (0.02, 0.35), (2, 7), (0, 60000), (0, 40000)
    ]
    x0 = [0.15, 0.10, 4, 20000, 10000]
    constraints = [{'type': 'ineq', 'fun': budget_constraint}]

    result = minimize(total_cost, x0, method='SLSQP', bounds=bounds,
                      constraints=constraints,
                      options={'maxiter': 200, 'ftol': 1e-6, 'disp': False})

    # Shadow price
    shadow_price = None
    if result.success:
        eps = 1000
        def budget_plus(x):
            i_ps = x[1] * COST_CCTV * n_segments
            i_sc = x[3] + x[4]
            i_rm = x[0] * COST_CLEAN * n_segments + x[2] * COST_CREW
            return (total_om_budget + eps) - (i_ps + i_sc + i_rm)

        result_plus = minimize(total_cost, result.x, method='SLSQP', bounds=bounds,
                               constraints=[{'type': 'ineq', 'fun': budget_plus}],
                               options={'maxiter': 100, 'ftol': 1e-6, 'disp': False})
        if result_plus.success:
            shadow_price = (result.fun - result_plus.fun) / eps

    opt = result.x
    i_ps_opt = opt[1] * COST_CCTV * n_segments
    i_sc_opt = opt[3] + opt[4]
    i_rm_opt = opt[0] * COST_CLEAN * n_segments + opt[2] * COST_CREW

    return {
        'success': result.success,
        'optimal_cleaning_rate': round(opt[0], 4),
        'optimal_inspection_rate': round(opt[1], 4),
        'optimal_crew_count': int(round(opt[2])),
        'optimal_root_spend': round(opt[3], 0),
        'optimal_fog_spend': round(opt[4], 0),
        'minimum_total_cost': round(result.fun, 0),
        'expected_damage_at_optimum': round(compute_expected_damage(opt), 0),
        'om_spend_at_optimum': round(i_ps_opt + i_sc_opt + i_rm_opt, 0),
        'i_ps': round(i_ps_opt, 0),
        'i_sc': round(i_sc_opt, 0),
        'i_rm': round(i_rm_opt, 0),
        'shadow_price': round(shadow_price, 4) if shadow_price is not None else None,
        'shadow_price_interpretation': (
            f"Each additional $1 of O&M budget reduces expected annual cost by "
            f"${abs(shadow_price):.2f}" if shadow_price is not None else "Could not compute"
        ),
        'budget_utilization': round(
            (i_ps_opt + i_sc_opt + i_rm_opt) / total_om_budget * 100, 1),
    }


# ============================================================================
# DATA LOADING
# ============================================================================

CLEANING_DATA_PATH = 'cawd_cleaning_data.csv'

print("Initializing CAWD network...")
NETWORK_DF = generate_network(n_segments=800)

if os.path.exists(CLEANING_DATA_PATH):
    CLEANING_DF = pd.read_csv(CLEANING_DATA_PATH)
    print(f"✅ Loaded {len(CLEANING_DF)} segments from CAWD cleaning data")
else:
    CLEANING_DF = None
    print("⚠️ No cleaning CSV found — using synthetic network for all panels")

print(f"Created {len(NETWORK_DF)} synthetic pipe segments")


# ============================================================================
# DASH APPLICATION
# ============================================================================

app = Dash(__name__)
app.title = "CAWD Sewer Risk Dashboard"

COLORS = {
    'background': '#1a1a2e',
    'card': '#16213e',
    'accent': '#0f3460',
    'highlight': '#e94560',
    'text': '#eee',
    'text_secondary': '#aaa',
}

# ============================================================================
# LAYOUT
# ============================================================================

app.layout = html.Div(style={
    'backgroundColor': COLORS['background'],
    'minHeight': '100vh',
    'fontFamily': '"Segoe UI", Roboto, sans-serif',
    'color': COLORS['text'],
    'padding': '20px',
}, children=[

    # --- HEADER ---
    html.Div(style={
        'textAlign': 'center', 'marginBottom': '30px', 'padding': '20px',
        'backgroundColor': COLORS['card'], 'borderRadius': '10px',
        'border': f'1px solid {COLORS["accent"]}',
    }, children=[
        html.H1("CAWD Sewer System Risk & Decision Support",
                 style={'margin': '0', 'color': COLORS['highlight']}),
        html.P("Stanford MS&E 250B — Interactive Monte Carlo Policy Simulator",
               style={'margin': '5px 0 0 0', 'color': COLORS['text_secondary']}),
        html.P("Adjust decision levers below → See costs, SSOs, and risk maps update",
               style={'margin': '5px 0 0 0', 'fontSize': '14px',
                      'color': COLORS['text_secondary']}),
    ]),

    # --- CONTROL PANEL + RESULTS ---
    html.Div(style={'display': 'flex', 'gap': '20px', 'flexWrap': 'wrap'}, children=[

        # LEFT: Controls
        html.Div(style={
            'flex': '1', 'minWidth': '350px',
            'backgroundColor': COLORS['card'], 'padding': '20px',
            'borderRadius': '10px', 'border': f'1px solid {COLORS["accent"]}',
        }, children=[
            html.H3("⚙️ Decision Levers", style={'marginTop': '0'}),

            html.Label("Cleaning Rate (% of network per year)",
                        style={'fontWeight': 'bold', 'marginTop': '15px', 'display': 'block'}),
            html.P("Lower = more grease/root buildup goes uncleared",
                   style={'fontSize': '11px', 'color': COLORS['text_secondary'], 'margin': '2px 0'}),
            dcc.Slider(id='cleaning-rate', min=0, max=60, step=5, value=20,
                       marks={i: {'label': f'{i}%',
                                  'style': {'color': '#ffffff', 'fontSize': '12px'}}
                              for i in range(0, 65, 10)},
                       tooltip={'placement': 'bottom', 'always_visible': True}),

            html.Label("CCTV Inspection Rate (% per year)",
                        style={'fontWeight': 'bold', 'marginTop': '20px', 'display': 'block'}),
            html.P("Lower = you don't know which pipes are degrading",
                   style={'fontSize': '11px', 'color': COLORS['text_secondary'], 'margin': '2px 0'}),
            dcc.Slider(id='inspection-rate', min=0, max=50, step=5, value=20,
                       marks={i: {'label': f'{i}%',
                                  'style': {'color': '#ffffff', 'fontSize': '12px'}}
                              for i in range(0, 55, 10)},
                       tooltip={'placement': 'bottom', 'always_visible': True}),

            html.Label("Field Crew Staffing",
                        style={'fontWeight': 'bold', 'marginTop': '20px', 'display': 'block'}),
            html.P("More crews = faster response = less spill volume per SSO",
                   style={'fontSize': '11px', 'color': COLORS['text_secondary'], 'margin': '2px 0'}),
            dcc.Slider(id='num-crews', min=1, max=6, step=1, value=3,
                       marks={i: {'label': str(i),
                                  'style': {'color': '#ffffff', 'fontSize': '12px'}}
                              for i in range(1, 7)},
                       tooltip={'placement': 'bottom', 'always_visible': True}),

            html.Label("Annual Replacement Budget",
                        style={'fontWeight': 'bold', 'marginTop': '20px', 'display': 'block'}),
            html.P("Proactive CIPP lining of highest-risk pipes",
                   style={'fontSize': '11px', 'color': COLORS['text_secondary'], 'margin': '2px 0'}),
            dcc.Slider(id='replacement-budget', min=0, max=5000000, step=250000,
                       value=500000,
                       marks={
                           0: {'label': '$0', 'style': {'color': '#ffffff', 'fontSize': '12px'}},
                           1000000: {'label': '$1M', 'style': {'color': '#ffffff', 'fontSize': '12px'}},
                           2000000: {'label': '$2M', 'style': {'color': '#ffffff', 'fontSize': '12px'}},
                           3000000: {'label': '$3M', 'style': {'color': '#ffffff', 'fontSize': '12px'}},
                           5000000: {'label': '$5M', 'style': {'color': '#ffffff', 'fontSize': '12px'}},
                       },
                       tooltip={'placement': 'bottom', 'always_visible': True}),

            html.Label("Special Programs",
                        style={'fontWeight': 'bold', 'marginTop': '20px', 'display': 'block'}),
            dcc.Checklist(
                id='programs',
                options=[
                    {'label': ' Root Treatment Program ($150/segment/yr)', 'value': 'root'},
                    {'label': ' FOG/Grease Control Program ($25K/yr)', 'value': 'grease'},
                ],
                value=['root'],
                labelStyle={'color': '#ffffff', 'display': 'block',
                            'marginBottom': '10px', 'fontSize': '14px'},
                inputStyle={'marginRight': '8px'},
            ),

            html.Br(),
            html.Button('🔄 Run Simulation', id='run-button', n_clicks=0,
                        style={
                            'width': '100%', 'padding': '15px', 'fontSize': '16px',
                            'fontWeight': 'bold', 'backgroundColor': COLORS['highlight'],
                            'color': 'white', 'border': 'none', 'borderRadius': '8px',
                            'cursor': 'pointer',
                        }),
            html.P("Runs 500 Monte Carlo simulations",
                   style={'textAlign': 'center', 'fontSize': '11px',
                          'color': COLORS['text_secondary']}),
        ]),

        # RIGHT: KPI Summary + Charts
        html.Div(style={'flex': '2', 'minWidth': '500px'}, children=[
            html.Div(id='kpi-cards', style={
                'display': 'flex', 'gap': '15px', 'marginBottom': '20px', 'flexWrap': 'wrap',
            }),

            html.Div(style={
                'backgroundColor': COLORS['card'], 'padding': '15px',
                'borderRadius': '10px', 'border': f'1px solid {COLORS["accent"]}',
                'marginBottom': '20px',
            }, children=[
                dcc.Graph(id='cost-distribution', style={'height': '350px'}),
            ]),

            html.Div(style={
                'backgroundColor': COLORS['card'], 'padding': '15px',
                'borderRadius': '10px', 'border': f'1px solid {COLORS["accent"]}',
            }, children=[
                dcc.Graph(id='sso-distribution', style={'height': '350px'}),
            ]),
        ]),
    ]),

    # --- FAULT TREE DECOMPOSITION ---
    html.Div(style={
        'marginTop': '20px', 'backgroundColor': COLORS['card'], 'padding': '25px',
        'borderRadius': '10px', 'border': f'1px solid {COLORS["accent"]}',
    }, children=[
        html.H3("🎯 Spill Probability Decomposition (Fault Tree — Slide 39)",
                style={'marginTop': '0', 'color': COLORS['highlight']}),
        html.P("P(T) = P(K) + P(J) + P(H)·P(I|H) + P(N) + P(O)",
               style={'color': '#ffffff', 'textAlign': 'center',
                      'fontFamily': 'monospace', 'fontSize': '16px'}),
        html.P("Computed across all network segments with current slider settings.",
               style={'color': COLORS['text_secondary'], 'fontSize': '13px',
                      'textAlign': 'center'}),
        dcc.Graph(id='fault-tree-breakdown-chart', style={'height': '420px'}),
    ]),

    # --- HEAT MAP ---
    html.Div(style={
        'marginTop': '20px', 'backgroundColor': COLORS['card'], 'padding': '20px',
        'borderRadius': '10px', 'border': f'1px solid {COLORS["accent"]}',
    }, children=[
        html.H3("🗺️ Spatial Risk Heat Map", style={'marginTop': '0'}),
        html.P("Each dot is a pipe segment. Color = risk score. "
               "Red zones near Carmel River & Bay are highest priority.",
               style={'color': COLORS['text_secondary'], 'fontSize': '13px'}),
        html.Div(style={'display': 'flex', 'gap': '20px', 'flexWrap': 'wrap'}, children=[
            html.Div(style={'flex': '1', 'minWidth': '400px'}, children=[
                dcc.Graph(id='risk-heatmap', style={'height': '550px'}),
            ]),
            html.Div(style={'flex': '1', 'minWidth': '400px'}, children=[
                dcc.Graph(id='failure-prob-map', style={'height': '550px'}),
            ]),
        ]),
    ]),

    # --- LAGRANGIAN OPTIMIZER ---
    html.Div(style={
        'marginTop': '20px', 'backgroundColor': COLORS['card'], 'padding': '25px',
        'borderRadius': '10px', 'border': f'1px solid {COLORS["highlight"]}',
    }, children=[
        html.H3("⚡ Lagrangian Budget Optimizer (Slide 40)",
                style={'color': COLORS['highlight'], 'textAlign': 'center',
                       'marginTop': '0', 'marginBottom': '15px'}),
        html.P("Finds the optimal allocation of O&M budget across Pipe Surveillance (I_PS), "
               "Source Control (I_SC), and Repairs & Maintenance (I_RM) to minimize "
               "total expected annual cost.",
               style={'color': COLORS['text_secondary'], 'textAlign': 'center',
                      'fontSize': '13px'}),

        html.Div(style={'display': 'flex', 'alignItems': 'center',
                        'justifyContent': 'center', 'gap': '15px',
                        'marginBottom': '20px', 'marginTop': '15px'}, children=[
            html.Label("Total O&M Budget ($)",
                       style={'color': '#ffffff', 'fontWeight': 'bold'}),
            dcc.Input(
                id='lagrangian-budget', type='number', value=1500000,
                min=500000, max=5000000, step=100000,
                style={'width': '200px', 'backgroundColor': COLORS['accent'],
                       'color': '#ffffff', 'border': f'2px solid {COLORS["highlight"]}',
                       'borderRadius': '5px', 'padding': '8px'}
            ),
            html.Button("🔍 Optimize", id='run-lagrangian', n_clicks=0,
                        style={'backgroundColor': COLORS['highlight'], 'color': '#ffffff',
                               'border': 'none', 'borderRadius': '5px',
                               'padding': '10px 25px', 'cursor': 'pointer',
                               'fontWeight': 'bold', 'fontSize': '14px'}),
        ]),

        html.Div(id='lagrangian-results', children=[
            html.P("Click 'Optimize' to find the optimal budget allocation.",
                   style={'color': COLORS['text_secondary'], 'textAlign': 'center',
                          'fontStyle': 'italic'})
        ]),

        html.Div(style={'display': 'flex', 'gap': '10px', 'flexWrap': 'wrap'}, children=[
            dcc.Graph(id='lagrangian-allocation-chart',
                      style={'flex': '1', 'minWidth': '400px'}),
            dcc.Graph(id='lagrangian-comparison-chart',
                      style={'flex': '1', 'minWidth': '400px'}),
        ]),
    ]),

    # --- TRADEOFF CHART ---
    html.Div(style={
        'marginTop': '20px', 'backgroundColor': COLORS['card'], 'padding': '20px',
        'borderRadius': '10px', 'border': f'1px solid {COLORS["accent"]}',
    }, children=[
        html.H3("📊 What-If Analysis", style={'marginTop': '0'}),
        html.P("Shows the current scenario vs. key tradeoffs.",
               style={'color': COLORS['text_secondary'], 'fontSize': '13px'}),
        dcc.Graph(id='tradeoff-chart', style={'height': '400px'}),
    ]),

    # Hidden stores
    dcc.Store(id='risk-data-store'),
    dcc.Store(id='mc-data-store'),
])


# ============================================================================
# CALLBACK: Main Dashboard
# ============================================================================

@app.callback(
    [Output('risk-data-store', 'data'),
     Output('mc-data-store', 'data'),
     Output('kpi-cards', 'children'),
     Output('cost-distribution', 'figure'),
     Output('sso-distribution', 'figure'),
     Output('risk-heatmap', 'figure'),
     Output('failure-prob-map', 'figure'),
     Output('tradeoff-chart', 'figure'),
     Output('fault-tree-breakdown-chart', 'figure')],
    [Input('run-button', 'n_clicks')],
    [State('cleaning-rate', 'value'),
     State('inspection-rate', 'value'),
     State('num-crews', 'value'),
     State('replacement-budget', 'value'),
     State('programs', 'value')],
)
def update_dashboard(n_clicks, cleaning_rate, inspection_rate,
                     num_crews, replacement_budget, programs):

    cleaning_frac = cleaning_rate / 100.0
    inspection_frac = inspection_rate / 100.0
    root_treatment = 'root' in (programs or [])
    grease_program = 'grease' in (programs or [])

    # --- Compute risk ---
    df_risk = compute_pipe_risk(
        NETWORK_DF, CURRENT_YEAR,
        cleaning_frac, inspection_frac,
        root_treatment, grease_program
    )

    # --- Monte Carlo ---
    mc_results = run_monte_carlo(df_risk, num_crews, replacement_budget, n_sims=500)

    # --- Maintenance cost ---
    n_segments = len(NETWORK_DF)
    annual_maintenance = (
        int(n_segments * cleaning_frac) * COSTS['cleaning_per_segment']
        + int(n_segments * inspection_frac) * COSTS['cctv_per_segment']
        + num_crews * COSTS['crew_annual_salary']
    )
    if root_treatment:
        high_root = (NETWORK_DF['root_risk'] == 'high').sum()
        annual_maintenance += high_root * 150
    if grease_program:
        annual_maintenance += 25000

    # ---- KPI CARDS ----
    mean_cost = mc_results['total_cost'].mean()
    p95_cost = mc_results['total_cost'].quantile(0.95)
    mean_sso = mc_results['sso_events'].mean()
    mean_cat1 = mc_results['cat1_events'].mean()
    mean_fines = mc_results['total_fines'].mean()
    pipes_replaced = mc_results['pipes_replaced'].iloc[0]

    def make_kpi_card(title, value, subtitle, color):
        return html.Div(style={
            'flex': '1', 'minWidth': '140px',
            'backgroundColor': COLORS['accent'], 'padding': '15px',
            'borderRadius': '8px', 'textAlign': 'center',
            'borderLeft': f'4px solid {color}',
        }, children=[
            html.P(title, style={'margin': '0', 'fontSize': '12px',
                                  'color': COLORS['text_secondary']}),
            html.H2(value, style={'margin': '5px 0', 'color': color}),
            html.P(subtitle, style={'margin': '0', 'fontSize': '11px',
                                     'color': COLORS['text_secondary']}),
        ])

    kpi_cards = [
        make_kpi_card(f"Mean {PLANNING_HORIZON}yr Cost",
                      f"${mean_cost/1e6:.1f}M",
                      f"95th pct: ${p95_cost/1e6:.1f}M", '#e94560'),
        make_kpi_card("Mean SSO Events",
                      f"{mean_sso:.0f}",
                      f"over {PLANNING_HORIZON} years", '#FF9800'),
        make_kpi_card("Cat 1 (Surface Water)",
                      f"{mean_cat1:.1f}",
                      "reaches river/bay", '#f44336'),
        make_kpi_card("Mean Total Fines",
                      f"${mean_fines/1e6:.2f}M",
                      f"{PLANNING_HORIZON}-year total", '#FF5722'),
        make_kpi_card("Annual Maintenance",
                      f"${annual_maintenance/1e6:.2f}M",
                      "cleaning+CCTV+staff", '#4CAF50'),
        make_kpi_card("Pipes Replaced",
                      f"{pipes_replaced}",
                      f"of {n_segments} total", '#2196F3'),
    ]

    # ---- COST DISTRIBUTION ----
    fig_cost = go.Figure()
    fig_cost.add_trace(go.Histogram(
        x=mc_results['total_cost'] / 1e6, nbinsx=50,
        marker_color=COLORS['highlight'], opacity=0.8, name='Total Cost',
    ))
    fig_cost.add_vline(x=mean_cost/1e6, line_dash="dash", line_color="white",
                       annotation_text=f"Mean: ${mean_cost/1e6:.1f}M")
    fig_cost.add_vline(x=p95_cost/1e6, line_dash="dot", line_color="#FF9800",
                       annotation_text=f"95th: ${p95_cost/1e6:.1f}M")
    fig_cost.update_layout(
        title=f"Total {PLANNING_HORIZON}-Year Cost Distribution (500 simulations)",
        xaxis_title="Total Cost ($M)", yaxis_title="Frequency",
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font_color=COLORS['text'],
    )

    # ---- SSO DISTRIBUTION ----
    fig_sso = make_subplots(rows=1, cols=2,
                            subplot_titles=["SSO Events Distribution",
                                            "Spill Volume Distribution"])
    fig_sso.add_trace(go.Histogram(
        x=mc_results['sso_events'], nbinsx=40,
        marker_color='#FF9800', opacity=0.8, name='SSO Events',
    ), row=1, col=1)
    fig_sso.add_trace(go.Histogram(
        x=mc_results['spill_volume'] / 1000, nbinsx=40,
        marker_color='#4CAF50', opacity=0.8, name='Spill Volume',
    ), row=1, col=2)
    fig_sso.update_xaxes(title_text=f"SSO Events ({PLANNING_HORIZON}yr)", row=1, col=1)
    fig_sso.update_xaxes(title_text="Spill Volume (×1000 gal)", row=1, col=2)
    fig_sso.update_layout(
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font_color=COLORS['text'], showlegend=False,
    )

    # ---- RISK HEAT MAP ----
    river_lons = [-121.96, -121.94, -121.92, -121.90, -121.88]
    river_lats = [36.537, 36.537, 36.538, 36.539, 36.540]
    bay_lons = [-121.945, -121.940, -121.935, -121.935, -121.940]
    bay_lats = [36.540, 36.550, 36.560, 36.575, 36.580]

    fig_heatmap = go.Figure()
    fig_heatmap.add_trace(go.Scattermap(
        lat=river_lats, lon=river_lons, mode='lines',
        line=dict(width=4, color='#2196F3'), name='Carmel River (approx)',
    ))
    fig_heatmap.add_trace(go.Scattermap(
        lat=bay_lats, lon=bay_lons, mode='lines',
        line=dict(width=4, color='#00BCD4'), name='Carmel Bay / ASBS (approx)',
    ))
    fig_heatmap.add_trace(go.Scattermap(
        lat=df_risk['lat'], lon=df_risk['lon'], mode='markers',
        marker=dict(
            size=6, color=df_risk['risk_score'], colorscale='YlOrRd',
            showscale=True, colorbar=dict(title='Risk<br>Score'),
            cmin=df_risk['risk_score'].quantile(0.05),
            cmax=df_risk['risk_score'].quantile(0.95),
        ),
        text=df_risk.apply(
            lambda r: (f"Pipe {r['id']}<br>Age: {r['age']}yr | {r['material']}<br>"
                       f"Diameter: {r['diameter']}in<br>"
                       f"Failure Prob: {r['failure_prob']:.3f}<br>"
                       f"Risk Score: {r['risk_score']:.3f}<br>"
                       f"CCTV Grade: {r['cctv_grade']}<br>"
                       f"Groundwater: {r['groundwater']}<br>"
                       f"Root Risk: {r['root_risk']}"), axis=1),
        hoverinfo='text', name='Pipe Segments',
    ))
    fig_heatmap.update_layout(
        title="Risk Score (Probability × Consequence)",
        map=dict(style="carto-darkmatter",
                 center=dict(lat=36.555, lon=-121.925), zoom=12),
        paper_bgcolor='rgba(0,0,0,0)', font_color=COLORS['text'],
        margin=dict(l=0, r=0, t=40, b=0),
    )

    # ---- FAILURE PROBABILITY MAP ----
    fig_failmap = go.Figure()
    fig_failmap.add_trace(go.Scattermap(
        lat=river_lats, lon=river_lons, mode='lines',
        line=dict(width=4, color='#2196F3'), name='Carmel River',
    ))
    fig_failmap.add_trace(go.Scattermap(
        lat=bay_lats, lon=bay_lons, mode='lines',
        line=dict(width=4, color='#00BCD4'), name='Carmel Bay / ASBS',
    ))
    fig_failmap.add_trace(go.Scattermap(
        lat=df_risk['lat'], lon=df_risk['lon'], mode='markers',
        marker=dict(
            size=6, color=df_risk['failure_prob'], colorscale='Plasma',
            showscale=True, colorbar=dict(title='Failure<br>Prob'),
        ),
        text=df_risk.apply(
            lambda r: (f"Pipe {r['id']}<br>"
                       f"Failure Prob: {r['failure_prob']:.4f}<br>"
                       f"Condition: {r['condition_score']:.3f}<br>"
                       f"Yrs Since Clean: {r['years_since_cleaning']:.1f}<br>"
                       f"Yrs Since Inspect: {r['years_since_inspection']:.1f}"),
            axis=1),
        hoverinfo='text', name='Failure Probability',
    ))
    fig_failmap.update_layout(
        title="Annual Failure Probability (Weibull + Maintenance State)",
        map=dict(style="carto-darkmatter",
                 center=dict(lat=36.555, lon=-121.925), zoom=12),
        paper_bgcolor='rgba(0,0,0,0)', font_color=COLORS['text'],
        margin=dict(l=0, r=0, t=40, b=0),
    )

    # ---- TRADEOFF CHART ----
    scenarios = [
        ("Your Scenario", cleaning_frac, inspection_frac, num_crews,
         replacement_budget, root_treatment, grease_program),
        ("Do Nothing", 0.05, 0.05, 1, 0, False, False),
        ("Maintenance Only", 0.35, 0.25, 3, 0, True, True),
        ("Capital Only", 0.10, 0.15, 2, 3000000, False, False),
        ("Maximum", 0.45, 0.35, 5, 3000000, True, True),
    ]

    tradeoff_data = []
    for name, cr, ir, nc, rb, rt, gp in scenarios:
        dr = compute_pipe_risk(NETWORK_DF, CURRENT_YEAR, cr, ir, rt, gp)
        mc = run_monte_carlo(dr, nc, rb, n_sims=200)
        n_seg = len(NETWORK_DF)
        maint = (int(n_seg * cr) * COSTS['cleaning_per_segment']
                 + int(n_seg * ir) * COSTS['cctv_per_segment']
                 + nc * COSTS['crew_annual_salary'])
        tradeoff_data.append({
            'Scenario': name,
            'Mean Cost ($M)': mc['total_cost'].mean() / 1e6,
            'Mean SSOs': mc['sso_events'].mean(),
            'Mean Cat1': mc['cat1_events'].mean(),
            'Annual Maint ($K)': maint / 1000,
        })

    tdf = pd.DataFrame(tradeoff_data)
    fig_tradeoff = make_subplots(rows=1, cols=2,
                                 subplot_titles=["Cost vs SSO Events",
                                                 "Annual Maintenance vs Cat 1 Events"])
    colors_scenario = ['#e94560', '#666', '#FF9800', '#2196F3', '#4CAF50']

    for i, row in tdf.iterrows():
        marker_size = 20 if row['Scenario'] == 'Your Scenario' else 12
        marker_symbol = 'star' if row['Scenario'] == 'Your Scenario' else 'circle'

        fig_tradeoff.add_trace(go.Scatter(
            x=[row['Mean Cost ($M)']], y=[row['Mean SSOs']],
            mode='markers+text',
            marker=dict(size=marker_size, color=colors_scenario[i], symbol=marker_symbol),
            text=[row['Scenario']], textposition='top center',
            textfont=dict(size=10), name=row['Scenario'], showlegend=False,
        ), row=1, col=1)

        fig_tradeoff.add_trace(go.Scatter(
            x=[row['Annual Maint ($K)']], y=[row['Mean Cat1']],
            mode='markers+text',
            marker=dict(size=marker_size, color=colors_scenario[i], symbol=marker_symbol),
            text=[row['Scenario']], textposition='top center',
            textfont=dict(size=10), name=row['Scenario'], showlegend=False,
        ), row=1, col=2)

    fig_tradeoff.update_xaxes(title_text=f"Mean Total Cost - {PLANNING_HORIZON}yr ($M)",
                              row=1, col=1)
    fig_tradeoff.update_yaxes(title_text="Mean SSO Events", row=1, col=1)
    fig_tradeoff.update_xaxes(title_text="Annual Maintenance Cost ($K)", row=1, col=2)
    fig_tradeoff.update_yaxes(title_text="Mean Cat 1 Events", row=1, col=2)
    fig_tradeoff.update_layout(
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font_color=COLORS['text'],
    )

    # ---- FAULT TREE BREAKDOWN ----
    avg_components = {
        'P(K)\nI&I Overload': [],
        'P(J)\nWetwell': [],
        'P(H·I)\nPower': [],
        'P(N)\nPipe Failure': [],
        'P(O)\nRoots': [],
        'P(O)\nGrease': [],
        'P(O)\nDebris': [],
    }

    sample_size = min(300, len(NETWORK_DF))
    sample = NETWORK_DF.sample(sample_size, random_state=42)

    for _, srow in sample.iterrows():
        seg = prepare_segment_from_row(srow)
        _, comp = calculate_spill_probability(
            seg, year=0,
            cleaning_rate=cleaning_frac,
            inspection_rate=inspection_frac,
            fog_program=grease_program,
            root_program=root_treatment,
        )
        avg_components['P(K)\nI&I Overload'].append(comp['ii_overload'])
        avg_components['P(J)\nWetwell'].append(comp['wetwell_backup'])
        avg_components['P(H·I)\nPower'].append(comp['power_cascade'])
        avg_components['P(N)\nPipe Failure'].append(comp['pipe_failure'])
        avg_components['P(O)\nRoots'].append(comp['blockage_roots'])
        avg_components['P(O)\nGrease'].append(comp['blockage_grease'])
        avg_components['P(O)\nDebris'].append(comp['blockage_debris'])

    labels = list(avg_components.keys())
    values = [np.mean(v) for v in avg_components.values()]
    bar_colors = ['#00d2ff', '#a0a0a0', '#666666', '#ab47bc',
                  '#e94560', '#f9a825', '#4ecca3']

    total_p = sum(values)
    fig_fault = go.Figure(data=[go.Bar(
        x=labels, y=values,
        marker_color=bar_colors,
        text=[f"{v:.4f}" for v in values],
        textposition='outside',
        textfont=dict(color='#ffffff', size=11),
    )])
    fig_fault.update_layout(
        title=dict(
            text=(f"Average Spill Probability Decomposition — "
                  f"P(T) = {total_p:.4f} ({total_p*100:.2f}%)"),
            font=dict(color='#ffffff', size=14)),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#ffffff'),
        xaxis=dict(gridcolor='#2a2a4e'),
        yaxis=dict(gridcolor='#2a2a4e', title='Annual Probability per Segment'),
        margin=dict(t=50, b=60, l=60, r=20),
        showlegend=False,
    )

    return (
        df_risk.to_json(),
        mc_results.to_json(),
        kpi_cards,
        fig_cost,
        fig_sso,
        fig_heatmap,
        fig_failmap,
        fig_tradeoff,
        fig_fault,
    )


# ============================================================================
# CALLBACK: Lagrangian Optimizer
# ============================================================================

@app.callback(
    [Output('lagrangian-results', 'children'),
     Output('lagrangian-allocation-chart', 'figure'),
     Output('lagrangian-comparison-chart', 'figure')],
    [Input('run-lagrangian', 'n_clicks')],
    [State('lagrangian-budget', 'value')]
)
def run_lagrangian_callback(n_clicks, budget):

    empty_fig = go.Figure()
    empty_fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#a0a0a0'),
        title="Awaiting optimization...",
        template="plotly_dark",
    )

    if n_clicks == 0 or budget is None:
        return (
            [html.P("Click 'Optimize' to run.",
                    style={'color': '#a0a0a0', 'textAlign': 'center'})],
            empty_fig, empty_fig
        )

    # Prepare segments from synthetic network
    segments = []
    for _, row in NETWORK_DF.iterrows():
        segments.append(prepare_segment_from_row(row))

    # Run optimizer
    result = lagrangian_optimize(segments, budget)

    # Build results summary
    if result['success']:
        results_div = html.Div([
            html.Div(style={'display': 'flex', 'gap': '15px', 'marginBottom': '15px',
                            'flexWrap': 'wrap'}, children=[
                html.Div(style={'textAlign': 'center', 'flex': '1', 'minWidth': '120px'},
                         children=[
                    html.H4(f"${result['minimum_total_cost']:,.0f}",
                            style={'color': '#00d2ff', 'margin': '0'}),
                    html.P("Min Total Annual Cost",
                           style={'color': '#a0a0a0', 'fontSize': '11px', 'margin': '0'}),
                ]),
                html.Div(style={'textAlign': 'center', 'flex': '1', 'minWidth': '120px'},
                         children=[
                    html.H4(f"${result['expected_damage_at_optimum']:,.0f}",
                            style={'color': '#e94560', 'margin': '0'}),
                    html.P("Expected SSO Damage",
                           style={'color': '#a0a0a0', 'fontSize': '11px', 'margin': '0'}),
                ]),
                html.Div(style={'textAlign': 'center', 'flex': '1', 'minWidth': '120px'},
                         children=[
                    html.H4(f"{result['optimal_cleaning_rate']*100:.0f}%",
                            style={'color': '#4ecca3', 'margin': '0'}),
                    html.P("Optimal Cleaning Rate",
                           style={'color': '#a0a0a0', 'fontSize': '11px', 'margin': '0'}),
                ]),
                html.Div(style={'textAlign': 'center', 'flex': '1', 'minWidth': '120px'},
                         children=[
                    html.H4(f"{result['optimal_inspection_rate']*100:.0f}%",
                            style={'color': '#f9a825', 'margin': '0'}),
                    html.P("Optimal CCTV Rate",
                           style={'color': '#a0a0a0', 'fontSize': '11px', 'margin': '0'}),
                ]),
                html.Div(style={'textAlign': 'center', 'flex': '1', 'minWidth': '120px'},
                         children=[
                    html.H4(f"{result['optimal_crew_count']}",
                            style={'color': '#ab47bc', 'margin': '0'}),
                    html.P("Optimal Crews",
                           style={'color': '#a0a0a0', 'fontSize': '11px', 'margin': '0'}),
                ]),
            ]),
            html.Div([
                html.P(f"💡 Shadow Price (λ): {result['shadow_price_interpretation']}",
                       style={'color': '#f9a825', 'fontWeight': 'bold', 'textAlign': 'center',
                              'fontSize': '14px', 'backgroundColor': '#1a1a2e',
                              'padding': '10px', 'borderRadius': '5px',
                              'border': '1px solid #f9a825'}),
                html.P(f"Budget utilization: {result['budget_utilization']}%",
                       style={'color': '#a0a0a0', 'textAlign': 'center',
                              'fontSize': '12px', 'marginTop': '5px'}),
            ]),
        ])
    else:
        results_div = html.P(
            "⚠️ Optimization did not converge. Try adjusting budget.",
            style={'color': '#e94560', 'textAlign': 'center'})

    # Allocation pie chart
    alloc_fig = go.Figure(data=[go.Pie(
        labels=['Pipe Surveillance<br>(CCTV)',
                'Source Control<br>(FOG + Roots)',
                'Repairs &<br>Maintenance'],
        values=[result['i_ps'], result['i_sc'], result['i_rm']],
        hole=0.4,
        marker=dict(colors=['#00d2ff', '#4ecca3', '#e94560']),
        textinfo='label+percent',
        textfont=dict(size=12, color='#ffffff'),
    )])
    alloc_fig.update_layout(
        title=dict(text="Optimal Budget Allocation (I = I_PS + I_SC + I_RM)",
                   font=dict(color='#ffffff', size=14)),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#ffffff'), showlegend=False,
        margin=dict(t=50, b=20, l=20, r=20),
    )

    # Comparison bar chart
    comp_fig = go.Figure()
    categories = ['Cleaning\nRate (%)', 'CCTV\nRate (%)', 'Crews',
                  'Root $\n($K)', 'FOG $\n($K)']
    current_vals = [15, 10, 4, 15, 8]
    optimal_vals = [
        result['optimal_cleaning_rate'] * 100,
        result['optimal_inspection_rate'] * 100,
        result['optimal_crew_count'],
        result['optimal_root_spend'] / 1000,
        result['optimal_fog_spend'] / 1000,
    ]

    comp_fig.add_trace(go.Bar(
        name='Current Policy', x=categories, y=current_vals,
        marker_color='#a0a0a0',
        text=[f"{v:.0f}" for v in current_vals],
        textposition='outside', textfont=dict(color='#ffffff')))
    comp_fig.add_trace(go.Bar(
        name='Optimal (Lagrangian)', x=categories, y=optimal_vals,
        marker_color='#e94560',
        text=[f"{v:.0f}" for v in optimal_vals],
        textposition='outside', textfont=dict(color='#ffffff')))
    comp_fig.update_layout(
        title=dict(text="Current vs. Optimal Resource Allocation",
                   font=dict(color='#ffffff', size=14)),
        barmode='group',
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#ffffff'),
        xaxis=dict(gridcolor='#2a2a4e'),
        yaxis=dict(gridcolor='#2a2a4e', title='Value'),
        legend=dict(font=dict(color='#ffffff')),
        margin=dict(t=50, b=60, l=50, r=20),
        template="plotly_dark",
    )

    return results_div, alloc_fig, comp_fig


# ============================================================================
# RUN
# ============================================================================

if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("CAWD Sewer System Risk Dashboard")
    print("=" * 60)
    print("\nStarting server...")
    print("Open your browser to: http://127.0.0.1:8050/")
    print("Press Ctrl+C to stop\n")
    app.run(debug=True, port=8050)
