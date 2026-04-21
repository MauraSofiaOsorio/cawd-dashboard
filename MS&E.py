"""
CAWD Sewer System Risk & Decision Support Model
Stanford MS&E 250B

Interactive Dashboard Version
- Adjustable parameters via sliders (no CAWD data needed yet)
- Spatial risk heat map
- Real-time Monte Carlo simulation
- Policy comparison

To run:
    python cawd_dashboard.py
Then open browser to http://127.0.0.1:8050/
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from dash import Dash, html, dcc, Input, Output, State, callback
import dash_daq as daq
import json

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
# NETWORK GENERATOR — Now with spatial coordinates for heat map
# ============================================================================

def generate_network(n_segments=800, seed=RANDOM_SEED):
    """
    Generate synthetic CAWD network with geographic coordinates.
    Centered on Carmel-by-the-Sea area.
    Fewer segments for dashboard responsiveness.
    """
    rng = np.random.RandomState(seed)

    # Carmel area approximate bounds
    # Carmel River runs roughly east-west at the south
    # Carmel Bay is to the west
    center_lat = 36.555
    center_lon = -121.925

    segments = []

    for i in range(n_segments):
        # Geographic position — clustered around Carmel
        lat = center_lat + rng.normal(0, 0.012)
        lon = center_lon + rng.normal(0, 0.010)

        # Distance to river (river at roughly lat 36.537)
        dist_to_river_ft = max(100, abs(lat - 36.537) * 364000)

        # Distance to bay (bay at roughly lon -121.935)
        dist_to_bay_ft = max(100, abs(lon - (-121.935)) * 288000)

        # Installation year
        era_roll = rng.random()
        if era_roll < 0.60:
            install_year = rng.randint(1950, 1970)
        elif era_roll < 0.80:
            install_year = rng.randint(1970, 1995)
        elif era_roll < 0.92:
            install_year = rng.randint(1995, 2015)
        else:
            install_year = rng.randint(2015, 2025)

        # Material
        if install_year < 1975:
            material = 'VCP'
        elif install_year < 2000:
            material = rng.choice(['VCP', 'PVC'], p=[0.3, 0.7])
        else:
            material = 'PVC'

        diameter = rng.choice([6, 8, 10, 12, 15, 18, 24],
                              p=[0.15, 0.35, 0.15, 0.15, 0.10, 0.05, 0.05])

        length_ft = rng.uniform(150, 400)

        # Groundwater
        if dist_to_bay_ft < 1500 or dist_to_river_ft < 500:
            gw = rng.choice(['high', 'moderate', 'low'], p=[0.7, 0.25, 0.05])
        elif dist_to_bay_ft < 4000:
            gw = rng.choice(['high', 'moderate', 'low'], p=[0.3, 0.5, 0.2])
        else:
            gw = rng.choice(['high', 'moderate', 'low'], p=[0.1, 0.4, 0.5])

        root_risk = rng.choice(['high', 'moderate', 'low'], p=[0.35, 0.40, 0.25])
        soil_corr = rng.choice(['high', 'moderate', 'low'], p=[0.3, 0.45, 0.25])

        connects_storm = rng.random() < 0.15

        # CCTV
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
        })

    return pd.DataFrame(segments)


# ============================================================================
# LEVEL 1 & 2 — Condition Score + Failure Probability
# ============================================================================

def compute_pipe_risk(df, year, cleaning_rate, inspection_rate,
                      root_treatment, grease_program):
    """
    Compute condition score and failure probability for every pipe.
    Cleaning rate and inspection rate affect maintenance state.
    """
    results = df.copy()

    # Estimate years since last maintenance based on rates
    # Higher rate = more likely this pipe was recently serviced
    rng = np.random.RandomState(42)

    # Expected time between services = 1 / rate (in years)
    if cleaning_rate > 0:
        avg_clean_interval = 1.0 / cleaning_rate
    else:
        avg_clean_interval = 20

    if inspection_rate > 0:
        avg_inspect_interval = 1.0 / inspection_rate
    else:
        avg_inspect_interval = 20

    # Years since cleaning: use actual data but adjust by policy
    base_ysc = year - df['last_cleaned']
    policy_ysc = np.minimum(base_ysc, avg_clean_interval + rng.exponential(1, len(df)))
    results['years_since_cleaning'] = np.maximum(0, policy_ysc)

    base_ysi = year - df['last_inspected']
    policy_ysi = np.minimum(base_ysi, avg_inspect_interval + rng.exponential(1, len(df)))
    results['years_since_inspection'] = np.maximum(0, policy_ysi)

    # --- Condition Score ---
    score = np.zeros(len(df))

    # Age + material
    material_rate = df['material'].map({'VCP': 0.012, 'PVC': 0.005, 'DI': 0.008})
    score += df['age'] * material_rate

    # Environmental
    gw_factor = df['groundwater'].map({'high': 0.15, 'moderate': 0.08, 'low': 0.02})
    score += gw_factor

    root_factor = df['root_risk'].map({'high': 0.12, 'moderate': 0.06, 'low': 0.01})
    if root_treatment:
        root_factor *= 0.4  # treatment reduces root impact by 60%
    score += root_factor

    soil_factor = df['soil_corrosivity'].map({'high': 0.10, 'moderate': 0.05, 'low': 0.01})
    score += soil_factor

    # Maintenance state
    ysc = results['years_since_cleaning']
    score += np.where(ysc > 5, 0.05 * (ysc - 5), 0)
    score += np.where(ysc > 3, 0.02, 0)

    # Grease program reduces blockage component
    if grease_program:
        score -= 0.03

    # CCTV grade
    known_mask = df['cctv_grade'] > 0
    score += np.where(known_mask, (df['cctv_grade'] - 1) * 0.08, 0)

    # Past failures
    score += df['n_past_failures'] * 0.10

    # Small diameter
    score += np.where(df['diameter'] <= 8, 0.05, 0)

    # Sigmoid
    condition = 1.0 / (1.0 + np.exp(-2.0 * (score - 0.5)))
    results['condition_score'] = np.clip(condition, 0.01, 0.99)

    # --- Weibull Failure Probability ---
    beta_map = {'VCP': 2.5, 'PVC': 2.0, 'DI': 2.2}
    eta_map = {'VCP': 70, 'PVC': 100, 'DI': 80}

    beta = df['material'].map(beta_map).values
    eta = df['material'].map(eta_map).values

    # Environmental adjustment to eta
    gw_mult = df['groundwater'].map({'high': 0.75, 'moderate': 0.90, 'low': 1.0}).values
    root_mult = df['root_risk'].map({'high': 0.80, 'moderate': 0.90, 'low': 1.0}).values
    soil_mult = df['soil_corrosivity'].map({'high': 0.85, 'moderate': 0.95, 'low': 1.0}).values

    eta_adj = eta * gw_mult * root_mult * soil_mult

    # Maintenance effect
    maint_adder = np.where(ysc > 5, (ysc - 5) * 1.5, 0)
    maint_adder += np.where(ysc > 3, (ysc - 3) * 0.5, 0)
    effective_age = df['age'].values + maint_adder

    # Hazard
    hazard = (beta / eta_adj) * (np.maximum(effective_age, 1) / eta_adj) ** (beta - 1)
    annual_prob = 1.0 - np.exp(-hazard)

    # Inspection knowledge adjustment
    ysi = results['years_since_inspection']
    inspection_known = ysi <= 3
    annual_prob = np.where(
        inspection_known,
        annual_prob * (0.5 + results['condition_score']),
        annual_prob * 1.3 + 0.005
    )

    results['failure_prob'] = np.clip(annual_prob, 0.001, 0.50)

    # --- Consequence Score ---
    # Proximity to sensitive waters
    consequence = np.ones(len(df))
    consequence = np.where(df['dist_to_river_ft'] < 200, 10.0, consequence)
    consequence = np.where(
        (df['dist_to_river_ft'] >= 200) & (df['dist_to_river_ft'] < 1000),
        5.0, consequence)
    consequence = np.where(
        (df['dist_to_river_ft'] >= 1000) & (df['dist_to_river_ft'] < 3000),
        2.0, consequence)
    consequence = np.where(df['dist_to_bay_ft'] < 500, np.maximum(consequence, 15.0),
                           consequence)
    consequence = np.where(
        (df['dist_to_bay_ft'] >= 500) & (df['dist_to_bay_ft'] < 2000),
        np.maximum(consequence, 6.0), consequence)
    consequence = np.where(df['connects_storm_drain'], consequence * 1.5, consequence)

    # Larger diameter = larger volume
    consequence *= (df['diameter'] / 8.0) ** 0.5

    results['consequence_score'] = consequence

    # --- Risk Score ---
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
    consequence_scores = df_risk['consequence_score'].values
    diameters = df_risk['diameter'].values
    dist_river = df_risk['dist_to_river_ft'].values
    dist_bay = df_risk['dist_to_bay_ft'].values
    connects_storm = df_risk['connects_storm_drain'].values
    lengths = df_risk['length_ft'].values
    risk_scores = df_risk['risk_score'].values

    n_pipes = len(df_risk)

    # Proactive replacement: remove highest-risk pipes up to budget
    replaced = np.zeros(n_pipes, dtype=bool)
    if replacement_budget > 0:
        replace_costs = lengths * COSTS['cipp_lining_per_ft']
        sorted_idx = np.argsort(-risk_scores)
        budget_remaining = replacement_budget
        for idx in sorted_idx:
            if budget_remaining >= replace_costs[idx]:
                budget_remaining -= replace_costs[idx]
                replaced[idx] = True

    # Response time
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
            year_cost = 0
            year_sso = 0

            # Maintenance costs (already accounted for in cleaning/inspection rates)
            # Just add staffing
            year_cost += num_crews * COSTS['crew_annual_salary']
            year_cost += replacement_budget / PLANNING_HORIZON  # amortize

            # Failures
            random_draws = rng.random(n_pipes)
            failures = (random_draws < fail_probs) & (~replaced)

            for pipe_idx in np.where(failures)[0]:
                year_sso += 1

                # Response time
                rt = max(0.15, rng.lognormal(np.log(base_rt), 0.4))
                detection_delay = rng.exponential(0.5)
                total_hours = rt + detection_delay

                # Volume
                diam_factor = (diameters[pipe_idx] / 8.0) ** 1.5
                base_flow = 50 * diam_factor
                volume = base_flow * 60 * total_hours * rng.lognormal(0, 0.5)

                # Wet weather
                if rng.random() < 0.4:
                    volume *= rng.uniform(1.5, 4.0)

                volume = max(10, volume)
                total_volume += volume

                # Category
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

                # Costs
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
# GENERATE NETWORK (do this once at startup)
# ============================================================================

print("Generating CAWD network...")
NETWORK_DF = generate_network(n_segments=800)
print(f"Created {len(NETWORK_DF)} pipe segments")


# ============================================================================
# DASH APPLICATION
# ============================================================================

app = Dash(__name__)
app.title = "CAWD Sewer Risk Dashboard"

# Color scheme
COLORS = {
    'background': '#1a1a2e',
    'card': '#16213e',
    'accent': '#0f3460',
    'highlight': '#e94560',
    'text': '#eee',
    'text_secondary': '#aaa',
}

app.layout = html.Div(style={
    'backgroundColor': COLORS['background'],
    'minHeight': '100vh',
    'fontFamily': '"Segoe UI", Roboto, sans-serif',
    'color': COLORS['text'],
    'padding': '20px',
}, children=[

    # --- HEADER ---
    html.Div(style={
        'textAlign': 'center',
        'marginBottom': '30px',
        'padding': '20px',
        'backgroundColor': COLORS['card'],
        'borderRadius': '10px',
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
            'flex': '1',
            'minWidth': '350px',
            'backgroundColor': COLORS['card'],
            'padding': '20px',
            'borderRadius': '10px',
            'border': f'1px solid {COLORS["accent"]}',
        }, children=[
            html.H3("⚙️ Decision Levers", style={'marginTop': '0'}),

            # Cleaning Rate
            html.Label("Cleaning Rate (% of network per year)",
                        style={'fontWeight': 'bold', 'marginTop': '15px',
                               'display': 'block'}),
            html.P("Lower = more grease/root buildup goes uncleared",
                   style={'fontSize': '11px', 'color': COLORS['text_secondary'],
                          'margin': '2px 0'}),
            dcc.Slider(id='cleaning-rate', min=0, max=60, step=5, value=20,
                       marks={i: {'label': f'{i}%', 'style': {'color': '#ffffff', 'fontSize': '12px'}} for i in
                              range(0, 65, 10)},
                       tooltip={'placement': 'bottom', 'always_visible': True,
                                'style': {'backgroundColor': '#0f3460', 'color': '#ffffff',
                                          'border': '1px solid #e94560'}},
                       ),
            # Inspection Rate
            html.Label("CCTV Inspection Rate (% per year)",
                        style={'fontWeight': 'bold', 'marginTop': '20px',
                               'display': 'block'}),
            html.P("Lower = you don't know which pipes are degrading",
                   style={'fontSize': '11px', 'color': COLORS['text_secondary'],
                          'margin': '2px 0'}),
            dcc.Slider(id='inspection-rate', min=0, max=50, step=5, value=20,
                       marks={i: {'label': f'{i}%', 'style': {'color': '#ffffff', 'fontSize': '12px'}} for i in
                              range(0, 55, 10)},
                       tooltip={'placement': 'bottom', 'always_visible': True,
                                'style': {'backgroundColor': '#0f3460', 'color': '#ffffff',
                                          'border': '1px solid #e94560'}},
                       ),

            # Crew Staffing
            html.Label("Field Crew Staffing",
                        style={'fontWeight': 'bold', 'marginTop': '20px',
                               'display': 'block'}),
            html.P("More crews = faster response = less spill volume per SSO",
                   style={'fontSize': '11px', 'color': COLORS['text_secondary'],
                          'margin': '2px 0'}),
            dcc.Slider(id='num-crews', min=1, max=6, step=1, value=3,
                       marks={i: {'label': str(i), 'style': {'color': '#ffffff', 'fontSize': '12px'}} for i in
                              range(1, 7)},
                       tooltip={'placement': 'bottom', 'always_visible': True,
                                'style': {'backgroundColor': '#0f3460', 'color': '#ffffff',
                                          'border': '1px solid #e94560'}},
                       ),
            # Replacement Budget
            html.Label("Annual Replacement Budget",
                        style={'fontWeight': 'bold', 'marginTop': '20px',
                               'display': 'block'}),
            html.P("Proactive CIPP lining of highest-risk pipes",
                   style={'fontSize': '11px', 'color': COLORS['text_secondary'],
                          'margin': '2px 0'}),
            dcc.Slider(id='replacement-budget', min=0, max=5000000, step=250000,
                       value=500000,
                       marks={
                           0: {'label': '$0', 'style': {'color': '#ffffff', 'fontSize': '12px'}},
                           1000000: {'label': '$1M', 'style': {'color': '#ffffff', 'fontSize': '12px'}},
                           2000000: {'label': '$2M', 'style': {'color': '#ffffff', 'fontSize': '12px'}},
                           3000000: {'label': '$3M', 'style': {'color': '#ffffff', 'fontSize': '12px'}},
                           5000000: {'label': '$5M', 'style': {'color': '#ffffff', 'fontSize': '12px'}},
                       },
                       tooltip={'placement': 'bottom', 'always_visible': True,
                                'style': {'backgroundColor': '#0f3460', 'color': '#ffffff',
                                          'border': '1px solid #e94560'}},
                       ),
            # Programs
            html.Label("Special Programs",
                        style={'fontWeight': 'bold', 'marginTop': '20px',
                               'display': 'block'}),
            dcc.Checklist(
                id='programs',
                options=[
                    {'label': ' Root Treatment Program ($150/segment/yr)',
                     'value': 'root'},
                    {'label': ' FOG/Grease Control Program ($25K/yr)',
                     'value': 'grease'},
                ],
                value=['root', 'fog'],
                labelStyle={'color': '#ffffff', 'display': 'block', 'marginBottom': '10px', 'fontSize': '14px'},
                inputStyle={'marginRight': '8px'},
            ),

            # Simulation button
            html.Br(),
            html.Button('🔄 Run Simulation', id='run-button', n_clicks=0,
                        style={
                            'width': '100%',
                            'padding': '15px',
                            'fontSize': '16px',
                            'fontWeight': 'bold',
                            'backgroundColor': COLORS['highlight'],
                            'color': 'white',
                            'border': 'none',
                            'borderRadius': '8px',
                            'cursor': 'pointer',
                        }),
            html.P("Runs 500 Monte Carlo simulations",
                   style={'textAlign': 'center', 'fontSize': '11px',
                          'color': COLORS['text_secondary']}),
        ]),

        # RIGHT: KPI Summary Cards
        html.Div(style={
            'flex': '2',
            'minWidth': '500px',
        }, children=[

            # KPI Cards Row
            html.Div(id='kpi-cards', style={
                'display': 'flex', 'gap': '15px', 'marginBottom': '20px',
                'flexWrap': 'wrap',
            }),

            # Cost breakdown
            html.Div(style={
                'backgroundColor': COLORS['card'],
                'padding': '15px',
                'borderRadius': '10px',
                'border': f'1px solid {COLORS["accent"]}',
                'marginBottom': '20px',
            }, children=[
                dcc.Graph(id='cost-distribution', style={'height': '350px'}),
            ]),

            # SSO distribution
            html.Div(style={
                'backgroundColor': COLORS['card'],
                'padding': '15px',
                'borderRadius': '10px',
                'border': f'1px solid {COLORS["accent"]}',
            }, children=[
                dcc.Graph(id='sso-distribution', style={'height': '350px'}),
            ]),
        ]),
    ]),

    # --- HEAT MAP ---
    html.Div(style={
        'marginTop': '20px',
        'backgroundColor': COLORS['card'],
        'padding': '20px',
        'borderRadius': '10px',
        'border': f'1px solid {COLORS["accent"]}',
    }, children=[
        html.H3("🗺️ Spatial Risk Heat Map", style={'marginTop': '0'}),
        html.P("Each dot is a pipe segment. Color = risk score "
               "(probability × consequence). "
               "Red zones near Carmel River & Bay are highest priority.",
               style={'color': COLORS['text_secondary'], 'fontSize': '13px'}),
        html.Div(style={'display': 'flex', 'gap': '20px', 'flexWrap': 'wrap'},
                 children=[
            html.Div(style={'flex': '1', 'minWidth': '400px'}, children=[
                dcc.Graph(id='risk-heatmap', style={'height': '550px'}),
            ]),
            html.Div(style={'flex': '1', 'minWidth': '400px'}, children=[
                dcc.Graph(id='failure-prob-map', style={'height': '550px'}),
            ]),
        ]),
    ]),

    # --- SENSITIVITY TORNADO ---
    html.Div(style={
        'marginTop': '20px',
        'backgroundColor': COLORS['card'],
        'padding': '20px',
        'borderRadius': '10px',
        'border': f'1px solid {COLORS["accent"]}',
    }, children=[
        html.H3("📊 What-If Analysis", style={'marginTop': '0'}),
        html.P("Shows the current scenario vs. key tradeoffs.",
               style={'color': COLORS['text_secondary'], 'fontSize': '13px'}),
        dcc.Graph(id='tradeoff-chart', style={'height': '400px'}),
    ]),

    # Hidden div for intermediate data
    dcc.Store(id='risk-data-store'),
    dcc.Store(id='mc-data-store'),
])


# ============================================================================
# CALLBACKS
# ============================================================================

@callback(
    [Output('risk-data-store', 'data'),
     Output('mc-data-store', 'data'),
     Output('kpi-cards', 'children'),
     Output('cost-distribution', 'figure'),
     Output('sso-distribution', 'figure'),
     Output('risk-heatmap', 'figure'),
     Output('failure-prob-map', 'figure'),
     Output('tradeoff-chart', 'figure')],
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

    # --- Compute risk for all pipes ---
    df_risk = compute_pipe_risk(
        NETWORK_DF, CURRENT_YEAR,
        cleaning_frac, inspection_frac,
        root_treatment, grease_program
    )

    # --- Monte Carlo ---
    mc_results = run_monte_carlo(
        df_risk, num_crews, replacement_budget, n_sims=500
    )

    # --- Maintenance cost calculation ---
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
            'flex': '1',
            'minWidth': '140px',
            'backgroundColor': COLORS['accent'],
            'padding': '15px',
            'borderRadius': '8px',
            'textAlign': 'center',
            'borderLeft': f'4px solid {color}',
        }, children=[
            html.P(title, style={'margin': '0', 'fontSize': '12px',
                                  'color': COLORS['text_secondary']}),
            html.H2(value, style={'margin': '5px 0', 'color': color}),
            html.P(subtitle, style={'margin': '0', 'fontSize': '11px',
                                     'color': COLORS['text_secondary']}),
        ])

    kpi_cards = [
        make_kpi_card(
            f"Mean {PLANNING_HORIZON}yr Cost",
            f"${mean_cost/1e6:.1f}M",
            f"95th pct: ${p95_cost/1e6:.1f}M",
            '#e94560'
        ),
        make_kpi_card(
            f"Mean SSO Events",
            f"{mean_sso:.0f}",
            f"over {PLANNING_HORIZON} years",
            '#FF9800'
        ),
        make_kpi_card(
            "Cat 1 (Surface Water)",
            f"{mean_cat1:.1f}",
            "reaches river/bay",
            '#f44336'
        ),
        make_kpi_card(
            "Mean Total Fines",
            f"${mean_fines/1e6:.2f}M",
            f"{PLANNING_HORIZON}-year total",
            '#FF5722'
        ),
        make_kpi_card(
            "Annual Maintenance",
            f"${annual_maintenance/1e6:.2f}M",
            "cleaning+CCTV+staff",
            '#4CAF50'
        ),
        make_kpi_card(
            "Pipes Proactively Replaced",
            f"{pipes_replaced}",
            f"of {n_segments} total",
            '#2196F3'
        ),
    ]

    # ---- COST DISTRIBUTION ----
    fig_cost = go.Figure()
    fig_cost.add_trace(go.Histogram(
        x=mc_results['total_cost'] / 1e6,
        nbinsx=50,
        marker_color=COLORS['highlight'],
        opacity=0.8,
        name='Total Cost',
    ))
    fig_cost.add_vline(x=mean_cost/1e6, line_dash="dash", line_color="white",
                       annotation_text=f"Mean: ${mean_cost/1e6:.1f}M")
    fig_cost.add_vline(x=p95_cost/1e6, line_dash="dot", line_color="#FF9800",
                       annotation_text=f"95th: ${p95_cost/1e6:.1f}M")
    fig_cost.update_layout(
        title=f"Total {PLANNING_HORIZON}-Year Cost Distribution (500 simulations)",
        xaxis_title="Total Cost ($M)",
        yaxis_title="Frequency",
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color=COLORS['text'],
    )

    # ---- SSO DISTRIBUTION ----
    fig_sso = make_subplots(rows=1, cols=2,
                            subplot_titles=["SSO Events Distribution",
                                            "Spill Volume Distribution"])
    fig_sso.add_trace(go.Histogram(
        x=mc_results['sso_events'],
        nbinsx=40,
        marker_color='#FF9800',
        opacity=0.8,
        name='SSO Events',
    ), row=1, col=1)
    fig_sso.add_trace(go.Histogram(
        x=mc_results['spill_volume'] / 1000,
        nbinsx=40,
        marker_color='#4CAF50',
        opacity=0.8,
        name='Spill Volume',
    ), row=1, col=2)
    fig_sso.update_xaxes(title_text=f"SSO Events ({PLANNING_HORIZON}yr)", row=1, col=1)
    fig_sso.update_xaxes(title_text="Spill Volume (×1000 gal)", row=1, col=2)
    fig_sso.update_layout(
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color=COLORS['text'],
        showlegend=False,
    )

    # ---- RISK HEAT MAP ----
    fig_heatmap = go.Figure()

    # Add reference features
    # Carmel River (approximate line)
    river_lons = [-121.96, -121.94, -121.92, -121.90, -121.88]
    river_lats = [36.537, 36.537, 36.538, 36.539, 36.540]
    fig_heatmap.add_trace(go.Scattermap(
        lat=river_lats, lon=river_lons,
        mode='lines',
        line=dict(width=4, color='#2196F3'),
        name='Carmel River (approx)',
    ))

    # Bay area
    bay_lons = [-121.945, -121.940, -121.935, -121.935, -121.940]
    bay_lats = [36.540, 36.550, 36.560, 36.575, 36.580]
    fig_heatmap.add_trace(go.Scattermap(
        lat=bay_lats, lon=bay_lons,
        mode='lines',
        line=dict(width=4, color='#00BCD4'),
        name='Carmel Bay / ASBS (approx)',
    ))

    # Pipe segments colored by risk
    fig_heatmap.add_trace(go.Scattermap(
        lat=df_risk['lat'],
        lon=df_risk['lon'],
        mode='markers',
        marker=dict(
            size=6,
            color=df_risk['risk_score'],
            colorscale='YlOrRd',
            showscale=True,
            colorbar=dict(title='Risk<br>Score'),
            cmin=df_risk['risk_score'].quantile(0.05),
            cmax=df_risk['risk_score'].quantile(0.95),
        ),
        text=df_risk.apply(
            lambda r: (f"Pipe {r['id']}<br>"
                       f"Age: {r['age']}yr | {r['material']}<br>"
                       f"Diameter: {r['diameter']}in<br>"
                       f"Failure Prob: {r['failure_prob']:.3f}<br>"
                       f"Risk Score: {r['risk_score']:.3f}<br>"
                       f"CCTV Grade: {r['cctv_grade']}<br>"
                       f"Groundwater: {r['groundwater']}<br>"
                       f"Root Risk: {r['root_risk']}"),
            axis=1
        ),
        hoverinfo='text',
        name='Pipe Segments',
    ))

    fig_heatmap.update_layout(
        title="Risk Score (Probability × Consequence)",
        map=dict(
            style="carto-darkmatter",
            center=dict(lat=36.555, lon=-121.925),
            zoom=12,
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        font_color=COLORS['text'],
        margin=dict(l=0, r=0, t=40, b=0),
    )

    # ---- FAILURE PROBABILITY MAP ----
    fig_failmap = go.Figure()

    fig_failmap.add_trace(go.Scattermap(
        lat=river_lats, lon=river_lons,
        mode='lines',
        line=dict(width=4, color='#2196F3'),
        name='Carmel River',
    ))

    fig_failmap.add_trace(go.Scattermap(
        lat=bay_lats, lon=bay_lons,
        mode='lines',
        line=dict(width=4, color='#00BCD4'),
        name='Carmel Bay / ASBS',
    ))

    fig_failmap.add_trace(go.Scattermap(
        lat=df_risk['lat'],
        lon=df_risk['lon'],
        mode='markers',
        marker=dict(
            size=6,
            color=df_risk['failure_prob'],
            colorscale='Plasma',
            showscale=True,
            colorbar=dict(title='Failure<br>Prob'),
        ),
        text=df_risk.apply(
            lambda r: (f"Pipe {r['id']}<br>"
                       f"Failure Prob: {r['failure_prob']:.4f}<br>"
                       f"Condition: {r['condition_score']:.3f}<br>"
                       f"Yrs Since Clean: {r['years_since_cleaning']:.1f}<br>"
                       f"Yrs Since Inspect: {r['years_since_inspection']:.1f}"),
            axis=1
        ),
        hoverinfo='text',
        name='Failure Probability',
    ))

    fig_failmap.update_layout(
        title="Annual Failure Probability (Weibull + Maintenance State)",
        map=dict(
            style="carto-darkmatter",
            center=dict(lat=36.555, lon=-121.925),
            zoom=12,
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        font_color=COLORS['text'],
        margin=dict(l=0, r=0, t=40, b=0),
    )

    # ---- TRADEOFF CHART ----
    # Compare current settings against a few reference scenarios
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
            x=[row['Mean Cost ($M)']],
            y=[row['Mean SSOs']],
            mode='markers+text',
            marker=dict(size=marker_size, color=colors_scenario[i],
                        symbol=marker_symbol),
            text=[row['Scenario']],
            textposition='top center',
            textfont=dict(size=10),
            name=row['Scenario'],
            showlegend=False,
        ), row=1, col=1)

        fig_tradeoff.add_trace(go.Scatter(
            x=[row['Annual Maint ($K)']],
            y=[row['Mean Cat1']],
            mode='markers+text',
            marker=dict(size=marker_size, color=colors_scenario[i],
                        symbol=marker_symbol),
            text=[row['Scenario']],
            textposition='top center',
            textfont=dict(size=10),
            name=row['Scenario'],
            showlegend=False,
        ), row=1, col=2)

    fig_tradeoff.update_xaxes(title_text=f"Mean Total Cost - {PLANNING_HORIZON}yr ($M)",
                              row=1, col=1)
    fig_tradeoff.update_yaxes(title_text="Mean SSO Events", row=1, col=1)
    fig_tradeoff.update_xaxes(title_text="Annual Maintenance Cost ($K)", row=1, col=2)
    fig_tradeoff.update_yaxes(title_text="Mean Cat 1 Events", row=1, col=2)

    fig_tradeoff.update_layout(
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color=COLORS['text'],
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
    )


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
