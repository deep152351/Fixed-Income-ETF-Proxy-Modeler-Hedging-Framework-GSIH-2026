#######################################################################################################################
# YOUR CODE STARTS HERE
#######################################################################################################################

import sys
import os

test_port = {}

try:
    raw_in = sys.stdin.read().strip()
    if raw_in:
        parsed_in = json.loads(raw_in)
        test_port = parsed_in.get("portfolio", {})
except Exception:
    pass

if not test_port:
    for fname in ["input.json", "test_input.json"]:
        if os.path.exists(fname):
            with open(fname, "r") as f_obj:
                local_payload = json.load(f_obj)
                if "portfolio" in local_payload:
                    test_port = local_payload["portfolio"]
                    break

if not test_port:
    test_port = {
        "Target_ETF_1": 150.0,
        "Target_ETF_2": -120.0,
        "Target_ETF_3": 180.0,
        "Target_ETF_4": -100.0,
        "Target_ETF_5": 130.0,
    }

market_px = EOD_PRICES
ret_matrix = compute_returns(market_px)
p0 = market_px.iloc[0]

# ---------------------------------------
# Task 1: NAV Estimation
# ---------------------------------------

nav_betas = {}

nav_cv = ElasticNetCV(
    l1_ratio=[0.1, 0.5, 0.9, 0.99, 1.0],
    cv=5,
    fit_intercept=False,
    positive=True,
    random_state=42,
)

for tgt in TARGET_ETFS:
    nav_cv.fit(ret_matrix[ALL_PROXY], ret_matrix[tgt])
    nav_betas[tgt] = nav_cv.coef_

df_nav = pd.DataFrame.from_dict(
    nav_betas,
    orient="index",
    columns=ALL_PROXY,
)
df_nav.index.name = "ETF"

# ---------------------------------------
# Task 2: Risk Attribution
# ---------------------------------------

risk_betas = {}

risk_cv = RidgeCV(
    alphas=np.logspace(-4, 2, 60),
    fit_intercept=False,
    cv=5,
)

for tgt in TARGET_ETFS:
    risk_cv.fit(ret_matrix[RISK_PROXY], ret_matrix[tgt])
    risk_betas[tgt] = risk_cv.coef_

df_risk = pd.DataFrame.from_dict(
    risk_betas,
    orient="index",
    columns=RISK_PROXY,
)
df_risk.index.name = "ETF"

# ---------------------------------------
# Task 3: Hedge Construction
# ---------------------------------------

cost_vector = pd.Series(0.0, index=ALL_PROXY)

for inst in ALL_PROXY:
    if inst in PAR_QUOTED:
        cost_vector[inst] = (p0[inst] * COST_BPS[inst]) / 1e6
    else:
        cost_vector[inst] = COST_BPS[inst] / 1e4

X_pnl = pd.DataFrame(index=ret_matrix.index)

for inst in ALL_PROXY:
    scaler = 1.0 / 100.0 if inst in PAR_QUOTED else 1.0 / p0[inst]
    X_pnl[inst] = market_px[inst].diff().iloc[1:] * scaler

y_pnl = pd.Series(0.0, index=ret_matrix.index)

for etf, size in test_port.items():
    if etf in market_px.columns:
        scaler = 1.0 / 100.0 if etf in PAR_QUOTED else 1.0 / p0[etf]
        y_pnl += market_px[etf].diff().iloc[1:] * (size * scaler)

X_scaled = X_pnl / cost_vector

hedge_cv = LassoCV(
    cv=5,
    fit_intercept=False,
    max_iter=10000,
    random_state=42,
)

hedge_cv.fit(X_scaled.values, -y_pnl.values)

optimal_weights = hedge_cv.coef_ / cost_vector.values

final_hedge = {
    inst: weight
    for inst, weight in zip(ALL_PROXY, optimal_weights)
    if abs(weight) > 0.05
}

df_hedge = pd.DataFrame.from_dict(
    final_hedge,
    orient="index",
    columns=["Notional"],
)

df_hedge.index.name = "Instrument"

#######################################################################################################################
# YOUR CODE ENDS HERE
#######################################################################################################################