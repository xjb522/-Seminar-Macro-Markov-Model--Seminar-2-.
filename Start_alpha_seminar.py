import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
from pathlib import Path
from urllib.request import urlopen
from io import BytesIO, StringIO
from zipfile import ZipFile
import re


# %% Variabler og periode

start = "1967-01-01"
end = "2019-01-01"  # Skift til 2019-12-01 for hele 2019
risk_start = "1980-01-01"  # Som i seminarudkastet

variables = [
    "PAYEMS", "INDPRO", "CMRMTSPL", "W875RX1",
    "USREC", "RECPROUSM156N"
]

url = (
    "https://fred.stlouisfed.org/graph/fredgraph.csv"
    "?id=" + ",".join(variables)
    + "&cosd=" + start
    + "&coed=" + end
)

data = pd.read_csv(url, index_col=0, parse_dates=True)
data = data.sort_index().asfreq("MS").loc[start:end].copy()

data = data.rename(columns={
    "PAYEMS": "Employment",
    "INDPRO": "Production",
    "CMRMTSPL": "Sales",
    "W875RX1": "Income",
    "USREC": "NBER",
    "RECPROUSM156N": "CP_Probability"
})

data["CP_Probability"] /= 100

# Figurer eksporteres til mappen Seminar_figures i arbejdsbiblioteket.
output = Path("Seminar_figures")
output.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 13,
    "axes.titlesize": 19,
    "axes.labelsize": 15,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white"
})


def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(output / (name + ".png"), dpi=300, facecolor="white")
    fig.savefig(output / (name + ".svg"), facecolor="white")
    plt.show()


# %% Macroeconomic growth

macro_variables = ["Employment", "Production", "Sales", "Income"]
macro = data[macro_variables].copy()
macro_growth = (100 * np.log(macro).diff()).dropna()

# A missing interior month would incorrectly count as one Markov step.
if not macro_growth.index.equals(pd.date_range(
    macro_growth.index.min(), macro_growth.index.max(), freq="MS"
)):
    raise ValueError("Missing interior months in macroeconomic growth data.")

print("Macroeconomic sample:", macro_growth.index.min(), macro_growth.index.max())
print("Observations:", len(macro_growth))


# %% PCA

scaler = StandardScaler()
X = scaler.fit_transform(macro_growth[macro_variables])

pca = PCA(n_components=1)
factor = pca.fit_transform(X)

sign = 1 if pca.components_[0].sum() >= 0 else -1
macro_growth["Factor"] = sign * factor[:, 0]

weights = pd.Series(sign * pca.components_[0], index=macro_variables)

print("Explained variance:", pca.explained_variance_ratio_[0])
print(weights.round(4))


# %% Markov model - Switching mean and variance

np.random.seed(42)

model = MarkovRegression(
    endog=macro_growth["Factor"],
    k_regimes=2,
    trend="c",
    switching_trend=True,
    switching_variance=True
)

result = model.fit(search_reps=50, maxiter=1000, disp=False)
print(result.summary())

if not result.mle_retvals.get("converged", False):
    raise RuntimeError("Markov model did not converge. Check model estimates.")

regime_means = result.params[["const[0]", "const[1]"]]
bad_regime = int(np.argmin(regime_means.values))
good_regime = 1 - bad_regime

macro_growth["p_filtered"] = result.filtered_marginal_probabilities[bad_regime]
macro_growth["p_smoothed"] = result.smoothed_marginal_probabilities[bad_regime]

transition = result.regime_transition[:, :, 0].T
order = [good_regime, bad_regime]
transition = transition[np.ix_(order, order)]

transition_table = pd.DataFrame(
    transition, index=["Good", "Bad"], columns=["Good", "Bad"]
)

duration = pd.Series(1 / (1 - np.diag(transition)), index=["Good", "Bad"])

regime_table = pd.DataFrame({
    "Mean": [result.params[f"const[{s}]"] for s in order],
    "Variance": [result.params[f"sigma2[{s}]"] for s in order],
    "Expected duration (months)": duration.to_numpy()
}, index=["Good", "Bad"])

print(regime_table.round(4))
print(transition_table.round(4))


# %% Validering mod NBER og Chauvet-Piger

comparison = macro_growth[["p_filtered", "p_smoothed"]].join(
    data[["CP_Probability", "NBER"]]
)

print("Correlations:")
print(comparison.dropna().corr().round(3))

valid = comparison[["p_smoothed", "NBER"]].dropna()
actual = valid["NBER"].eq(1)
predicted = valid["p_smoothed"].gt(0.5)

print("Accuracy:", predicted.eq(actual).mean())
print("Sensitivity:", predicted[actual].mean())
print("Specificity:", (~predicted[~actual]).mean())


# %% Figur 1 - Macroeconomic regimes

fig, ax = plt.subplots(figsize=(13, 5))

ax.fill_between(
    comparison.index, 0, 1,
    where=comparison["NBER"].eq(1).to_numpy(),
    color="grey", alpha=0.20, label="NBER recession", zorder=0
)

ax.plot(comparison.index, comparison["p_smoothed"],
        color="tab:blue", linewidth=2.1, label="Our Markov model")

ax.plot(comparison.index, comparison["CP_Probability"],
        color="green", linestyle="--", linewidth=1.6,
        label="Chauvet–Piger")

ax.set_title("US Macroeconomic Regimes")
ax.set_ylabel("Recession probability")
ax.set_ylim(0, 1.03)
ax.set_xlim(comparison.index.min(), comparison.index.max())
ax.grid(axis="y", alpha=0.18)
ax.legend(loc="upper center", ncol=3, frameon=False)

save_figure(fig, "01_macroeconomic_regimes")


# %% Financial data - Kenneth French daily factors

ff_url = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_Factors_daily_CSV.zip"
)

with urlopen(ff_url, timeout=60) as response:
    with ZipFile(BytesIO(response.read())) as archive:
        csv_name = next(n for n in archive.namelist() if n.lower().endswith(".csv"))
        csv_text = archive.read(csv_name).decode("utf-8-sig", errors="replace")

# Skip the descriptive header and footer; retain only daily observations.
rows = [line for line in csv_text.splitlines() if re.match(r"^\s*\d{8}\s*,", line)]

ff = pd.read_csv(StringIO("\n".join(rows)), header=None,
                 names=["Date", "Mkt-RF", "SMB", "HML", "RF"])

ff["Date"] = pd.to_datetime(ff["Date"].astype(str), format="%Y%m%d")
ff = ff.set_index("Date").sort_index()
ff = ff[["Mkt-RF", "RF"]].apply(pd.to_numeric, errors="coerce")
ff = ff.replace([-99.99, -999, -999.99], np.nan) / 100
ff = ff.loc[start:pd.Timestamp(end) + pd.offsets.MonthEnd(0)]

if ff.empty or ff.isna().any().any():
    raise ValueError("Check missing values in the daily market and RF series.")

# Mkt-RF is already the daily excess return (do not subtract RF twice).
ff["Market"] = ff["Mkt-RF"] + ff["RF"]


# %% Monthly excess return and realized variance

monthly = pd.DataFrame({
    "r_excess": (1 + ff["Market"]).resample("MS").prod(min_count=1)
              - (1 + ff["RF"]).resample("MS").prod(min_count=1),
    "RV": ff["Mkt-RF"].resample("MS").apply(
        lambda r: ((r - r.mean())**2).sum() if len(r) > 1 else np.nan
    )
})

# At month t, RV_t is a proxy for the variance of next month's return.
# Shift on the complete monthly calendar before joining, not after dropna().
monthly["r_next"] = monthly["r_excess"].shift(-1)

finance = monthly.join(macro_growth[["p_filtered", "p_smoothed"]], how="inner")
finance = finance.loc[risk_start:end].copy()


# %% Descriptive gamma - contemporaneous ratio of regime averages

# Historical description only, not a forward-looking risk-price estimate.
descriptive = finance[["r_excess", "RV", "p_smoothed"]].dropna().copy()
descriptive["Regime"] = np.where(descriptive["p_smoothed"] > 0.5, "Bad", "Good")

gamma_regimes = descriptive.groupby("Regime").agg(
    Mean_excess_return=("r_excess", "mean"),
    Mean_RV=("RV", "mean"),
    Observations=("RV", "size")
)
gamma_regimes["Gamma_descriptive"] = (
    gamma_regimes["Mean_excess_return"] / gamma_regimes["Mean_RV"]
)
print("Descriptive gamma by regime:")
print(gamma_regimes.round(5))


# %% Conditional risk pricing - Gamma = alpha + beta * q

# q_t = filtered probability of being in the bad regime.
# r^e_(t+1) = alpha * RV_t + beta * q_t * RV_t + error_(t+1)

regression = finance[["RV", "p_filtered", "r_next"]].dropna().copy()
regression["q_RV"] = regression["p_filtered"] * regression["RV"]

X = regression[["RV", "q_RV"]]
y = regression["r_next"]

# No separate intercept: alpha is the coefficient on RV.
risk_model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
print(risk_model.summary())

alpha = risk_model.params["RV"]
beta = risk_model.params["q_RV"]

print("Risk-pricing predictor sample:", regression.index.min(), regression.index.max())
print("Alpha:", alpha)
print("Beta:", beta)
print("Gamma Good:", alpha)
print("Gamma Bad:", alpha + beta)
print("P-value for beta:", risk_model.pvalues["q_RV"])

finance["Gamma"] = alpha + beta * finance["p_filtered"]


# %% Figur 2 - Gamma over time

fig, ax = plt.subplots(figsize=(13, 5))

ax.plot(finance.index, finance["Gamma"], color="tab:blue", linewidth=1.9,
        label="Estimated gamma")
ax.axhline(0, color="black", linewidth=0.8, alpha=0.5)
ax.axhline(alpha, color="grey", linestyle="--", linewidth=1.0,
           label="Good regime endpoint")

lo, hi = ax.get_ylim()
nber = data["NBER"].reindex(finance.index).eq(1).to_numpy()
ax.fill_between(finance.index, lo, hi, where=nber,
                color="grey", alpha=0.20, label="NBER recession", zorder=0)
ax.set_ylim(lo, hi)
ax.set_xlim(finance.index.min(), finance.index.max())
ax.set_title("Conditional Price of Market Risk")
ax.set_ylabel(r"Estimated $\gamma_t$")
ax.grid(axis="y", alpha=0.18)
ax.legend(loc="best", frameon=False)

save_figure(fig, "02_gamma_over_time")


# %% Figur 3 - Linear relationship between gamma and recession probability

q = np.linspace(0, 1, 200)
gamma = alpha + beta * q

# Pointwise 95% normal-approximation HAC confidence interval for alpha + beta*q.
# This treats the estimated PCA/Markov probabilities as given.
V = risk_model.cov_params().loc[["RV", "q_RV"], ["RV", "q_RV"]].to_numpy()
A = np.column_stack([np.ones_like(q), q])
se = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", A, V, A), 0))

fig, ax = plt.subplots(figsize=(10, 5.6))

ax.fill_between(q, gamma - 1.96 * se, gamma + 1.96 * se,
                color="tab:blue", alpha=0.15, label="95% pointwise HAC CI")
ax.plot(q, gamma, color="tab:blue", linewidth=2.7,
        label=r"$\hat{\gamma}(q)=\hat{\alpha}+\hat{\beta}q$")
ax.scatter([0, 1], [alpha, alpha + beta], color="tab:blue", s=65, zorder=4)
ax.axhline(0, color="grey", linewidth=1, linestyle=":")

ax.annotate(f"Good: {alpha:.2f}", (0, alpha), xytext=(10, 12),
            textcoords="offset points", ha="left")
ax.annotate(f"Bad: {alpha + beta:.2f}", (1, alpha + beta), xytext=(-10, 12),
            textcoords="offset points", ha="right")

ax.set_title("Price of Market Risk across Macroeconomic Regimes")
ax.set_xlabel(r"Recession probability $q_t$")
ax.set_ylabel(r"Estimated $\gamma_t$")
ax.set_xlim(-0.035, 1.035)
ax.set_xticks(np.linspace(0, 1, 6))
ax.grid(axis="y", alpha=0.18)
ax.legend(loc="best", frameon=False)
ax.text(0.03, 0.04, f"Beta = {beta:.2f}  |  p-value = {risk_model.pvalues['q_RV']:.3f}",
        transform=ax.transAxes, fontsize=11,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))

save_figure(fig, "03_gamma_vs_probability")


# %% Eksport

comparison.to_csv(output / "macroeconomic_regimes.csv")
finance.to_csv(output / "conditional_risk_pricing.csv")
gamma_regimes.to_csv(output / "descriptive_gamma.csv")

print("Figures and data saved in:", output.resolve())

# %% Gamma - Restricted model

risk_model_R = sm.OLS(
    regression["r_next"],
    regression[["RV"]]
).fit(
    cov_type="HAC",
    cov_kwds={"maxlags": 6}
)

# Unrestricted model

risk_model_UR = risk_model

# %% Model comparison

gamma_comparison = pd.DataFrame({
    "Constant gamma": {
        "Parameters": len(risk_model_R.params),
        "Log-likelihood": risk_model_R.llf,
        "AIC": risk_model_R.aic,
        "BIC": risk_model_R.bic
    },
    "Time-varying gamma": {
        "Parameters": len(risk_model_UR.params),
        "Log-likelihood": risk_model_UR.llf,
        "AIC": risk_model_UR.aic,
        "BIC": risk_model_UR.bic
    }
})

print(gamma_comparison.round(4))

# %% HAC robust Wald test

print(risk_model_UR.wald_test(
    "q_RV = 0",
    scalar=True
))

print("Restricted gamma:", risk_model_R.params["RV"])