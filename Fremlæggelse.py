# %% Packages

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

plt.rcParams["figure.dpi"] = 150


# %% Settings

START = "1980-01-01"
END = "2018-12-01"
END_FULL = "2025-12-01"

THRESHOLD = 0.5
SWITCHING_VARIANCE = False

variables = [
    "PAYEMS",
    "INDPRO",
    "CMRMTSPL",
    "W875RX1",
    "USREC",
    "RECPROUSM156N"
]


# %% Download macroeconomic data

url = (
    "https://fred.stlouisfed.org/graph/fredgraph.csv"
    "?id=" + ",".join(variables)
    + "&cosd=" + START
    + "&coed=" + END_FULL
)

data = pd.read_csv(
    url,
    index_col=0,
    parse_dates=True
)

data = data.sort_index().asfreq("MS")

data.columns = [
    "Employment",
    "Production",
    "Sales",
    "Income",
    "NBER",
    "CP_Probability"
]

data["CP_Probability"] /= 100

macro_variables = [
    "Employment",
    "Production",
    "Sales",
    "Income"
]

macro_growth = (
    100 * np.log(data[macro_variables]).diff()
).dropna()


# %% PCA and Markov model

def estimate_markov(end):

    growth = macro_growth.loc[:end].copy()

    # Standardization and PCA
    scaler = StandardScaler()
    X = scaler.fit_transform(growth)

    pca = PCA(n_components=1)
    factor = pca.fit_transform(X)[:, 0]

    # Normalize the sign of the PCA factor
    if pca.components_[0].sum() < 0:
        factor = -factor

    growth["Factor"] = factor

    # Markov-switching model
    np.random.seed(42)

    model = MarkovRegression(
        growth["Factor"],
        k_regimes=2,
        trend="c",
        switching_variance=SWITCHING_VARIANCE
    )

    result = model.fit(
        search_reps=30,
        maxiter=1000,
        disp=False
    )

    # Identify the bad regime
    means = result.params[["const[0]", "const[1]"]]

    bad = int(np.argmin(means.values))

    growth["p"] = (
        result.filtered_marginal_probabilities[bad]
    )

    return growth, result


# Estimate both samples

restricted, result = estimate_markov(END)

full, result_full = estimate_markov(END_FULL)

print(result.summary())
print(result_full.summary())

# %% Plot 1: Macroeconomic regime identification

fig, ax = plt.subplots(figsize=(14, 5))

benchmark = data.reindex(restricted.index)

ax.plot(
    restricted.index,
    restricted["p"],
    color="steelblue",
    linewidth=1.5,
    label="Markov-switching model"
)

ax.plot(
    benchmark.index,
    benchmark["CP_Probability"],
    color="green",
    linestyle="--",
    alpha=0.8,
    label="Chauvet-Piger"
)

ax.fill_between(
    benchmark.index,
    0, 1,
    where=benchmark["NBER"].eq(1),
    color="grey",
    alpha=0.25,
    step="post",
    label="NBER recession"
)

ax.axhline(
    THRESHOLD,
    linestyle=":",
    color="black",
    alpha=0.5
)

ax.set_title("Identification of US Macroeconomic Regimes")
ax.set_ylabel("Recession probability")
ax.set_ylim(0, 1)
ax.legend()

plt.tight_layout()
plt.savefig("01_Regime_Identification.png", dpi=300)
plt.show()

# %% Validation

validation = restricted[["p"]].join(
    data[["NBER", "CP_Probability"]]
).dropna()

validation["Recession"] = (
    validation["p"] > THRESHOLD
).astype(int)

print(validation.corr().round(3))

sensitivity = validation.loc[
    validation["NBER"] == 1,
    "Recession"
].mean()

print("Recession sensitivity:", sensitivity)

# %% Download Fama-French daily data

from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO, StringIO
import re

url_ff = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/"
    "ken.french/ftp/"
    "F-F_Research_Data_Factors_daily_CSV.zip"
)

with ZipFile(BytesIO(urlopen(url_ff).read())) as z:

    raw = z.read(z.namelist()[0]).decode("latin1")

rows = [
    line for line in raw.splitlines()
    if re.match(r"^\s*\d{8}\s*,", line)
]

daily = pd.read_csv(
    StringIO("\n".join(rows)),
    names=["Date", "Mkt-RF", "SMB", "HML", "RF"],
    index_col="Date"
)

daily.index = pd.to_datetime(
    daily.index.astype(str),
    format="%Y%m%d"
)

daily = daily[["Mkt-RF", "RF"]].replace(
    [-99.99, -999], np.nan
).dropna() / 100


# %% Monthly returns and realized variance

daily["Market"] = daily["Mkt-RF"] + daily["RF"]

market_return = (
    (1 + daily["Market"]).resample("MS").prod() - 1
)

risk_free = (
    (1 + daily["RF"]).resample("MS").prod() - 1
)

financial = pd.DataFrame()

financial["r_excess"] = market_return - risk_free

financial["RV"] = daily["Mkt-RF"].resample("MS").apply(
    lambda x: ((x - x.mean()) ** 2).sum()
)

print(financial.head())

# %% OLS risk-pricing regression

def estimate_gamma(regimes):

    df = regimes[["p"]].join(financial)

    df = df.asfreq("MS")

    # Next month's excess return
    df["r_next"] = df["r_excess"].shift(-1)

    # Interaction term
    df["p_RV"] = df["p"] * df["RV"]

    reg = df.dropna()

    # OLS without a separate intercept
    X = reg[["RV", "p_RV"]]
    Y = reg["r_next"]

    fit = sm.OLS(Y, X).fit(
        cov_type="HAC",
        cov_kwds={"maxlags": 6}
    )

    alpha = fit.params["RV"]
    beta = fit.params["p_RV"]

    df["Gamma"] = alpha + beta * df["p"]

    return df, fit


df, ols = estimate_gamma(restricted)

df_full, ols_full = estimate_gamma(full)

print(ols.summary())

alpha = ols.params["RV"]
beta = ols.params["p_RV"]

print("Alpha:", alpha)
print("Beta:", beta)
print("Gamma Good:", alpha)
print("Gamma Bad:", alpha + beta)
print("P-value Beta:", ols.pvalues["p_RV"])

# %% Plot 2: Conditional price of market risk

# %% Gamma: Restricted sample

p = np.linspace(0, 1, 100)
Z = np.column_stack((np.ones(len(p)), p))

alpha = ols.params["RV"]
beta = ols.params["p_RV"]

gamma = alpha + beta * p

covariance = ols.cov_params().to_numpy()
se = np.sqrt(np.sum((Z @ covariance) * Z, axis=1))

plt.figure(figsize=(10, 5))

plt.plot(
    p, gamma,
    color="steelblue",
    linewidth=2,
    label=rf"$\gamma_t = {alpha:.3f} {beta:+.3f}p_t$"
)

plt.fill_between(
    p,
    gamma - 1.96 * se,
    gamma + 1.96 * se,
    color="steelblue",
    alpha=0.15,
    label="95% confidence interval"
)

plt.axhline(0, color="black", linestyle="--")

plt.xlabel("Probability of bad regime")
plt.ylabel("Conditional price of market risk")
plt.title("Restricted Sample")

plt.xlim(0, 1)
plt.ylim(-5, 5)

plt.legend()
plt.grid(alpha=0.15)
plt.tight_layout()
plt.savefig("Gamma_Restricted.png", dpi=300)
plt.show()

# %% Gamma: Full sample

p = np.linspace(0, 1, 100)
Z = np.column_stack((np.ones(len(p)), p))

alpha = ols_full.params["RV"]
beta = ols_full.params["p_RV"]

gamma = alpha + beta * p

covariance = ols_full.cov_params().to_numpy()
se = np.sqrt(np.sum((Z @ covariance) * Z, axis=1))

plt.figure(figsize=(10, 5))

plt.plot(
    p, gamma,
    color="darkorange",
    linewidth=2,
    label=rf"$\gamma_t = {alpha:.3f} {beta:+.3f}p_t$"
)

plt.fill_between(
    p,
    gamma - 1.96 * se,
    gamma + 1.96 * se,
    color="darkorange",
    alpha=0.15,
    label="95% confidence interval"
)

plt.axhline(0, color="black", linestyle="--")

plt.xlabel("Probability of bad regime")
plt.ylabel("Conditional price of market risk")
plt.title("Full Sample")

plt.xlim(0, 1)
plt.ylim(-5, 5)

plt.legend()
plt.grid(alpha=0.15)
plt.tight_layout()
plt.savefig("Gamma_Full.png", dpi=300)
plt.show()

# %% Identify individual recession episodes

episodes = df.copy()

episodes["Recession"] = (
    episodes["p"] > THRESHOLD
)

# New ID every time the regime changes
episodes["Period_ID"] = (
    episodes["Recession"]
    != episodes["Recession"].shift()
).cumsum()

recessions = episodes[
    episodes["Recession"]
].copy()

results = []

for period, group in recessions.groupby("Period_ID"):

    group = group.dropna(
        subset=["r_excess", "RV"]
    )

    if group.empty or group["RV"].sum() <= 0:
        continue

    gamma = (
        group["r_excess"].mean()
        / group["RV"].mean()
    )

    results.append({
        "Start": group.index.min(),
        "End": group.index.max(),
        "Months": len(group),
        "Mean_Return": group["r_excess"].mean(),
        "Mean_RV": group["RV"].mean(),
        "Gamma": gamma
    })

recession_table = pd.DataFrame(results)

recession_table["Period"] = (
    recession_table["Start"].dt.strftime("%Y-%m")
    + " / "
    + recession_table["End"].dt.strftime("%Y-%m")
)

print(recession_table.round(4))

# %% Plot 3: Gamma across recession episodes

colors = [
    "seagreen" if gamma >= 0 else "indianred"
    for gamma in recession_table["Gamma"]
]

fig, ax = plt.subplots(figsize=(14, 7))

bars = ax.bar(
    recession_table["Period"],
    recession_table["Gamma"],
    color=colors,
    alpha=0.85
)

ax.bar_label(
    bars,
    fmt="%.2f",
    padding=4
)

ax.axhline(
    0,
    color="black",
    linewidth=1
)

# Reference: realized gamma during good regimes
good = episodes.loc[
    (episodes["p"] <= THRESHOLD)
].dropna(subset=["r_excess", "RV"])

gamma_good = (
    good["r_excess"].sum()
    / good["RV"].sum()
)

ax.axhline(
    gamma_good,
    color="steelblue",
    linestyle="--",
    label="Realized gamma in good regimes"
)

ax.set_title("Realized Price of Market Risk Across Recessions")
ax.set_ylabel("Realized Gamma")
ax.set_xlabel("Recession episode")

ax.legend()

plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig("03_Recession_Gamma.png", dpi=300)
plt.show()