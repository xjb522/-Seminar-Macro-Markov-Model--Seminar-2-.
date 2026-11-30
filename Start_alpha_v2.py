
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.regime_switching.markov_regression \
    import MarkovRegression


# %% Variabler

variables = [
    "PAYEMS",
    "INDPRO",
    "CMRMTSPL",
    "W875RX1",
    "USREC",
    "RECPROUSM156N"
]

url = (
    "https://fred.stlouisfed.org/graph/fredgraph.csv"
    "?id=" + ",".join(variables)
    + "&cosd=1967-01-01"
    + "&coed=2025-12-01"
)

data = pd.read_csv(
    url,
    index_col=0,
    parse_dates=True
)


# %% Tjek

data = data.sort_index().asfreq("MS")

data = data.loc["1967-01-01":"2025-12-01"].copy()

print(data.head())
print(data.tail())
print(data.isna().sum())
print(data.shape)


# %%

data = data.rename(columns={
    "PAYEMS": "Employment",
    "INDPRO": "Production",
    "CMRMTSPL": "Sales",
    "W875RX1": "Income",
    "USREC": "NBER",
    "RECPROUSM156N": "CP_Probability"
})

data["CP_Probability"] /= 100


# %% Macroeconomic growth

macro_variables = [
    "Employment",
    "Production",
    "Sales",
    "Income"
]

macro = data[macro_variables].copy()

macro_growth = 100 * np.log(macro).diff()

macro_growth = macro_growth.dropna()

print(macro_growth.describe())


# %% Plot

macro_growth.plot(
    subplots=True,
    figsize=(12, 9),
    title="Monthly Macroeconomic Growth Rates",
    grid=True
)

plt.tight_layout()
plt.show()


# %% Dickey-Fuller test

results = []

for variable in macro_variables:

    level = adfuller(
        np.log(macro[variable].dropna()),
        regression="ct",
        autolag="AIC",
        result_object=False
    )

    growth = adfuller(
        macro_growth[variable],
        regression="c",
        autolag="AIC",
        result_object=False
    )

    results.append({
        "Variable": variable,
        "ADF Level": level[0],
        "P-value Level": level[1],
        "ADF Growth": growth[0],
        "P-value Growth": growth[1]
    })

adf_table = pd.DataFrame(results)

print(adf_table.round(4))


# %% Opdeling af data

growth_M1 = macro_growth.loc[
    :"2019-01-01", macro_variables
].copy()

growth_M2 = macro_growth[macro_variables].copy()

print("Model 1 sample:")
print(growth_M1.index.min())
print(growth_M1.index.max())
print(growth_M1.shape)

print("Model 2 sample:")
print(growth_M2.index.min())
print(growth_M2.index.max())
print(growth_M2.shape)


# %% PCA - Model 1
# Restricted sample: 1967-2019

scaler = StandardScaler()

X = scaler.fit_transform(growth_M1)

pca = PCA(n_components=1)

factor = pca.fit_transform(X)

sign = 1 if pca.components_[0].sum() >= 0 else -1

macro_growth["Factor"] = pd.Series(
    sign * factor[:, 0],
    index=growth_M1.index
)

weights = pd.Series(
    sign * pca.components_[0],
    index=macro_variables
)


# %% Tjek PCA - Model 1

print("Model 1 explained variance:")
print(pca.explained_variance_ratio_)

print(weights)


# %% PCA - Model 2
# Full sample: 1967-2025

scaler2 = StandardScaler()

X2 = scaler2.fit_transform(growth_M2)

pca2 = PCA(n_components=1)

factor2 = pca2.fit_transform(X2)

sign2 = 1 if pca2.components_[0].sum() >= 0 else -1

macro_growth["Factor_M2"] = pd.Series(
    sign2 * factor2[:, 0],
    index=growth_M2.index
)

weights2 = pd.Series(
    sign2 * pca2.components_[0],
    index=macro_variables
)


# %% Tjek PCA - Model 2

print("Model 2 explained variance:")
print(pca2.explained_variance_ratio_)

print(weights2)


# %% Sammenligning af PCA

pca_comparison = pd.DataFrame({
    "Model 1: 1967-2019": weights,
    "Model 2: 1967-2025": weights2
})

print(pca_comparison.round(4))


# %% Markov Model 1
# Restricted sample
# Switching mean and constant variance

np.random.seed(42)

model = MarkovRegression(
    endog=macro_growth["Factor"].dropna(),
    k_regimes=2,
    trend="c",
    switching_variance=False
)

result = model.fit(
    search_reps=30,
    maxiter=1000,
    disp=False
)

print(result.summary())
print(result.mle_retvals)


# %% Regime identification - Model 1

regime_means = result.params[
    ["const[0]", "const[1]"]
]

bad_regime = int(np.argmin(regime_means.values))
good_regime = 1 - bad_regime

print("Bad regime Model 1:", bad_regime)
print("Good regime Model 1:", good_regime)
print(regime_means)

macro_growth["p_filtered"] = (
    result.filtered_marginal_probabilities[bad_regime]
)

macro_growth["p_smoothed"] = (
    result.smoothed_marginal_probabilities[bad_regime]
)


# %% Transition matrix - Model 1

transition = result.regime_transition[:, :, 0].T

order = [good_regime, bad_regime]

transition = transition[np.ix_(order, order)]

transition_table = pd.DataFrame(
    transition,
    index=["Good", "Bad"],
    columns=["Good", "Bad"]
)

print("Transition matrix Model 1:")
print(transition_table)

duration = pd.Series(
    1 / (1 - np.diag(transition)),
    index=["Good", "Bad"]
)

print("Expected duration Model 1:")
print(duration)


# %% Markov Model 2
# Full sample
# Switching mean and constant variance

np.random.seed(42)

model2 = MarkovRegression(
    endog=macro_growth["Factor_M2"],
    k_regimes=2,
    trend="c",
    switching_variance=False
)

result2 = model2.fit(
    search_reps=50,
    maxiter=1000,
    disp=False
)

print(result2.summary())
print(result2.mle_retvals)


# %% Regime identification - Model 2

regime_means2 = result2.params[
    ["const[0]", "const[1]"]
]

bad_regime2 = int(np.argmin(regime_means2.values))
good_regime2 = 1 - bad_regime2

print("Bad regime Model 2:", bad_regime2)
print("Good regime Model 2:", good_regime2)
print(regime_means2)

macro_growth["p_filtered_M2"] = (
    result2.filtered_marginal_probabilities[bad_regime2]
)

macro_growth["p_smoothed_M2"] = (
    result2.smoothed_marginal_probabilities[bad_regime2]
)


# %% Transition matrix - Model 2

transition2 = result2.regime_transition[:, :, 0].T

order2 = [good_regime2, bad_regime2]

transition2 = transition2[np.ix_(order2, order2)]

transition_table2 = pd.DataFrame(
    transition2,
    index=["Good", "Bad"],
    columns=["Good", "Bad"]
)

print("Transition matrix Model 2:")
print(transition_table2)

duration2 = pd.Series(
    1 / (1 - np.diag(transition2)),
    index=["Good", "Bad"]
)

print("Expected duration Model 2:")
print(duration2)


# %% Plot - Model 1

fig, ax = plt.subplots(figsize=(14, 5))

ax.plot(
    macro_growth.index,
    macro_growth["p_smoothed"],
    label="Our smoothed probability"
)

ax.plot(
    macro_growth.index,
    macro_growth["p_filtered"],
    label="Our filtered probability",
    alpha=0.6
)

ax.plot(
    data.index,
    data["CP_Probability"],
    label="Chauvet-Piger probability",
    linestyle="--"
)

ax.fill_between(
    data.index,
    0,
    1,
    where=data["NBER"].eq(1),
    color="grey",
    alpha=0.2,
    label="NBER recession"
)

ax.set_title(
    "US Macroeconomic Regime Probabilities - Model 1"
)

ax.set_ylabel("Recession Probability")
ax.set_ylim(0, 1)

ax.set_xlim(
    macro_growth.index.min(),
    pd.Timestamp("2019-01-01")
)

ax.legend()

plt.tight_layout()
plt.show()


# %% Plot - Model 2

fig, ax = plt.subplots(figsize=(14, 5))

ax.plot(
    macro_growth.index,
    macro_growth["p_smoothed_M2"],
    label="Our smoothed probability"
)

ax.plot(
    macro_growth.index,
    macro_growth["p_filtered_M2"],
    label="Our filtered probability",
    alpha=0.6
)

ax.plot(
    data.index,
    data["CP_Probability"],
    label="Chauvet-Piger probability",
    linestyle="--"
)

ax.fill_between(
    data.index,
    0,
    1,
    where=data["NBER"].eq(1),
    color="grey",
    alpha=0.2,
    label="NBER recession"
)

ax.set_title(
    "US Macroeconomic Regime Probabilities - Model 2"
)

ax.set_ylabel("Recession Probability")
ax.set_ylim(0, 1)

ax.legend()

plt.tight_layout()
plt.show()


# %% Sammenligning - Full sample

fig, ax = plt.subplots(figsize=(15, 6))

ax.plot(
    macro_growth.index,
    macro_growth["p_smoothed"],
    label="Model 1: 1967-2019",
    alpha=0.7
)

ax.plot(
    macro_growth.index,
    macro_growth["p_smoothed_M2"],
    label="Model 2: 1967-2025"
)

ax.plot(
    data.index,
    data["CP_Probability"],
    label="Chauvet-Piger",
    linestyle="--",
    color="green"
)

ax.fill_between(
    data.index,
    0,
    1,
    where=data["NBER"].eq(1),
    color="grey",
    alpha=0.2,
    label="NBER recession"
)

ax.set_title("Comparison of Macroeconomic Regime Models")
ax.set_ylabel("Recession Probability")
ax.set_ylim(0, 1)
ax.legend()

plt.tight_layout()
plt.show()


# %% Sammenligning - Common sample

fig, ax = plt.subplots(figsize=(15, 6))

ax.plot(
    macro_growth.index,
    macro_growth["p_smoothed"],
    label="Model 1: 1967-2019",
    alpha=0.7
)

ax.plot(
    macro_growth.index,
    macro_growth["p_smoothed_M2"],
    label="Model 2: 1967-2025"
)

ax.plot(
    data.index,
    data["CP_Probability"],
    label="Chauvet-Piger",
    linestyle="--",
    color="green"
)

ax.fill_between(
    data.index,
    0,
    1,
    where=data["NBER"].eq(1),
    color="grey",
    alpha=0.2,
    label="NBER recession"
)

ax.set_title(
    "Comparison of Macroeconomic Regime Models - Common Sample"
)

ax.set_ylabel("Recession Probability")
ax.set_ylim(0, 1)

ax.set_xlim(
    macro_growth.index.min(),
    pd.Timestamp("2019-01-01")
)

ax.legend()

plt.tight_layout()
plt.show()


# %% Sammenligning uden Chauvet-Piger

fig, ax = plt.subplots(figsize=(14, 5))

ax.plot(
    macro_growth.index,
    macro_growth["p_smoothed"],
    label="Model 1: 1967-2019",
    alpha=0.7
)

ax.plot(
    macro_growth.index,
    macro_growth["p_smoothed_M2"],
    label="Model 2: 1967-2025"
)

ax.fill_between(
    data.index,
    0,
    1,
    where=data["NBER"].eq(1),
    color="grey",
    alpha=0.2,
    label="NBER recession"
)

ax.set_title("Comparison of Markov-Switching Models")
ax.set_ylabel("Recession Probability")
ax.set_ylim(0, 1)
ax.legend()

plt.tight_layout()
plt.show()


# %% Korrelationsanalyse

comparison = macro_growth[
    [
        "p_filtered",
        "p_smoothed",
        "p_filtered_M2",
        "p_smoothed_M2"
    ]
].join(
    data[["CP_Probability", "NBER"]]
)


# %% Korrelationsanalyse - Common sample

comparison_common = comparison.loc[
    :"2019-01-01"
].dropna()

print("Correlation matrix - Common sample:")
print(comparison_common.corr().round(3))

print("Common sample observations:")
print(len(comparison_common))


# %% Korrelationsanalyse - Model 2 full sample

comparison_full = comparison[
    [
        "p_filtered_M2",
        "p_smoothed_M2",
        "CP_Probability",
        "NBER"
    ]
].dropna()

print("Correlation matrix - Model 2 full sample:")
print(comparison_full.corr().round(3))


# %% Eksport af data

comparison.to_csv("macroeconomic_regimes.csv")

comparison_common.to_csv(
    "macroeconomic_regimes_common.csv"
)


# %% Trouble shoot - Model 1

print(
    macro_growth.nsmallest(10, "Factor")[
        ["Factor", "p_smoothed"]
    ]
)

recession_months = macro_growth[
    macro_growth["p_smoothed"] > 0.5
]

print(recession_months)
print(len(recession_months))


# %% Trouble shoot - Model 2

print(
    macro_growth.nsmallest(10, "Factor_M2")[
        ["Factor_M2", "p_smoothed_M2"]
    ]
)

recession_months2 = macro_growth[
    macro_growth["p_smoothed_M2"] > 0.5
]

print(recession_months2)
print(len(recession_months2))


# %% Sammenligning af modelparametre

parameter_comparison = pd.DataFrame({
    "Model 1: 1967-2019": {
        "Mean Good": regime_means.iloc[good_regime],
        "Mean Bad": regime_means.iloc[bad_regime],
        "Variance": result.params["sigma2"],
        "P Good-Good": transition[0, 0],
        "P Bad-Bad": transition[1, 1],
        "Duration Good": duration["Good"],
        "Duration Bad": duration["Bad"],
        "Observations": result.nobs,
        "Recession months": len(recession_months)
    },
    "Model 2: 1967-2025": {
        "Mean Good": regime_means2.iloc[good_regime2],
        "Mean Bad": regime_means2.iloc[bad_regime2],
        "Variance": result2.params["sigma2"],
        "P Good-Good": transition2[0, 0],
        "P Bad-Bad": transition2[1, 1],
        "Duration Good": duration2["Good"],
        "Duration Bad": duration2["Bad"],
        "Observations": result2.nobs,
        "Recession months": len(recession_months2)
    }
})

print(parameter_comparison.round(4))


# %% Sammenligning af model fit

model_comparison = pd.DataFrame({
    "Model 1": {
        "Log-likelihood": result.llf,
        "AIC": result.aic,
        "BIC": result.bic,
        "Observations": result.nobs,
        "Converged": result.mle_retvals["converged"]
    },
    "Model 2": {
        "Log-likelihood": result2.llf,
        "AIC": result2.aic,
        "BIC": result2.bic,
        "Observations": result2.nobs,
        "Converged": result2.mle_retvals["converged"]
    }
})

print(model_comparison)

# Note:
# AIC, BIC and log-likelihood cannot be directly
# compared across different estimation samples.


# %% Sammenligning af recessioner - Common sample

recession_comparison = pd.DataFrame({
    "Model 1": (
        comparison_common["p_smoothed"] > 0.5
    ).astype(int),

    "Model 2": (
        comparison_common["p_smoothed_M2"] > 0.5
    ).astype(int),

    "NBER": comparison_common["NBER"].astype(int)
})

print("Recession months - Common sample:")
print(recession_comparison.sum())

print("Classification accuracy:")

print(
    recession_comparison["Model 1"]
    .eq(recession_comparison["NBER"])
    .mean()
)

print(
    recession_comparison["Model 2"]
    .eq(recession_comparison["NBER"])
    .mean()
)

# %% Pre-COVID parameters applied to full sample

X_full = scaler.transform(
    macro_growth[macro_variables]
)

macro_growth["Factor_fixed"] = (
    sign * pca.transform(X_full)[:, 0]
)

model_fixed = MarkovRegression(
    endog=macro_growth["Factor_fixed"],
    k_regimes=2,
    trend="c",
    switching_variance=False
)

result_fixed = model_fixed.filter(
    result.params
)

macro_growth["p_filtered_fixed"] = (
    result_fixed.filtered_marginal_probabilities[
        bad_regime
    ]
)

result_fixed_smoothed = model_fixed.smooth(
    result.params
)

macro_growth["p_smoothed_fixed"] = (
    result_fixed_smoothed.smoothed_marginal_probabilities[
        bad_regime
    ]
)

# %% Plot - Fixed pre-COVID parameters

fig, ax = plt.subplots(figsize=(15, 6))

ax.plot(
    macro_growth.index,
    macro_growth["p_smoothed_fixed"],
    label="Pre-COVID estimated parameters"
)

ax.plot(
    data.index,
    data["CP_Probability"],
    label="Chauvet-Piger",
    linestyle="--",
    color="green"
)

ax.fill_between(
    data.index,
    0,
    1,
    where=data["NBER"].eq(1),
    color="grey",
    alpha=0.2,
    label="NBER recession"
)

ax.axvline(
    pd.Timestamp("2019-01-01"),
    linestyle=":",
    color="black",
    label="End of estimation sample"
)

ax.set_title("Macroeconomic Regimes with Fixed Parameters")
ax.set_ylabel("Recession Probability")
ax.set_ylim(0, 1)
ax.legend()

plt.tight_layout()
plt.show()



# %% Pre-COVID parameters applied to full sample

from scipy.special import logsumexp

X_full = scaler.transform(
    macro_growth[macro_variables]
)

macro_growth["Factor_fixed"] = (
    sign * pca.transform(X_full)[:, 0]
)


# %% Fixed parameters from Model 1

mu = np.array([
    regime_means.iloc[good_regime],
    regime_means.iloc[bad_regime]
])

sigma2 = result.params["sigma2"]

P = transition.copy()

print("Regime means:", mu)
print("Variance:", sigma2)
print("Transition matrix:")
print(P)


# %% Initial probabilities

pi = np.array([
    P[1, 0],
    P[0, 1]
])

pi = pi / pi.sum()

log_P = np.log(P)


# %% Hamilton filter in log-space

F = macro_growth["Factor_fixed"].to_numpy()

T = len(F)

log_filtered = np.zeros((T, 2))
log_predicted = np.zeros((T, 2))

for t in range(T):

    # Prediction step
    if t == 0:

        log_predicted[t] = np.log(pi)

    else:

        log_predicted[t] = logsumexp(
            log_filtered[t - 1][:, None] + log_P,
            axis=0
        )

    # Conditional log densities
    log_density = (
        -0.5 * np.log(2 * np.pi * sigma2)
        -0.5 * (F[t] - mu)**2 / sigma2
    )

    # Bayesian updating
    log_joint = (
        log_density + log_predicted[t]
    )

    # Normalization
    log_filtered[t] = (
        log_joint - logsumexp(log_joint)
    )


# %% Filtered probabilities

filtered = np.exp(log_filtered)

macro_growth["p_filtered_fixed"] = filtered[:, 1]


# %% Kim smoother in log-space

log_smoothed = np.zeros((T, 2))

log_smoothed[-1] = log_filtered[-1]

for t in range(T - 2, -1, -1):

    log_smoothed[t] = (
        log_filtered[t]
        + logsumexp(
            log_P
            + (
                log_smoothed[t + 1]
                - log_predicted[t + 1]
            )[None, :],
            axis=1
        )
    )

    log_smoothed[t] -= logsumexp(
        log_smoothed[t]
    )


# %% Smoothed probabilities

smoothed = np.exp(log_smoothed)

macro_growth["p_smoothed_fixed"] = smoothed[:, 1]


# %% Tjek

print(
    macro_growth[
        [
            "Factor_fixed",
            "p_filtered_fixed",
            "p_smoothed_fixed"
        ]
    ].loc["2020-01-01":"2020-12-01"]
)

print(
    macro_growth[
        [
            "p_filtered_fixed",
            "p_smoothed_fixed"
        ]
    ].isna().sum()
)


# %% Plot - Fixed pre-COVID parameters

fig, ax = plt.subplots(figsize=(15, 6))

ax.plot(
    macro_growth.index,
    macro_growth["p_smoothed_fixed"],
    label="Pre-COVID estimated parameters"
)

ax.plot(
    data.index,
    data["CP_Probability"],
    label="Chauvet-Piger",
    linestyle="--",
    color="green"
)

ax.fill_between(
    data.index,
    0,
    1,
    where=data["NBER"].eq(1),
    color="grey",
    alpha=0.2,
    label="NBER recession"
)

ax.axvline(
    pd.Timestamp("2019-01-01"),
    linestyle=":",
    color="black",
    label="End of estimation sample"
)

ax.set_title("Macroeconomic Regimes with Fixed Parameters")
ax.set_ylabel("Recession Probability")
ax.set_ylim(0, 1)
ax.legend()

plt.tight_layout()
plt.show()



# %% Likelihood Ratio test and model selection

from scipy.stats import chi2

# Restricted model: Switching mean only

np.random.seed(42)

model_R = MarkovRegression(
    endog=macro_growth["Factor"].dropna(),
    k_regimes=2,
    trend="c",
    switching_trend=True,
    switching_variance=False
)

result_R = model_R.fit(
    search_reps=50,
    maxiter=1000,
    disp=False
)


# %% Unrestricted model
# Already estimated in the original code

result_UR = result

assert result_R.nobs == result_UR.nobs

assert np.allclose(
    result_R.model.endog,
    result_UR.model.endog
)

print("Restricted converged:",
      result_R.mle_retvals["converged"])

print("Unrestricted converged:",
      result_UR.mle_retvals["converged"])


# %% Log-likelihood

LL_R = result_R.llf

LL_UR = result_UR.llf

k_R = len(result_R.params)

k_UR = len(result_UR.params)

df = k_UR - k_R


# %% Likelihood Ratio test

LR = -2 * (LL_R - LL_UR)

p_value = chi2.sf(LR, df)

critical_value = chi2.ppf(0.95, df)

print("\nLikelihood Ratio Test")

print("Restricted log-likelihood:", LL_R)
print("Unrestricted log-likelihood:", LL_UR)

print("LR statistic:", LR)
print("Degrees of freedom:", df)
print("Critical value (5%):", critical_value)
print("P-value:", p_value)

if LR < 0:
    print("Check optimization: unrestricted LL is lower.")

elif p_value < 0.05:
    print("Reject H0: Constant variance")

else:
    print("Cannot reject H0: Constant variance")


# %% Model comparison

model_comparison = pd.DataFrame({

    "Constant variance": {
        "Observations": result_R.nobs,
        "Parameters": k_R,
        "Log-likelihood": result_R.llf,
        "AIC": result_R.aic,
        "BIC": result_R.bic
    },

    "Switching variance": {
        "Observations": result_UR.nobs,
        "Parameters": k_UR,
        "Log-likelihood": result_UR.llf,
        "AIC": result_UR.aic,
        "BIC": result_UR.bic
    }

})

print("\nModel comparison:")
print(model_comparison.round(4))

print("\nDelta AIC:",
      result_R.aic - result_UR.aic)

print("Delta BIC:",
      result_R.bic - result_UR.bic)


# %% Visualisation - Likelihood Ratio test

x = np.linspace(0.01, max(30, LR + 3), 2000)

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    x,
    chi2.pdf(x, df),
    color="steelblue",
    linewidth=2.5,
    label="Chi-square distribution"
)

ax.fill_between(
    x,
    0,
    chi2.pdf(x, df),
    where=x >= critical_value,
    color="red",
    alpha=0.15,
    label="Rejection region"
)

ax.axvline(
    critical_value,
    color="black",
    linestyle="--",
    label=f"Critical value = {critical_value:.2f}"
)

ax.axvline(
    LR,
    color="red",
    linewidth=2.5,
    label=f"LR statistic = {LR:.2f}"
)

ax.set_title(
    "Likelihood Ratio Test: Switching Variance",
    fontsize=20
)

ax.set_xlabel("LR statistic", fontsize=15)
ax.set_ylabel("Density", fontsize=15)

ax.set_ylim(0, 0.6)
ax.tick_params(labelsize=12)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.legend(fontsize=12)

plt.tight_layout()

plt.savefig(
    "Seminar_figures/04_LR_test.svg",
    bbox_inches="tight"
)

plt.savefig(
    "Seminar_figures/04_LR_test.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


