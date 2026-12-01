# %%
# Cell 1 - Setup: imports, my prior, the test-set lock, and a load() helper for Colab or my computer.
# PAI idea: the prior is my belief about the slope b, written down BEFORE looking at the data.
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PRIOR_B_MEAN = 1.0      # my prior guess for the slope b (1.0 = energy grows in step with active params)
PRIOR_B_SD = 0.5        # how unsure I am about that guess
OPEN_TEST_SET = False   # keep False until the model is final
REPO_RAW_URL = "https://raw.githubusercontent.com/sanvan1211/PAI_final_project-/main/"
np.random.seed(109)     # same random draws every run
N = 10_000              # number of Monte Carlo samples
plt.rcParams.update({"figure.figsize": (7, 5), "figure.autolayout": True})

def load(name):
    path = "data/" + name
    return pd.read_csv(path if os.path.exists(path) else REPO_RAW_URL + path)
# %%
# Cell 2 - Load the four datasets and look at the first rows of each.
# PAI idea: know your data before modeling it. Energies of the locked test models stay hidden.
energy = load("mlenergy_b200.csv")
targets = load("targets.csv")
ratios = load("neuralwatt_ratios.csv")
test_ids = load("test_set.csv")["model_id"]
energy["locked"] = energy["model_id"].isin(test_ids)
peek = energy.copy()
if not OPEN_TEST_SET:
    peek["energy_per_token_j"] = peek["energy_per_token_j"].round(4).astype(object).where(~peek["locked"], "hidden")
for name, df in [("ML.ENERGY B200 data", peek), ("Targets", targets), ("Neuralwatt ratios", ratios), ("Test set", test_ids)]:
    print(f"--- {name} ({len(df)} rows) ---\n{df.head(16).to_string()}\n")

# %%
# Cell 3 - Adjust every row to a "chat, BF16 equivalent" by subtracting the reasoning and FP8 effects (in logs).
# PAI idea: logs turn multiplying factors into adding; averaging paired differences estimates each effect.
energy["x"] = np.log(energy["active_params_b"])
energy["lnE"] = np.log(energy["energy_per_token_j"])
known = energy[~energy["locked"]].set_index(["model_id", "task"])["lnE"]
reason_diffs = [known[(m, t)] - known[(m, "lm-arena-chat")] for m, t in known.index
                if t == "gpqa" and (m, "lm-arena-chat") in known.index]
fp8_diffs = [known[(m, t)] - known[(m[:-4], t)] for m, t in known.index
             if m.endswith("-FP8") and (m[:-4], t) in known.index]
d_reason, d_fp8 = np.mean(reason_diffs), np.mean(fp8_diffs)
print(f"Reasoning on: energy x {np.exp(d_reason):.2f}  (from {len(reason_diffs)} model pairs)")
print(f"FP8 instead of BF16: energy x {np.exp(d_fp8):.2f}  (from {len(fp8_diffs)} model pairs)")
energy["y"] = energy["lnE"] - d_reason * (energy["task"] == "gpqa") - d_fp8 * (energy["precision"] == "fp8")

# %%
# Cell 4 - Lock the test set: these rows are never used for fitting, printed, or plotted.
# PAI idea: honest testing - a prediction only counts if it is made before seeing the answer.
train = energy[~energy["locked"] & (energy["precision"] != "mxfp4")]
gpt_oss = energy[energy["precision"] == "mxfp4"]
test = energy[energy["locked"]]
print(f"{len(train)} training rows, {len(test)} locked test rows, {len(gpt_oss)} GPT OSS rows left out "
      "(GPT OSS is 4-bit and no pair exists to measure a 4-bit effect)")

# %%
# Cell 5 - Graph 1: log of active parameters vs. log of energy per token.
# PAI idea: on log-log axes a power law E = c * P^b becomes a straight line with slope b.
plt.figure()
plt.scatter(train["x"], train["y"], label="Training models (chat, BF16 equivalent)")
plt.scatter(gpt_oss["x"], gpt_oss["y"], color="orange", label="GPT OSS (4-bit, left out of the fit)")
plt.xlabel("log of active parameters (billions)")
plt.ylabel("log of energy per token (joules)")
plt.title("Graph 1: Models with more active parameters use more energy")
plt.legend()
plt.show()

# %%
# Cell 6 - Maximum likelihood fit of the line y = a + b*x, done by hand.
# PAI idea: with Normal noise, the maximum likelihood line is the one with the smallest squared misses.
x, y = train["x"].values, train["y"].values
x_bar, y_bar = x.mean(), y.mean()
X, Y = x - x_bar, y - y_bar
P, Q = np.sum(X ** 2), np.sum(X * Y)
b_hat = Q / P
a_hat = y_bar - b_hat * x_bar
sigma_hat = np.sqrt(np.mean((y - (a_hat + b_hat * x)) ** 2))
print(f"b = {b_hat:.3f}, a = {a_hat:.3f}, sigma = {sigma_hat:.3f}  (doubling active params multiplies energy by {2 ** b_hat:.2f})")
xs = np.linspace(x.min(), x.max(), 100)
plt.figure()
plt.scatter(x, y, label="Training models")
plt.plot(xs, a_hat + b_hat * xs, color="red", label=f"Best-fit line (slope {b_hat:.2f})")
plt.xlabel("log of active parameters (billions)")
plt.ylabel("log of energy per token (joules)")
plt.title("Graph 2: Maximum likelihood line")
plt.legend()
plt.show()

# %%
# Cell 7 - Gradient descent on L(b) = sum of (Y - b*X)^2 = sum(Y^2) - 2Qb + Pb^2, so L'(b) = 2Pb - 2Q.
# PAI idea: walk downhill on the loss using its derivative until you reach the bottom (where L'(b) = 0).
def L(b):
    return np.sum(Y ** 2) - 2 * Q * b + P * b ** 2
step, b, path = 0.2 / P, 0.0, [0.0]
for _ in range(20):
    b = b - step * (2 * P * b - 2 * Q)
    path.append(b)
print(f"Gradient descent lands on b = {b:.4f}; Q/P = {Q / P:.4f}")
b_bad = 0.0   # now try step size 1.1/P, which is above 1/P
for _ in range(60): b_bad = b_bad - (1.1 / P) * (2 * P * b_bad - 2 * Q)
print(f"With step size 1.1/P (above 1/P), b blows up to {b_bad:.3g} after 60 steps")
bs = np.linspace(-0.2, 2 * b_hat + 0.2, 200)
plt.figure()
plt.plot(bs, L(bs), label="Loss L(b)")
plt.scatter(path, [L(p) for p in path], color="red", zorder=3, label="Gradient descent steps")
plt.xlabel("slope b")
plt.ylabel("total squared miss L(b)")
plt.title("Graph 3: Gradient descent rolls down to the bottom")
plt.legend()
plt.show()

# %%
# Cell 8 - Bayes' rule on a grid of b values: posterior = prior x likelihood, then normalize.
# PAI idea: Bayesian updating; the trapezoid rule turns the area under a curve into a sum.
def trapezoid(f, xs):
    return np.sum((f[1:] + f[:-1]) / 2 * np.diff(xs))
grid = np.linspace(-0.5, 2.5, 3001)
prior = np.exp(-(grid - PRIOR_B_MEAN) ** 2 / (2 * PRIOR_B_SD ** 2)) / (PRIOR_B_SD * np.sqrt(2 * np.pi))
likelihood = np.exp(-(L(grid) - L(b_hat)) / (2 * sigma_hat ** 2))   # subtracting L(b_hat) only rescales
posterior = prior * likelihood
posterior = posterior / trapezoid(posterior, grid)
print(f"P(b < 1 | data) = {trapezoid(posterior[grid <= 1], grid[grid <= 1]):.4f}")
plt.figure()
plt.plot(grid, prior, label="Prior (before data)")
plt.plot(grid, posterior, label="Posterior (after data)")
plt.xlabel("slope b")
plt.ylabel("probability density")
plt.title("Graph 4: What I believe about b, before and after the data")
plt.legend()
plt.show()

# %%
# Cell 9 - Predict energy per token for each target model by simulation (Monte Carlo).
# PAI idea: sample b from the posterior, params from a Uniform, noise from a Normal -> a log-normal prediction.
b_draws = np.random.choice(grid, size=N, p=posterior / posterior.sum())
params, preds = {}, {}
print("Predictions are chat, BF16 equivalents (joules per token):")
for _, t in targets.iterrows():
    name = t["model"]
    params[name] = np.random.uniform(t["active_params_b_low"], t["active_params_b_high"], N)
    preds[name] = np.exp(y_bar + b_draws * (np.log(params[name]) - x_bar) + sigma_hat * np.random.randn(N))
    lo, med, hi = np.percentile(preds[name], [5, 50, 95])
    print(f"  {name:18s} median {med:.3f}, 90% interval {lo:.3f} to {hi:.3f}")
print("Note: Kimi K3 really runs in 4-bit, which this model can't adjust for.")
print(f"Kimi K3: average {preds['Kimi K3'].mean():.3f} vs typical (median) {np.median(preds['Kimi K3']):.3f} J/token - the log-normal average is bigger")
lo, med, hi = np.percentile(np.array(list(preds.values())), [5, 50, 95], axis=1)
plt.figure()
plt.errorbar(med, list(preds), xerr=[med - lo, hi - med], fmt="o", capsize=5)
plt.xlabel("predicted energy per token (joules), chat, BF16 equivalent")
plt.title("Graph 5: Predicted energy per token\n(dot = median, bar = 90% interval)")
plt.show()

# %%
# Cell 10 - Test A: predict the locked test models and check if the truth lands in the 90% interval.
# PAI idea: calibration - about 90% of true values should land inside 90% intervals.
if OPEN_TEST_SET:
    for _, r in test.iterrows():
        shift = d_reason * (r["task"] == "gpqa") + d_fp8 * (r["precision"] == "fp8")   # add adjustments back
        E = np.exp(y_bar + b_draws * (r["x"] - x_bar) + shift + sigma_hat * np.random.randn(N))
        lo, hi = np.percentile(E, [5, 95])
        truth = r["energy_per_token_j"]
        print(f"{r['model_id']} ({r['task']}): 90% interval {lo:.3f} to {hi:.3f}, true {truth:.3f} -> {'INSIDE' if lo <= truth <= hi else 'OUTSIDE'}")
else:
    print("Test set still locked.")

# %%
# Cell 11 - Test B: compare predicted energy ratios with Neuralwatt's measured ratios.
# PAI idea: a function of random variables is a random variable; (P1/P2)^b has its own distribution.
fig, axes = plt.subplots(1, len(ratios), figsize=(6 * len(ratios), 4), squeeze=False)
for ax, (_, r) in zip(axes[0], ratios.iterrows()):
    pred = (params[r["numerator"]] / params[r["denominator"]]) ** b_draws
    print(f"{r['numerator']} / {r['denominator']}: median predicted ratio {np.median(pred):.2f}, Neuralwatt {r['ratio']}, {np.mean(pred > r['ratio']):.1%} of predictions are above it")
    ax.hist(pred, bins=50)
    ax.axvline(r["ratio"], color="red", label=f"Neuralwatt's value: {r['ratio']}")
    ax.set_title(f"Graph 6: {r['numerator']} vs. {r['denominator']}")
    ax.set_xlabel("predicted energy ratio")
    ax.set_ylabel("number of samples")
    ax.legend()
plt.show()
