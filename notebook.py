# %%
# Cell 1 - Setup: imports, my prior, the test-set lock, and a load() function for Colab or my computer.
# PAI idea: the prior is my belief about the slope b, written down BEFORE looking at the data.
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PRIOR_B_MEAN = 1.0      # my prior guess for the slope b
PRIOR_B_SD = 0.5        # how unsure I am about that guess
OPEN_TEST_SET = False   # keep False until the model is final
REPO_RAW_URL = "https://raw.githubusercontent.com/sanvan1211/PAI_final_project-/main/"
np.random.seed(109)     # same random numbers every run
N = 10000               # number of simulated samples

def load(name):
    if os.path.exists("data/" + name):
        return pd.read_csv("data/" + name)          # on my computer
    return pd.read_csv(REPO_RAW_URL + "data/" + name)   # in Colab

# %%
# Cell 2 - Load the four datasets and look at the first rows of each.
# PAI idea: know your data before modeling it. Energies of the locked test models stay hidden (NaN).
energy = load("mlenergy_b200.csv")
targets = load("targets.csv")
ratios = load("neuralwatt_ratios.csv")
test_ids = load("test_set.csv")["model_id"]
energy["locked"] = energy["model_id"].isin(test_ids)
peek = energy.copy()
if not OPEN_TEST_SET:
    peek.loc[peek["locked"], "energy_per_token_j"] = np.nan
print(peek.head(16), "\n")
print(targets[["model", "lab", "active_params_b_low", "active_params_b_high", "precision"]], "\n")
print(ratios[["numerator", "denominator", "ratio"]], "\n")
print("Locked test models:", list(test_ids))

# %%
# Cell 3 - Turn every row into a "chat, BF16 equivalent" by removing the reasoning and FP8 effects (in logs).
# PAI idea: logs turn "times" into "plus", so each effect is an average of log differences.
energy["x"] = np.log(energy["active_params_b"])
energy["log_E"] = np.log(energy["energy_per_token_j"])
known = energy[~energy["locked"]]

reason_diffs = []   # same model, reasoning on (gpqa) minus reasoning off (chat)
for model in known["model_id"].unique():
    rows = known[known["model_id"] == model]
    if len(rows) == 2:
        gpqa = rows[rows["task"] == "gpqa"]["log_E"].iloc[0]
        chat = rows[rows["task"] == "lm-arena-chat"]["log_E"].iloc[0]
        reason_diffs.append(gpqa - chat)

fp8_diffs = []      # same model and task, FP8 version minus BF16 version
for _, row in known.iterrows():
    if row["model_id"].endswith("-FP8"):
        twin = known[(known["model_id"] == row["model_id"].replace("-FP8", "")) & (known["task"] == row["task"])]
        fp8_diffs.append(row["log_E"] - twin["log_E"].iloc[0])

d_reason = np.mean(reason_diffs)
d_fp8 = np.mean(fp8_diffs)
print(f"Reasoning on multiplies energy by {np.exp(d_reason):.2f} ({len(reason_diffs)} pairs)")
print(f"FP8 instead of BF16 multiplies energy by {np.exp(d_fp8):.2f} ({len(fp8_diffs)} pairs)")
energy["y"] = energy["log_E"] - d_reason * (energy["task"] == "gpqa") - d_fp8 * (energy["precision"] == "fp8")

# %%
# Cell 4 - Lock the test set: these rows are never used for fitting, printed, or plotted.
# PAI idea: honest testing - a prediction only counts if it is made before seeing the answer.
# GPT OSS is 4-bit and no pair exists to measure a 4-bit effect, so it is left out of the fit too.
train = energy[~energy["locked"] & (energy["precision"] != "mxfp4")]
gpt_oss = energy[energy["precision"] == "mxfp4"]
test = energy[energy["locked"]]
print(len(train), "training rows,", len(test), "locked test rows,", len(gpt_oss), "GPT OSS rows left out")

# %%
# Cell 5 - Graph 1: log of active parameters vs. log of energy per token.
# PAI idea: on log-log axes, E = c * P^b becomes a straight line with slope b.
plt.scatter(train["x"], train["y"], label="Training models (chat, BF16 equivalent)")
plt.scatter(gpt_oss["x"], gpt_oss["y"], color="orange", label="GPT OSS (4-bit, left out of the fit)")
plt.xlabel("log of active parameters (billions)")
plt.ylabel("log of energy per token (joules)")
plt.title("Graph 1: Models with more active parameters use more energy")
plt.legend()
plt.show()

# %%
# Cell 6 - Maximum likelihood fit of the line y = a + b*x, done by hand.
# PAI idea: with Normal noise, the most likely line is the one with the smallest total squared miss.
x, y = train["x"].values, train["y"].values
x_bar, y_bar = x.mean(), y.mean()
X, Y = x - x_bar, y - y_bar          # center the data
P, Q = np.sum(X * X), np.sum(X * Y)
b_hat = Q / P
a_hat = y_bar - b_hat * x_bar
sigma_hat = np.sqrt(np.mean((y - (a_hat + b_hat * x)) ** 2))
print(f"b = {b_hat:.3f}, a = {a_hat:.3f}, sigma = {sigma_hat:.3f}")
plt.scatter(x, y, label="Training models")
plt.plot(x, a_hat + b_hat * x, color="red", label=f"Best-fit line (slope {b_hat:.2f})")
plt.xlabel("log of active parameters (billions)")
plt.ylabel("log of energy per token (joules)")
plt.title("Graph 2: Maximum likelihood line")
plt.legend()
plt.show()

# %%
# Cell 7 - Gradient descent on L(b) = sum of (Y - b*X)^2, whose derivative is L'(b) = 2Pb - 2Q.
# PAI idea: keep stepping downhill (opposite the derivative) until you reach the bottom.
def L(b):
    return np.sum((Y - b * X) ** 2)

b = 0.0
step = 0.2 / P
path = [b]
for i in range(20):
    b = b - step * (2 * P * b - 2 * Q)
    path.append(b)
print(f"Gradient descent lands on b = {b:.4f}, and Q/P = {Q / P:.4f}")

b_bad = 0.0   # a step size bigger than 1/P overshoots more every time
for i in range(60):
    b_bad = b_bad - (1.1 / P) * (2 * P * b_bad - 2 * Q)
print(f"With step size 1.1/P, b blows up to {b_bad:.0f}")

bs = np.linspace(-0.2, 1.4, 200)
plt.plot(bs, [L(v) for v in bs], label="Loss L(b)")
plt.scatter(path, [L(v) for v in path], color="red", label="Gradient descent steps")
plt.xlabel("slope b")
plt.ylabel("total squared miss L(b)")
plt.title("Graph 3: Gradient descent rolls down to the bottom")
plt.legend()
plt.show()

# %%
# Cell 8 - Bayes' rule on a grid of b values: posterior = prior x likelihood, then make the area 1.
# PAI idea: Bayesian updating; the trapezoid rule finds the area under a curve.
def trapezoid(f, xs):
    return np.sum((f[1:] + f[:-1]) / 2 * (xs[1:] - xs[:-1]))

grid = np.linspace(-0.5, 2.5, 3001)
prior = np.exp(-(grid - PRIOR_B_MEAN) ** 2 / (2 * PRIOR_B_SD ** 2)) / (PRIOR_B_SD * np.sqrt(2 * np.pi))
likelihood = np.exp(-np.array([L(v) for v in grid]) / (2 * sigma_hat ** 2))
posterior = prior * likelihood
posterior = posterior / trapezoid(posterior, grid)
left = grid <= 1
print(f"P(b < 1 | data) = {trapezoid(posterior[left], grid[left]):.4f}")
plt.plot(grid, prior, label="Prior (before data)")
plt.plot(grid, posterior, label="Posterior (after data)")
plt.xlabel("slope b")
plt.ylabel("probability density")
plt.title("Graph 4: What I believe about b, before and after the data")
plt.legend()
plt.show()

# %%
# Cell 9 - Predict each target model's energy per token by simulation (Monte Carlo).
# PAI idea: sample b from the posterior, size from a Uniform, noise from a Normal -> log-normal energy.
b_draws = np.random.choice(grid, size=N, p=posterior / posterior.sum())
size_draws = {}
names, lows, medians, highs = [], [], [], []
print("Predicted joules per token (chat, BF16 equivalent):")
for _, t in targets.iterrows():
    size = np.random.uniform(t["active_params_b_low"], t["active_params_b_high"], N)
    E = np.exp(y_bar + b_draws * (np.log(size) - x_bar) + sigma_hat * np.random.randn(N))
    lo, med, hi = np.percentile(E, [5, 50, 95])
    print(f"  {t['model']}: median {med:.3f}, 90% interval {lo:.3f} to {hi:.3f}")
    if t["model"] == "Kimi K3":
        print(f"  Kimi K3 average {E.mean():.3f} is bigger than its median {med:.3f} (log-normal skew)")
    size_draws[t["model"]] = size
    names.append(t["model"]); lows.append(lo); medians.append(med); highs.append(hi)
print("Note: Kimi K3 really runs in 4-bit, which this model can't adjust for.")
for i in range(len(names)):
    plt.plot([lows[i], highs[i]], [i, i], color="tab:blue")
    plt.plot(medians[i], i, "o", color="tab:blue")
plt.yticks(range(len(names)), names)
plt.xlabel("predicted energy per token (joules)")
plt.title("Graph 5: Predictions (dot = median, line = 90% interval)")
plt.tight_layout()
plt.show()

# %%
# Cell 10 - Test A: predict the locked test models and check if the truth lands in the 90% interval.
# PAI idea: about 90% of true values should land inside 90% intervals.
if OPEN_TEST_SET:
    for _, r in test.iterrows():
        shift = d_reason * (r["task"] == "gpqa") + d_fp8 * (r["precision"] == "fp8")   # add effects back
        E = np.exp(y_bar + b_draws * (r["x"] - x_bar) + shift + sigma_hat * np.random.randn(N))
        lo, hi = np.percentile(E, [5, 95])
        truth = r["energy_per_token_j"]
        print(f"{r['model_id']} ({r['task']}): interval {lo:.3f} to {hi:.3f}, true {truth:.3f}, inside: {lo <= truth <= hi}")
else:
    print("Test set still locked.")

# %%
# Cell 11 - Test B: compare predicted energy ratios with Neuralwatt's measured ratios.
# PAI idea: a function of random variables is a random variable, so (size1 / size2)^b has a distribution.
for _, r in ratios.iterrows():
    pred = (size_draws[r["numerator"]] / size_draws[r["denominator"]]) ** b_draws
    print(f"{r['numerator']} / {r['denominator']}: {np.mean(pred > r['ratio']):.1%} of predictions are above Neuralwatt's {r['ratio']}")
    plt.hist(pred, bins=50)
    plt.axvline(r["ratio"], color="red", label=f"Neuralwatt's value: {r['ratio']}")
    plt.xlabel("predicted energy ratio")
    plt.ylabel("number of samples")
    plt.title(f"Graph 6: {r['numerator']} vs. {r['denominator']}")
    plt.legend()
    plt.show()
