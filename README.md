## PAI Final Project: 
# Per-token energy estimation of Chinese Open-Weight Large Language Models

Final Project for Stanford University's Probability for Artificial Intelligence (PAI): Predicting the Energy Use of Unmeasured Chinese LLMs 

## Question: 
How much energy does it take for the newest Chinese open-weight models (**Kimi K3, Qwen 3.8, DeepSeek V4 Flash, GLM 5.2** and **Seed-OSS-36B**) to generate one token?

None of these models have been measured by an independent benchmark, this project learns how energy scales with model size that have beeb measured and then predicts the unmeasured ones. Each prediction is a range. 

Also, this project is not a test for accuracy, rather, it’s an implementation of the concepts taught in Stanford's Probability for Artificial Intelligence (PAI). This online course is modeled after Stanford's CS109-_Probability for Computer Scientists_. 

**PAI Student Portfolio: https://pai.stanford.edu/pai1/portfolio/3lIXwnnpk0VqOmLe7lOonrgzKu62**

## Why this project exists
 
1. **Energy per token is the building block of AI's carbon footprint.** This project is a continuation to my [AI Power Efficiency Index (APEI)](https://github.com/sanvan1211/apei-ai-power-efficiency-index), which estimates per-token CO₂ as *compute energy × cooling overhead (PUE) × grid carbon intensity*. APEI's weakest link was the first factor: for most frontier models, energy per token has to be estimated. This project treats that estimate as a probability problem.
2. **It's a way to implement PAI's lessons on real data.** PAI is an online course modeled after Stanford's CS109, *Probability for Computer Scientists*. **The goal is to use each PAI concept correctly and explain the math behind it, not to produce the most accurate energy estimate possible.** The explanations are written for undergraduates and AP Calculus students.
 
## Results at a glance
 
| Finding | Value |
|---|---|
| Scaling exponent (maximum likelihood) | **b̂ = 0.613** |
| Scaling exponent (Bayesian posterior) | **0.621 ± 0.073** |
| What that means | Doubling active parameters multiplies energy per token by about **1.5×**, not 2× |
| P(b < 1 \| data) | **≈ 1.0000**: energy grows *less* than proportionally with model size |
| Predicted medians | **0.11 J/token** (DeepSeek V4 Flash) to **0.40 J/token** (Kimi K3), each with a 90% interval |
| Neuralwatt check | Their published ratios would need b > 1. Size alone can't explain them, but with each model's own scatter they are possible (13% and 6% tail probabilities) |
 
| Target model | Active params (B) | 5th pct. | Median (J/token) | 95th pct. |
|---|---|---|---|---|
| Kimi K3 | 104 | 0.195 | **0.402** | 0.847 |
| Qwen 3.8 flagship | 95 | 0.184 | **0.381** | 0.798 |
| GLM 5.2 | 30–50 | 0.108 | **0.221** | 0.464 |
| Seed-OSS-36B | 36 | 0.103 | **0.210** | 0.427 |
| DeepSeek V4 Flash | 13 | 0.055 | **0.112** | 0.227 |
 
*Chat task, BF16-equivalent, on NVIDIA B200-class hardware. Kimi K3 runs in 4-bit, which this model cannot adjust for.*
 
---
 
## Methodology
 
```
 Measured models (ML.ENERGY, B200)                     Unmeasured models
 ─────────────────────────────────                     ─────────────────
 Qwen 3, Llama 3.1/3.3, Gemma 3,   ──fit a line──►    Kimi K3, Qwen 3.8,
 Nemotron Nano  (23 rows)            in log space      DeepSeek V4 Flash,
                                         │             GLM 5.2, Seed-OSS-36B
                                         ▼                      │
                          Bayes: a distribution for the slope   │
                                         │                      │
                                         └──── Monte Carlo ─────┘
                                                    │
                                                    ▼
                                  90% range of energy per token
                                                    │
                                                    ▼
                    check vs. locked DeepSeek test set + Neuralwatt ratios
```
 
### 1. data from ml.energy
 
28 energy measurements from the [ML.ENERGY leaderboard](https://ml.energy/leaderboard) on NVIDIA B200 GPUs, keeping each model's most efficient setup for two tasks: ordinary **chat** (reasoning off) and **GPQA** (graduate-level science questions, reasoning on).
 
**Why:** a model's energy depends on how it's served. Using one benchmark on one GPU type, with each model's best setup, keeps the comparison fair.
 
### 2. Lock the test set
 
DeepSeek V3.1 and R1-0528 (3 rows) are hidden before any modeling, so they can be opened **once** at the end. GPT-OSS (2 rows, 4-bit) is also left out, because there is no matched 16-bit version to adjust it with. That leaves **23 training rows** from 18 model versions.
 
**Why:** a model judged on the data it was built from always looks better than it is. *(PAI: The Train Test Split)*
 
### 3. Choose the model: power law 
 
$$E = c\,S^{\,b}$$
 
E is energy per token in joules, S is active parameters in billions, and b is the **scaling exponent**: doubling S multiplies E by 2ᵇ.
 
**Why active parameters?** Most of these models are *mixture-of-experts*: Qwen3-235B-A22B holds 235B parameters but uses only 22B per token. The work per token depends on the parameters actually used.
 
### 4. Use logarithm power rule to linearize power law
 
$$\ln E = \ln c + b \ln S \quad\Longrightarrow\quad y = a + bx$$
 
**Why:** sizes span two orders of magnitude (3B to 405B), and energy errors are multiplicative ("20% too high"). Logs spread the data out evenly, turn multiplicative errors into additive ones, and let us fit a straight line. The slope of that line is exactly the exponent b.
 
### 5. Adjust for reasoning and quantization (FP8 and BF16)
 
Using models measured both ways, average the log differences:
 
- **Reasoning on (GPQA) vs. off (chat):** 5 pairs → about **1.81×** the energy
- **FP8 vs. BF16 quantization:** 3 pairs → about **1.16×** the energy
 
Each measurement is then shifted to a common *chat, BF16* basis.
 
**Why:** otherwise the line would confuse "bigger model" with "harder task" or "different precision." Averaging *log* differences gives the geometric-mean ratio, which treats "2× more" and "2× less" symmetrically.
 
### 6. Adding randomness (Gaussian)
 
$$y_i = a + bx_i + \varepsilon_i, \qquad \varepsilon_i \sim \mathcal{N}(0, \sigma^2)$$
 
εᵢ is each point's random miss from the line, and σ is the typical size of a miss. Because ln E is Normal, **E itself is log-normal**, skewed right with its mean above its median. That's why predictions are reported as medians with intervals.
 
**Why Normal?** Each energy reading is many small effects multiplied together. In log space they add, and by the Central Limit Theorem a sum of many small effects is approximately Normal. *(PAI: Probabilistic Models, Continuous Random Variables)*
 
### 7. Linear regression and maximum likelihood
 
Multiply the 23 Normal densities together (allowed because the misses are **independent**) and take the log:
 
$$LL = \text{constant} - \frac{1}{2\sigma^2}\sum_{i=1}^{n}(y_i - a - bx_i)^2$$
 
Maximizing the log-likelihood is the same as **minimizing the total squared miss**. After centering the data (Xᵢ = xᵢ − x̄, Yᵢ = yᵢ − ȳ), the answer is
 
$$\hat b = \frac{Q}{P} = 0.613, \qquad P = \sum X_i^2,\quad Q = \sum X_iY_i$$
 
**Why:** maximum likelihood picks the parameters that make the observed data most likely. With Normal noise, it turns out to be exactly least squares. *(PAI: Maximum Likelihood, Independence)*
 
### 8. Gradient Descent 
 
The loss L(b) = Σ(Yᵢ − bXᵢ)² expands to a parabola, Pb² − 2Qb + ΣYᵢ². Its derivative is L′(b) = 2Pb − 2Q. Setting that to 0 gives b* = Q/P, and L″(b) = 2P > 0 confirms it's a minimum. All of this is AP Calculus AB level: centering leaves one unknown, so no partial derivatives are needed.
 
Gradient descent reaches the same answer step by step: b_new = b_old − α·L′(b_old). Starting from 0 with α = 0.2/P, it lands on **0.6125** after 20 steps. With a step that's too big (α = 1.1/P), it overshoots and blows up to −34,515.
 
**Why:** it's an independent check of the formula, and it's the same method that trains neural networks. Walking *down* the loss is the same as climbing *up* the log-likelihood. *(PAI: Gradient Ascent; connects to Logistic Regression and Deep Learning)*
 
### 9. Bayesian Logic Theorem: a distribution for slope
 
$$\underbrace{f(b \mid \text{data})}_{\text{posterior}} \;\propto\; \underbrace{f(\text{data} \mid b)}_{\text{likelihood}} \times \underbrace{f(b)}_{\text{prior}}, \qquad b \sim \mathcal{N}(1.0,\ 0.5^2)$$
 
The prior is centered at 1 because "energy proportional to size" is the physics baseline. The posterior is computed on a grid of 3,001 slopes and normalized so its **area equals 1**, using the trapezoid rule. The result is **0.621 ± 0.073**, with essentially zero probability above 1.
 
**Why:** with only 23 noisy points, a single "best" slope hides how unsure we are. Bayes gives a probability for every possible slope. *(PAI: Bayes' Theorem, Axioms of Probability)*
 
### 10. Monte Carlo simulation: predictions with ranges
 
For each target model, 10,000 times: draw a slope from the posterior, a size from the model's range, and a random scatter σ̂·Z. Then compute
 
$$E = \exp\!\big(\bar y + b(\ln S - \bar x) + \hat\sigma Z\big)$$
 
The 5th, 50th and 95th percentiles of the 10,000 simulated outcomes give the median and 90% interval.
 
**Why:** three sources of uncertainty (slope, size, each model's own scatter) are hard to combine by hand. Simulating them is easy, and the Law of Large Numbers makes the result accurate (±0.003 on a probability near 0.13). *(PAI: Random Variables, sampling)*
 
### 11. Check against an independent source
 
Neuralwatt published two ratios: **Kimi K3 ≈ 3.6× GLM 5.2** and **DeepSeek V4 Flash ≈ 0.19× GLM 5.2**. For a ratio, the constant c cancels:
 
$$\frac{E_1}{E_2} = \left(\frac{S_1}{S_2}\right)^{b} e^{\varepsilon_1 - \varepsilon_2}$$
 
- **Size alone** would need b between 1.03 and 1.99, far above the posterior's 0.62. The chance of reaching their values is 0%.
- **Adding each model's own scatter:** the two misses are independent, so their variances add (spread σ̂√2 ≈ 0.61). Now P(ratio > 3.6) ≈ **13%** and P(ratio < 0.19) ≈ **6%**: unusual, but possible.
 
**Why:** a model is only trustworthy if it can be checked against data it never saw. *(PAI: Independence)*
 
---
 
## PAI concepts used
 
| PAI lesson | How it's used here |
|---|---|
| Axioms of Probability | The posterior must have total area 1 (normalization); P(b < 1) = 1 − P(b ≥ 1) |
| Independence | Errors on different models are independent, so the likelihood is a product; two models' misses in a ratio add their variances |
| Bayes' Theorem | Prior × likelihood → posterior for the slope b |
| Random Variables | Energy, slope and model size are all treated as random; Monte Carlo sampling |
| Probabilistic Models | The data's "story": a line plus Normal noise |
| Continuous Random Variables | Normal noise in log space makes energy log-normal; probability is area under a density |
| Maximum Likelihood | The most likely slope is the one with the smallest total squared miss |
| Gradient Ascent | Fitting the slope numerically and checking it against Q/P |
| Logistic Regression | Same recipe (likelihood → derivative → step), applied to linear regression |
| The Train Test Split | DeepSeek V3.1 and R1 locked away, opened only once |
| Deep Learning | The models studied are deep networks; gradient descent is how they're trained |
 
---
 
## Running the notebook
 
Open `pai_notebook.ipynb` in Google Colab and run the cells in order (or just 'Run All'. The notebook loads the CSVs from `data/`, or from this repository on GitHub if they aren't found locally. Keep `OPEN_TEST_SET = False` until the model is final, so the test set stays locked. Requirements: `numpy`, `pandas`, `matplotlib`.


