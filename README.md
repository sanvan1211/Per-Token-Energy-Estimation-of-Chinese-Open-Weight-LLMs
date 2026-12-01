## PAI Final Project: 
# Per-token energy estimation of Chinese Open-Weight Large Language Models

Final Project for Stanford University's Probability for Artificial Intelligence (PAI): Predicting the Energy Use of Unmeasured Chinese LLMs 

## Question: 
How much energy do the newest Chinese Open-weight models, such as **Kimi K3, Qwen 3.8, Deepseek V4 Flash, GLM 5.2,Seed-OSS** use per token. 

None of these models have been measured by an independent benchmark, this project learns how energy scales with model size that have beeb measured and then predicts the unmeasured ones. Each prediction is a range. 

Also, this project is not a test for accuracy, rather, it’s an implementation of the concepts taught in Stanford's Probability for Artificial Intelligence (PAI). This online course is modeled after Stanford's CS109-_Probability for Computer Scientists_. 

**PAI Student Portfolio: https://pai.stanford.edu/pai1/portfolio/3lIXwnnpk0VqOmLe7lOonrgzKu62**

# Methodology


```
Measured models (ML.ENERGY)            Unmeasured models
───────────────────────────            ─────────────────
Qwen 3, DeepSeek V3.1/R1,      fit     Kimi K3, Qwen 3.8,
Llama 3.1, Kimi K3.1, ...     ───────►   DeepSeek V4 Flash,
                           a line in   GLM 5.2, Seed-OSS-36B
ln(energy) vs ln(size)       logs             │
                                              ▼
                              90% range for energy per token
                                              │
                                              ▼
                         × server overhead × cooling (PUE) × grid
                                              │
                                              ▼
                               energy and CO₂ per question
```

1. **Data:** take ML.ENERGY's measurements on B200 GPUs and keep each model's most efficient setup, for both chat and reasoning tasks (about 28 data points).
2. **Lock a test set:** set aside DeepSeek V3.1 and R1, the largest Chinese MoE models, and open them only once, at the end.
3. **Model:** ln(energy per token) = a + b·ln(active params) + adjustments + noise. The noise is Normal, so energy itself is log-normal.
4. **Adjustments:** the costs of reasoning and of FP8 vs. BF16 are averages of log differences, taken from models measured both ways.
5. **Fit:** center the data, find the bottom of the squared-error parabola by hand (b̂ = Q/P), and check that gradient descent finds the same answer.
6. **Bayes:** combine my guess (the prior) with the data to get a distribution for the slope b.
7. **Predict:** sample thousands of outcomes for each target model and report a 90% interval.
8. **Test:** check the locked DeepSeek models, then compare with Neuralwatt's independent ratios (K3 ≈ 3.6× GLM 5.2, DeepSeek V4 Flash ≈ 0.19× GLM 5.2).
### PAI concepts used
 
| Concept | Where |
|---|---|
| Probabilistic models | The model's story: line + Normal noise |
| Continuous random variables | Energy is log-normal |
| Maximum likelihood | The most likely slope is the slope with the smallest total squared miss |
| Gradient ascent / descent | Fitting the slope numerically and checking it against the hand formula |
| Bayes' theorem | Prior guess × likelihood → posterior for the slope |
| Train/test split | Locked DeepSeek test set, opened once |
 
### Calculus used (AP Calculus AB only)
 
- Derivative of a parabola set to zero, plus the second derivative test
- Gradient descent on a one-variable function
- Integrals as area (trapezoid-rule sums) for probabilities
---
 
## Models
 
| Role | Models |
|---|---|
| **Training data** (measured) | Qwen 3 (8B, 14B, 32B, 30B-A3B, 235B-A22B), Llama 3.1 (8B, 70B, 405B), Llama 3.3 70B, Gemma 3 (12B, 27B), NVIDIA Nemotron Nano (9B, 12B), GPT OSS (20B, 120B) |
| **Locked test set** (measured) | DeepSeek V3.1, DeepSeek R1-0528 |
| **Predictions** (unmeasured) | Kimi K3 (Moonshot), Qwen 3.8 flagship (Alibaba), DeepSeek V4 Flash, GLM 5.2 (Z.ai), Seed-OSS-36B (ByteDance) |
 
---
 
## Repository layout
 
```
README.md           ← this file
METHODOLOGY.md      ← full method, equations and sources
data/               ← filtered model table, test-set list
derivation/         ← hand derivation of b̂ = Q/P (photo or LaTeX)
notebook.ipynb      ← analysis, one section per method step
writeup/            ← 2-page PDF, thumbnail, video script
```
 
---

### maximum likelihood 

###

