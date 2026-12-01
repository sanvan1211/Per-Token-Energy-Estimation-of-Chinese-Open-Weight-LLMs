#### PAI Final Project: 
# Per-token energy estimation of Chinese Open-Weight Large Language Models

Final Project for Stanford University's Probability for Artificial Intelligence (PAI): Predicting the Energy Use of Unmeasured Chinese LLMs 

## Question: 
How much energy do the newest Chinese Open-weight models, such as **Kimi K3, Qwen 3.8, Deepseek V4 Flash, GLM 5.2,Seed-OSS** use per token. 

None of these models have been measured by an independent benchmark, this project learns how energy scales with model size that have beeb measured and then predicts the unmeasured ones. Each prediction is a range. 

Also, this project is not a test for accuracy, rather, it’s an implementation of the concepts taught in Stanford's Probability for Artificial Intelligence (PAI). This online course is modeled after Stanford's CS109-_Probability for Computer Scientists_. 

## Data and Sources: 

Data	Source	Used for
Measured GPU energy per token, active and total params, precision, GPU type and count, average output length	ML.ENERGY Leaderboard v3 public data (ml-energy/leaderboard → public/data, JSON, updated 2026-02-16)	Training and test data
Parameter counts for the prediction targets	Official model cards (Moonshot, Alibaba, DeepSeek, Z.ai, ByteDance)	Inputs for predictions
Energy ratios K3 / GLM 5.2 ≈ 3.6× and DSv4F / GLM 5.2 ≈ 0.19×	Neuralwatt blog, Aug 3, 2026	External test
Estimated Wh per chat and per agentic session	CLEER dashboard (Sustainable AI Group)	Optional comparison
Shares of non-GPU server energy	Google, Measuring the environmental impact of AI inference (2025)	Overhead multiplier
Data center PUE	Uptime Institute 2025 survey; Carbon Brief (China)	Cooling multiplier
Grid carbon intensity	Ember (country-level data)	Optional CO₂ step
