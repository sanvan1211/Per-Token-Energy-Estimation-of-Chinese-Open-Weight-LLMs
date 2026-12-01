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
 

## 1. Data and Sources: 

### Supporting Hardware (known and unknown) 

## 2. Models: training data and prediction targets

## 3. Test set: 

DeepSeek V3.1 and DeepSeek R1, the largest Chinese MoE (mixture of experts) models in the data. 

Test question: Can the model predict DeepSeek's energy use per-token from other other models? 

###### (PAI Lesson: The train Test Split) 

## 4. Models: Probabilistic Models, Continuous Random Variables

## 5. Selecting the most accurate model

###### (PAI lesson: Maximum Likelihood, Gradient Ascent)

## Regression 

let x = ln(active params) and y = ln(energy per token

### maximum likelihood 

###

