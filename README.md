# Quantitative Analysis of Greenhouse Gas Emissions in Colombia

This project performs a comprehensive quantitative statistical analysis of greenhouse gas (GHG) emissions across three Colombian regions — Bogotá, Valle del Cauca, and Caldas — using data from the Climate TRACE 2025 dataset.

## What It Does

The analysis is conducted in `Data_Analysis_v3.ipynb` (Jupyter notebook) and supported by `statistics.py`. It covers three statistical approaches:

### Descriptive Statistics
Emissions are categorised into three macro-sectors (Agriculture, Industry/Energy, Urban/Waste) per region. The analysis computes mean, median, standard deviation, variance, range, skewness, and kurtosis for each region-sector combination. Results are visualised with log-scale boxplots comparing emission distributions across regions.

### Inferential Statistics
Three hypothesis tests examine regional differences:
- **Welch's t-test** (unequal variances): urban waste emissions — Bogotá vs. Valle del Cauca
- **Welch's t-test**: agricultural emissions — Valle del Cauca vs. Caldas
- **Kruskal-Wallis non-parametric test**: industrial emissions across all three regions

### Bayesian Inference (A/B Test)
A PyMC3 Bayesian model estimates the posterior probability that an agricultural emissions source qualifies as a "high emitter" (>50 t CO₂e) in Caldas vs. Valle del Cauca. Beta-Binomial conjugate model with uninformative priors; posterior distributions and 94% HDI credible intervals reported.

## Data

- **`datasets/Bogot__D_C__Capital_District_COL_climate_trace_2025.csv`**
- **`datasets/Caldas_Department_COL_climate_trace_2025.csv`**
- **`datasets/Valle_del_Cauca_Department_COL_climate_trace_2025.csv`**

Source: [Climate TRACE](https://climatetrace.org/) 2025 inventory — per-source GHG emissions in metric tonnes CO₂ equivalent (t CO₂e).

## Libraries

`pandas`, `numpy`, `scipy.stats`, `pymc`, `arviz`, `matplotlib`

---

**Module:** Research Methods (CMP9139) — University of Lincoln, School of Computer Science  
**Submitted as:** Assessment 1 | Academic Year 2025/2026
