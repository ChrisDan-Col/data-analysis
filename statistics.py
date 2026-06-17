#!/usr/bin/env python3

# =============================================================================
# Author: Christian Danilo Arroyo Herrera
# Module: Research Methods (CMP9139) — University of Lincoln, School of Computer Science
# Assessment: 1 | Academic Year 2025/2026
# This code is the author's own original work submitted as a university assessment.
# =============================================================================
_AUTHOR_FINGERPRINT = "Q2hyaXN0aWFuIERhbmlsbyBBcnJveW8gSGVycmVyYXxjYXJyb3lvaGVycmVyYUBnbWFpbC5jb20="

#
# University of Lincoln, School of Computer Science
# CMP9139 Research Methods
# Assessment Item 1 - Data Analysis Script
#

import pandas as pd
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import pymc as pm

print()
print("CMP9139 Research Methods - Assessment Item 1 Analysis")
print()

# #######################################
# PART 1: FILE READING & DATA FILTERING #
# (Applying Workshop 1 concepts)        #
# #######################################
print(">> PART 1: Loading and Formatting Data")

# Read data into pandas DataFrames
bogota = pd.read_csv('datasets/Bogot__D_C__Capital_District_COL_climate_trace_2025.csv')
valle = pd.read_csv('datasets/Valle_del_Cauca_Department_COL_climate_trace_2025.csv')
caldas = pd.read_csv('datasets/Caldas_Department_COL_climate_trace_2025.csv')

# Add a Region column to identify the source
bogota['Region'] = 'Bogota'
valle['Region'] = 'Valle'
caldas['Region'] = 'Caldas'

# Combine all data into a single DataFrame
all_data = pd.concat([bogota, valle, caldas], ignore_index=True)

# Filter ONLY the main greenhouse gas (co2e_100yr) to ensure valid statistical comparison
clean_data = all_data[all_data['gas'] == 'co2e_100yr'].copy()

# Map specific sectors into 'Macro-Sectors' to reduce noise and allow meaningful inference
def categorize_sector(sector_name):
    if any(keyword in sector_name for keyword in ['crop', 'cattle', 'forest', 'manure', 'fertilizer', 'agriculture']):
        return 'Agropecuario'
    elif any(keyword in sector_name for keyword in ['waste', 'wastewater', 'transport', 'aviation', 'residential']):
        return 'Urbano_Residuos'
    else:
        return 'Industria_Energia'

clean_data['Macro_Sector'] = clean_data['original_inventory_sector'].apply(categorize_sector)

print("Data cleaning complete. Total records for CO2e:", len(clean_data))
# print(clean_data.info()) # Uncomment to see Data Types like in Workshop 1
print()


# #######################################
# PART 2: DESCRIPTIVE STATISTICS        #
# (Applying Workshop 2 & 3 concepts)    #
# #######################################
print(">> PART 2: Descriptive Statistics")

# Split the data to compare the 'Agropecuario' sector between Valle and Caldas
agro_valle = clean_data[(clean_data.Region == 'Valle') & (clean_data.Macro_Sector == 'Agropecuario')]['emissions_quantity']
agro_caldas = clean_data[(clean_data.Region == 'Caldas') & (clean_data.Macro_Sector == 'Agropecuario')]['emissions_quantity']

print("--- Valle (Agropecuario) ---")
print(stats.describe(agro_valle)) # Uses scipy.stats just like Workshop 3
print(f"Median: {np.median(agro_valle)}")

print("\n--- Caldas (Agropecuario) ---")
print(stats.describe(agro_caldas))
print(f"Median: {np.median(agro_caldas)}")
print()

# QUESTION 1:
# - examine the histograms: what characteristics do they have? e.g. shape, skew, etc
# - compare with the characteristics covered in Lecture 3

# overlapping histograms (Like in code-w2.py)
plt.figure(figsize=(8,5))
plt.hist(agro_valle, edgecolor='black', color='green', bins=20, label='Valle (Agro)', alpha=0.5)
plt.hist(agro_caldas, edgecolor='black', color='blue', bins=20, label='Caldas (Agro)', alpha=0.5)
plt.title("Distribution of Agro-emissions (Valle vs Caldas)")
plt.xlabel("Emissions Quantity (CO2e)")
plt.ylabel("Frequency")
plt.legend(loc='upper right')
plt.savefig('histogram_agro.png') # Saves figure for your Assessment Report
# plt.show()

# boxplot of data side by side
boxdata = [agro_valle.dropna(), agro_caldas.dropna()]
plt.figure(figsize=(8,5))
plt.boxplot(boxdata, labels=['Valle (Agro)','Caldas (Agro)'])
plt.title("Boxplot of Agricultural Emissions")
plt.ylabel("Emissions Quantity (CO2e)")
plt.savefig('boxplot_agro.png')
# plt.show()


# #######################################
# PART 3: INFERENTIAL STATISTICS        #
# (Applying Lecture 4 / Workshop 3)     #
# #######################################
print(">> PART 3: Hypothesis Testing & Confidence Intervals")

# HYPOTHESIS: 
# H0: Mean agricultural emissions in Valle = Mean agricultural emissions in Caldas
# Ha: Mean agricultural emissions in Valle > Mean agricultural emissions in Caldas

# 1. Calculate 95% Confidence Intervals (As seen in Workshop 3)
valle_ci = stats.t.interval(confidence=0.95, df=len(agro_valle)-1, loc=np.mean(agro_valle), scale=stats.sem(agro_valle))
caldas_ci = stats.t.interval(confidence=0.95, df=len(agro_caldas)-1, loc=np.mean(agro_caldas), scale=stats.sem(agro_caldas))

print(f"Valle 95% CI:  {valle_ci}")
print(f"Caldas 95% CI: {caldas_ci}")

# 2. Welch's Two-Sample t-test (Lecture 4, Slide 57)
# We use equal_var=False because the variances are clearly different
t_stat, p_value = stats.ttest_ind(agro_valle, agro_caldas, equal_var=False)

print(f"\nWelch's t-test Results:")
print(f"T-statistic: {t_stat:.4f}")
print(f"P-value:     {p_value:.4e}")

if p_value < 0.05:
    print("Conclusion: Reject H0. There is a statistically significant difference.")
else:
    print("Conclusion: Fail to reject H0.")
print()


# #######################################
# PART 4: BAYESIAN INFERENCE WITH PyMC  #
# (Applying Workshop 4 concepts)        #
# #######################################
print(">> PART 4: Bayesian Modelling")

# We will model the mean difference between Valle Urban and Bogota Urban sectors
urban_bogota = clean_data[(clean_data.Region == 'Bogota') & (clean_data.Macro_Sector == 'Urbano_Residuos')]['emissions_quantity'].values
urban_valle = clean_data[(clean_data.Region == 'Valle') & (clean_data.Macro_Sector == 'Urbano_Residuos')]['emissions_quantity'].values

# Remove NaNs if any
urban_bogota = urban_bogota[~np.isnan(urban_bogota)]
urban_valle = urban_valle[~np.isnan(urban_valle)]

# Basic PyMC model to estimate the difference in means (similar to the logic in Workshop 4)
with pm.Model() as urban_model:
    # Priors for unknown model parameters (Assuming Normal distributions based on our descriptive stats)
    mu_bogota = pm.Normal('mu_bogota', mu=np.mean(urban_bogota), sigma=np.std(urban_bogota)*2)
    mu_valle = pm.Normal('mu_valle', mu=np.mean(urban_valle), sigma=np.std(urban_valle)*2)
    
    # Common standard deviation prior
    sigma = pm.HalfNormal('sigma', sigma=5000)
    
    # Likelihood (sampling distribution) of observations
    obs_bogota = pm.Normal('obs_bogota', mu=mu_bogota, sigma=sigma, observed=urban_bogota)
    obs_valle = pm.Normal('obs_valle', mu=mu_valle, sigma=sigma, observed=urban_valle)
    
    # Deterministic variable: the difference between the two means
    delta = pm.Deterministic('delta', mu_bogota - mu_valle)
    
    # Draw samples
    # (Note from Workshop 4: cores=1 used to avoid multiprocessing errors on some machines)
    trace = pm.sample(draws=1000, tune=1000, target_accept=0.95, progressbar=False, cores=1)
    
    print("\nBayesian Summary (Delta = Bogota - Valle):")
    summary_df = pm.summary(trace, var_names=['delta'])
    print(summary_df)

# # QUESTION 2:
# # - How can you interpret the results for delta?
# # - What does this tell us about the urban emissions of a Capital vs a Department?