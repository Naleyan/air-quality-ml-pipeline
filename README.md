# Air Pollution as a Public Health Issue

Air quality has become a critical concern for global public health, with fine particulate matter posing one of the most significant risks. Particles smaller than 2.5 micrometers in diameter (PM2.5) are especially harmful due to their ability to penetrate deep into the lungs and enter the bloodstream. Sustained exposure to these particles is strongly linked to chronic respiratory conditions, cardiovascular disorders, and increased mortality rates.

In response to growing scientific evidence, the World Health Organization updated its air quality recommendations in 2021, setting more protective limits. According to these guidelines, the average annual concentration of PM2.5 should remain below 5 µg/m³, while daily average levels should not exceed 15 µg/m³. These limits reflect the understanding that adverse health effects can occur even at relatively low pollution levels, particularly among sensitive populations.


## Urban Air Quality Challenges in Africa

This work focuses on four major African cities—**Lagos (Nigeria), Nairobi (Kenya), Kampala (Uganda), and Bujumbura (Burundi)**—that are experiencing rapid urban growth. These urban environments face a distinct set of air pollution challenges:
- Accelerated urban expansion leading to higher emissions from road traffic, industrial operations, and energy use.
- Insufficient ground-based air quality monitoring networks, resulting in limited and uneven data availability.
- Multiple and overlapping pollution sources, including vehicle exhaust, biomass combustion, industrial processes, and long-range transport of airborne pollutants.
- A strong reliance on satellite observations as a viable solution for large-scale and consistent air quality assessment where in-situ measurements are scarce.


## Strategic and Operational Objectives

The proposed machine learning framework is designed to support air quality management in data-limited urban settings through several key functions:

- **Pollution forecasting:** anticipating PM2.5 concentrations to enable early warnings when pollution levels are likely to exceed international health guidelines.
- **Continuous and spatially detailed monitoring:** delivering air quality estimates across entire metropolitan areas, including neighborhoods without monitoring stations.
- **Decision-making support for stakeholders:** equipping public authorities, environmental agencies, and non-governmental organizations with actionable insights to:
  - Detect high-exposure zones requiring immediate attention.
  - Monitor changes in air quality following the implementation of policies or mitigation strategies.
  - Allocate resources and interventions more effectively to the most impacted communities. 
- **Public communication:** improving the dissemination of clear and accessible information about air pollution risks, particularly during high-exposure episodes.

By integrating spatio-temporal satellite data with advanced machine learning techniques, this project aims to convert fragmented environmental data into reliable predictive tools, supporting informed policy decisions and contributing to improved public health outcomes in rapidly expanding African cities.


# Goals and Technical Framework

## Overall Project Goals

This work seeks to deliver an end-to-end machine learning system for PM2.5 forecasting that can be reliably used outside an experimental setting. The emphasis is placed on combining solid modeling practices with realistic deployment constrain

### Methodological Focus

The technical component of the project is structured around four main directions:

- evaluating several regression paradigms, from linear models to advanced gradient-boosting methods, in order to identify the most suitable approach for PM2.5 prediction;
- enforcing geographically aware validation schemes to avoid spatial bias and overly optimistic performance estimates;
- refining model behavior through systematic hyperparameter tuning;
- extracting and ranking influential predictors to better understand the drivers of air pollution.

### Operational and Decision-Oriented Focus

From an applied standpoint, the system is designed to:

- reach a level of predictive accuracy compatible with early warning and alerting mechanisms;
- remain robust when transferred across cities with different emission sources and atmospheric conditions;
- provide interpretable outputs that can guide future data acquisition and monitoring strategies;
- rely on a reproducible MLOps workflow that supports continuous improvement as new data becomes available.


# Methodological Design

## Data Preparation and Preprocessing

The input data are heterogeneous, incomplete, and strongly structured in both time and space. To address these constraints, preprocessing is performed with a city-aware logic. Missing values are imputed only within individual cities to preserve temporal continuity without introducing cross-location information. Variables dominated by missing observations are discarded, and records are strictly ordered in time. Model evaluation is based on city-level data separation so that training and validation sets never overlap geographically, closely reflecting real deployment scenarios.


## Model Choice and Justification

Three complementary modeling strategies are explored, each serving a distinct role in the analysis:

- **Linear Regression** acts as a transparent baseline and tests the plausibility of linear relationships.
- **XGBoost** is used to capture non-linear interactions between meteorological, chemical, and temporal variables.
- **LightGBM** offers similar expressive power while providing improved training efficiency on high-dimensional data.

All models are trained using the same features and evaluated under identical validation conditions to ensure fair comparison.


## Feature Construction and Selection

Feature engineering combines domain knowledge with data-driven refinement. Temporal attributes derived from timestamps encode daily, weekly, and seasonal pollution cycles. Spatial variability is represented through location-based encodings derived from geographic coordinates. To reduce redundancy and noise, feature selection relies on a combination of statistical relevance scoring and iterative model-based elimination, resulting in a compact and informative feature set.


## Validation Strategy
Model performance is assessed through a four-fold geographic cross-validation scheme. In each fold, data from one entire city are withheld for testing, forcing the model to generalize to unseen urban environments. This setup limits the influence of spatial autocorrelation and provides realistic estimates of expected performance. Evaluation metrics such as RMSE, MAE, and R² are computed per fold and then aggregated to assess both accuracy and stability across cities.


## Hyperparameter Tuning Process

When optimization is enabled, predefined parameter grids are explored for gradient-boosting models. The search focuses on structural and learning-related parameters, including tree depth, number of estimators, learning rate, and subsampling ratios. Each configuration is evaluated using the same city-based validation strategy, and selection is driven by RMSE minimization. The final model is retrained on the full training dataset, and all experiments are logged in MLflow to ensure traceability. In practice, this optimization step leads to modest but meaningful reductions in prediction error, improving the reliability of pollution forecasts.


# Dataset Overview

The dataset consists of spatio-temporal air quality observations collected in four African cities—Lagos, Nairobi, Kampala, and Bujumbura—between **January 2023** and **February 2024**.

## Dataset Structure

- **Training set:** 8,071 observations × 80 variables  
- **Test set:** 2,783 observations × 79 variables  

## Variable Composition

The target variable corresponds to PM2.5 concentration. Explanatory variables include:

- temporal descriptors derived from dates and hours;
- spatial identifiers such as latitude, longitude, city, and country; 
- atmospheric indicators covering gaseous pollutants (SO₂, CO, NO₂) as well as cloud and ozone-related measurements.

## Data Quality Considerations

Several atmospheric variables show high levels of missingness. In addition, the strong temporal ordering and city-level grouping of the data require careful preprocessing and validation to prevent information leakage and ensure realistic model evaluation.


# Project Structure

```text
air_quality_analysis/
├── data/                          
├── src/
│   ├── pipeline/
│   │   ├── data_processor.py
│   │   ├── feature_engineer.py
│   │   ├── model_trainer.py
│   │   └── evaluator.py
│   ├── utils/
│   │   ├── config.py
│   │   ├── logger.py
│   │   ├── utils.py
│   │   └── evaluation_utils.py
├── scripts/
│   ├── run_pipeline.py
│   └── run_tests.py
├── tests/
│   ├── test_data_processor.py
│   ├── test_feature_engineer.py
│   ├── test_evaluator.py
│   └── test_model_trainer.py
├── mlruns/                        
├── README.md
└── pyproject.toml / uv.lock
```

## Installation

```bash
# Extract the project files
git clone https://gitlab.com/Naleyan/air_quality_analysis.git
cd air_quality_analysis

# Install dependencies and package with uv
uv venv
source .venv/bin/activate
uv python pin 3.12
uv sync

# Verify installation
uv run python scripts/run_pipeline.py 
```

## Usage

### Basic Pipeline

```bash
# Run basic pipeline
uv run python scripts/run_pipeline.py

# Different feature selection methods
uv run python scripts/run_pipeline.py --model linear --method rfe --n-features 15
```

# Advanced Modeling Components
## Use of Non-Linear Algorithms
To move beyond simple linear assumptions, the pipeline incorporates several advanced learning strategies aimed at capturing complex relationships in air pollution dynamics. In particular, non-linear models are leveraged to better represent interactions between atmospheric conditions and pollutant concentrations. The modeling layer includes gradient-boosting approaches capable of handling high-dimensional inputs efficiently, as well as variants that explicitly integrate feature selection techniques. In addition, dedicated optimization procedures are used to refine model parameters and improve both accuracy and generalization performance.

Concretely, the modeling framework relies on:

- gradient-boosted tree ensembles to learn non-linear pollutant–meteorology interactions;
- computationally efficient boosting implementations designed for large and sparse feature spaces;
- optional coupling with statistical or model-driven feature selection methods to reduce noise;
- systematic hyperparameter tuning to move beyond default configurations.


# Experiment Management with MLflow
## Reproducibility and Traceability
MLflow is used as the backbone for experiment tracking and lifecycle management, ensuring that every model run can be reproduced and audited. Each training execution is fully documented, allowing results to be compared across configurations and over time.

During training, the system records a comprehensive set of information, including:

- configuration details such as model family, feature selection strategy, number of retained features, optimization settings, cross-validation design, and dataset characteristics;
- performance indicators, covering cross-validated RMSE, MAE, and R² (both averages and variability), as well as final evaluation scores.

## Tracking Hyperparameter Optimization 
When parameter tuning is activated, MLflow plays a central role in documenting the optimization process. The framework stores the best-performing hyperparameter combinations identified during the search, quantifies the performance gains relative to baseline settings, and records which features were ultimately selected. This makes it possible to assess whether the additional computational cost of optimization translates into meaningful improvements.

## Model Registration and Versioning
### Structured Model Output

For each learning algorithm used in the pipeline, two distinct model artifacts are generated and stored:

- a model corresponding to the best configuration identified during cross-validation;
- a final version retrained on the complete dataset using the selected hyperparameters.

These artifacts are automatically registered under versioned identifiers that distinguish between intermediate and final models for each algorithm family.

### Lifecycle Management Strategy
Model versioning follows a controlled and transparent process. Every training run produces a new registered version enriched with metadata describing the training context and configuration. Models can then be assigned to different lifecycle stages, such as staging, production, or archive.

A typical deployment workflow would involve:

- assigning newly trained models to a staging phase for validation and testing;
- promoting validated models to production once their performance is confirmed;
- retaining previous production models in an archived state to enable rollback or historical comparison.

By structuring model storage and deployment in this way, the registry supports safe updates in operational environments where prediction errors can have direct public health implications. It also allows teams to compare multiple model versions side by side before committing to deployment decisions.


# Experiment Results and Interpretation (MLflow)
## Screenshots 
![MLflow dashboard](/images/1.jpg)
![MLflow dashboard](/images/2.jpg)
![MLflow dashboard](/images/3.jpg)
![MLflow dashboard](/images/4.jpg)

## Overview of Experiment Outcomes
The MLflow experiments provide a comprehensive view of how different modeling choices affect PM2.5 prediction performance. Across all runs, two main factors dominate performance differences: the use of non-linear models and the combination of feature selection with hyperparameter optimization. Linear models consistently fail to capture the complexity of air pollution dynamics, whereas gradient-boosting approaches demonstrate clear advantages.

Performance variability across folds remains moderate, indicating that the models generalize reasonably well across cities despite heterogeneous emission profiles and atmospheric conditions.


## Comparative Performance Across Models

A global comparison of all evaluated configurations highlights clear performance tiers.

| Model | n_features | Selection | Optimized | CV_RMSE | CV_R2 | CV_MAE |
|-------|---------|---------|---------|---------|---------|---------|
| Linear | 15 | SelectKBest | No | 5.75 | -1.68 | 15.08 |
| Linear | 10 | SelectKBest | No | 5.53 | -0.82 | 14.62 |
| Xgboost | 15 | SelectKBest | No | 5.16 | -0.03 | 16.83 |
| Xgboost | 15 | SelectKBest | Yes | 5.14 | 0.03 | 15.52 |
| Xgboost | 15 | RFE | Yes | 5.04 | 0.12 | 14.07 |
| Lightgbm | 15 | SelectKBest | No | 5.17 | -0.01 | 14.94 |
| Lightgbm | 15 | SelectKBest | Yes | 5.09 | 0.07 | 14.03 |
| Lightgbm | 15 | RFE | Yes | 5.04 | 0.11 | 14.01 |

The best results are achieved by **LightGBM** and XGBoost combined with **RFE and hyperparameter optimization**, reaching cross-validated RMSE values close to **5 µg/m³ and positive R² scores**.

## Validation Strategy and Robustness
All reported results rely on a city-level GroupKFold **cross-validation** with four splits. Each evaluation round excludes one entire city from training, forcing the model to operate in a genuinely unseen environment. This conservative setup avoids spatial leakage and yields performance estimates that are representative of real deployment scenarios, particularly for cities lacking historical monitoring data.

## Understanding Model Behavior
### Role of Feature Selection
Feature selection plays a decisive role in model effectiveness. While SelectKBest identifies variables with strong individual correlations, it often retains redundant features and fails to capture interaction effects. In contrast, RFE consistently produces smaller and more informative feature sets, leading to lower prediction errors and more stable cross-city performance.
### Dominant Predictive Signals
Across models, several feature groups repeatedly emerge as influential:

- temporal indicators capturing seasonal and diurnal pollution cycles;
- location-based features encoding city-level baseline differences;
- atmospheric variables related to gaseous pollutants and cloud or ozone conditions.

This convergence across runs suggests that the models learn physically meaningful patterns rather than dataset-specific artifacts.

## Performance in a Public Health Context
When interpreted against WHO air quality guidelines, model performance reveals both strengths and limitations. Cross-validated RMSE values remain close to the annual PM2.5 guideline of 5 µg/m³, indicating that absolute concentration estimates carry non-negligible uncertainty. However, this level of accuracy is sufficient for:

- identifying relative pollution increases;
- detecting periods of elevated health risk;
- supporting early-warning and prioritization mechanisms.

The models are therefore more appropriate for risk-oriented decision support than for regulatory-grade measurement replacement.

## Spatial and Temporal Insights
The evaluation confirms pronounced spatial heterogeneity across cities, with baseline pollution levels varying substantially. Temporal features allow models to exploit recurring patterns such as seasonal trends, weekday–weekend differences, and daily emission cycles. These dynamics are especially well captured by tree-based models, contributing to their superior performance.

## Practical Recommendations
### Recommended Model Configuration
For operational use, **LightGBM with RFE and hyperparameter optimization** offers the best balance between predictive performance, stability, and computational efficiency.

**Intended Applications**
- early warning systems for elevated PM2.5 concentrations;
- identification of high-risk locations and time windows;
- comparative monitoring across cities with limited ground sensors.

**Communicated Limitations**
- prediction uncertainty remains close to health guideline thresholds;
- outputs should not be interpreted as regulatory measurements;
- model performance depends on satellite data quality and coverage.

**Future Directions**
- incorporation of longer historical time series and additional meteorological variables;
- exploration of ensemble strategies combining multiple boosting models;
- adaptation of the framework to new cities through transfer learning;
- tighter integration with public health alerting workflows.

# Methodology
## Data Structuring and Validation
The workflow begins by loading the training and test datasets and aligning their structures. Initial quality control focuses on removing unreliable variables and preparing the data for geographically consistent evaluation:

- columns with more than 70% missing values are removed based on the training set and mirrored in the test set;
- observations are sorted chronologically within each city and missing values are filled using forward–backward propagation;
- a four-fold GroupKFold scheme is defined with cities as grouping units to ensure that training and validation sets remain geographically disjoint.

## Feature Representation
Temporal structure is introduced by deriving multiple calendar-related variables from the date field, capturing yearly, monthly, weekly, daily, and hourly patterns, as well as broader seasonal effects through quarter indicators.
Spatial information is encoded by merging rounded latitude and longitude values into a single location-based feature that reflects city-level characteristics.
To ensure consistent encoding of categorical variables, the training and test datasets are temporarily merged, categorical columns are label-encoded (with dates treated as timestamps), and the datasets are then separated again.
Finally, a configurable feature selection step is applied to reduce dimensionality. Depending on the chosen option, features are selected either through statistical relevance (SelectKBest with an F-test) or via model-driven elimination (RFE using linear regression), while excluding the target variable and non-informative metadata.

## Modeling and Evaluation
The learning stage relies on a small set of complementary models:

- Linear regression is used as a simple and interpretable baseline;
- XGBoost and LightGBM are employed to capture non-linear spatio-temporal relationships.

All models are trained on the same selected feature set to ensure fair comparison. Performance is assessed using city-level cross-validation, where each fold withholds one entire city. RMSE, MAE, and R² are computed per fold and summarized using mean and standard deviation.

## Optimization and Experiment Tracking

When hyperparameter optimization is enabled, gradient-boosting models are tuned using GridSearchCV with the same grouped cross-validation strategy. The search explores a restricted set of parameters related to model complexity and learning dynamics, and model selection is driven by RMSE minimization. The selected configuration is then retrained on the full training dataset.

### Cross-Validation Protocol

Model performance is evaluated using a city-based GroupKFold procedure with four splits. In each iteration, data from one entire city are held out for validation, while the remaining cities are used for training. This design prevents spatial leakage and closely reflects real deployment conditions.

Evaluation metrics—including RMSE, MAE, and R²—are computed for each fold and summarized using the mean and standard deviation.

### Hyperparameter Optimization

For XGBoost and LightGBM models, GridSearchCV explores a carefully defined hyperparameter grid, including:
- number of trees,
- tree depth,
- learning rate,
- subsampling ratios.

Each hyperparameter configuration is trained and evaluated using grouped cross-validation with negative RMSE as the optimization criterion. The configuration yielding the lowest cross-validated RMSE is selected, re-evaluated for clean metrics, and then retrained on the full training dataset.

### Experiment Tracking and Model Registration

When MLflow integration is enabled, the pipeline logs all relevant experiment metadata, including:
- optimized hyperparameters and model configurations;
- cross-validation metrics before and after optimization;
- registered artifacts for both the cross-validated model and the final retrained model.

All models are stored in the MLflow Model Registry, ensuring full traceability of modeling decisions and supporting reproducible experimentation and controlled deployment.
