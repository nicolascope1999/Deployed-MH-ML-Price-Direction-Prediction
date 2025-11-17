DATASET = 'EURUSD_D1.csv'
TICKER = 'C:EURUSD'
VOLUME_TYPE_TICKER = True

# Install dependencies from requirements.txt using subprocess (avoid IPython %pip magic)
import subprocess, sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import pickle
import json
from sklearn.model_selection import GridSearchCV

# Machine learning
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# Import our custom modules
from MH_Feature_Selection import GeneticAlgorithm
from MH_Feature_Engineering import engineer_adaptive_moving_average, engineer_fractal_dimension_indicator
from MH_feature_engineering_baseline import compute_baseline_features, compute_target_rule

# Ensure the 'model' directory exists
run_directory = "model"
os.makedirs(run_directory, exist_ok=True)

data = pd.read_csv(f'raw_data/{DATASET}')

# Rename columns to match required OHLCV format
data.columns = ['Datetime', 'Open', 'High', 'Low', 'Close', 'Volume']

# Convert 'Datetime' column to datetime format and set as index
data['Datetime'] = pd.to_datetime(data['Datetime'])
data = data.set_index('Datetime')

months_to_use = 72  # Increased to 72 months to get more data
end_date_dynamic = data.index.max()
start_date_dynamic = end_date_dynamic - timedelta(days=months_to_use * 30)

# add a buffer of 100 days to account for lookback periods in feature engineering
start_date_dynamic -= timedelta(days=100)

# Filter the data based on the chosen option
filtered_data = data.loc[start_date_dynamic:end_date_dynamic]

# Use the modularized feature engineering function
feature_df = compute_baseline_features(filtered_data, volume_type_ticker=VOLUME_TYPE_TICKER)

## Create Target Variable (3-Class Classification with Dynamic Thresholds)

# Set constants for target generation (matching Chosen_Features.ipynb)
LOOKBACK = 20  # Lookback period for volatility calculation
PREDICTION_HORIZON = 5  # Predict price movement 5 periods ahead
MULTIPLIER = 1  # Volatility multiplier for threshold calculation

# Use the modularized target creation function
feature_df = compute_target_rule(
    feature_df, 
    lookback=LOOKBACK, 
    prediction_horizon=PREDICTION_HORIZON, 
    multiplier=MULTIPLIER
)

# Use the engineered features as our main data
data = feature_df.copy()

# Remove any NaN values created by indicators
initial_rows = len(data)
data = data.dropna()
dropped_rows = initial_rows - len(data)

# Save feature names for later reference
feature_names = [col for col in data.columns if col != 'Target']

# Prepare features and target
X = data[feature_names].copy()
y = data['Target'].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=feature_names, index=X.index)

# GA Feature Selection for Random Forest
# Configure enhanced GA parameters for improved performance
ga_params = {
    'pop_size': 50,                 # Population size
    'elite_size': 5,                # Increased elite preservation for better convergence
    'max_generations': 30,          # Maximum generations
    'min_features': 15,             # Minimum features to select
    'max_features': 50,             # Maximum features to select
    'cv_folds': 3,                  # Cross-validation folds (reduced for smaller datasets)
    'diversity_threshold': 0,       # Lowered for more aggressive diversity management
    'calm_before_storm': 5,         # Reduced for faster adaptation (natural disaster trigger)
    'debug': True                   # Enable detailed logging
}


ga_rf = GeneticAlgorithm(
    X_scaled, y, feature_names,
    model_type='random_forest',
    **ga_params
)

selected_features_rf = ga_rf.run(verbose=True)

# Save selected features
with open(os.path.join(run_directory, 'selected_features_rf.pkl'), 'wb') as f:
    pickle.dump(selected_features_rf, f)

ga_xgb = GeneticAlgorithm(
    X_scaled, y, feature_names,
    model_type='xgboost',
    **ga_params
)

selected_features_xgb = ga_xgb.run(verbose=True)

# Save selected features
with open(os.path.join(run_directory, 'selected_features_xgb.pkl'), 'wb') as f:
    pickle.dump(selected_features_xgb, f)

# Use the original data for feature engineering
engineering_data = data[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
engineering_target = data['Target'].copy()

# Configure GA parameters for feature engineering
ga_fe_params = {
    'pop_size': 30,
    'max_generations': 20,
    'crossover_rate': 0.8,
    'mutation_rate': 0.2,
    'cv_folds': 3,
    'random_state': 42
}

# Engineer AMA feature
ama_feature, ama_details = engineer_adaptive_moving_average(
    engineering_data, engineering_target, **ga_fe_params
)
ama_best_params = ama_details['best_parameters']
ama_best_fitness = ama_details['best_fitness']

# Add AMA to the dataset
ama_feature_name = 'AMA_GA_Optimized'

# Save AMA optimized parameters
ama_optimized_params = {
    'best_params': ama_best_params,
    'best_fitness': ama_best_fitness,
    'feature_name': ama_feature_name
}
with open(os.path.join(run_directory, 'ama_optimized_params.json'), 'w') as f:
    json.dump(ama_optimized_params, f, indent=2)

print(f"AMA optimized parameters saved: {ama_best_params}")

fdi_feature, fdi_details = engineer_fractal_dimension_indicator(
    engineering_data, engineering_target, **ga_fe_params
)
fdi_best_params = fdi_details['best_parameters']
fdi_best_fitness = fdi_details['best_fitness']

# Add FDI to the dataset
fdi_feature_name = 'FDI_GA_Optimized'

# Save FDI optimized parameters
fdi_optimized_params = {
    'best_params': fdi_best_params,
    'best_fitness': fdi_best_fitness,
    'feature_name': fdi_feature_name
}
with open(os.path.join(run_directory, 'fdi_optimized_params.json'), 'w') as f:
    json.dump(fdi_optimized_params, f, indent=2)

print(f"FDI optimized parameters saved: {fdi_best_params}")

# Ensure engineered features have the same length as original data
if len(ama_feature) != len(data):
    print(f"Adjusting AMA feature length from {len(ama_feature)} to {len(data)}")
    ama_feature = ama_feature[:len(data)]

if len(fdi_feature) != len(data):
    print(f"Adjusting FDI feature length from {len(fdi_feature)} to {len(data)}")
    fdi_feature = fdi_feature[:len(data)]

# Add engineered features to the dataset splits
# First, add to the original data
data_with_engineered = data.copy()
data_with_engineered[ama_feature_name] = ama_feature
data_with_engineered[fdi_feature_name] = fdi_feature

# Remove any NaN values that might have been introduced
data_with_engineered = data_with_engineered.dropna()

# Combine selected features with engineered features for each model
enhanced_features_rf = list(selected_features_rf[2]) + [ama_feature_name, fdi_feature_name]
enhanced_features_xgb = list(selected_features_xgb[2]) + [ama_feature_name, fdi_feature_name]

# Save enhanced feature lists
enhanced_features = {
    'rf': enhanced_features_rf,
    'xgb': enhanced_features_xgb
}

# Prepare enhanced datasets for each model
enhanced_datasets = {}

# Time-series 80/10/10 split
n_samples = len(X)
train_size = int(n_samples * 0.8)
val_size = int(n_samples * 0.1)

train_indices = X.index[:train_size]
val_indices = X.index[train_size:train_size + val_size]
test_indices = X.index[train_size + val_size:]

# Align engineered features with the split indices
# Get the overlapping indices between data_with_engineered and our splits
available_indices = data_with_engineered.index
train_available = train_indices.intersection(available_indices)
val_available = val_indices.intersection(available_indices)
test_available = test_indices.intersection(available_indices)

# Create enhanced datasets for each model
for model_name, feature_list in enhanced_features.items():
    print(f"\nCreating enhanced dataset for {model_name.upper()}...")
    print(f"Available data points: {len(available_indices)}")
    print(f"Train samples: {len(train_available)}")
    print(f"Val samples: {len(val_available)}")
    print(f"Test samples: {len(test_available)}")
    
    # Check if we have enough data for all splits
    if len(train_available) < 10:
        print(f"Warning: Very few training samples ({len(train_available)}). Consider using more data.")
    
    # Extract features for this model from data_with_engineered
    X_enhanced = data_with_engineered[feature_list].copy()
    y_enhanced = data_with_engineered['Target'].copy()
    
    # Create time-series splits using available indices
    X_train_enh = X_enhanced.loc[train_available].copy()
    y_train_enh = y_enhanced.loc[train_available].copy()
    
    # Handle validation set - if empty, use a portion of training data
    if len(val_available) == 0:
        print("Warning: Empty validation set. Using last 20% of training data for validation.")
        val_size = max(1, len(train_available) // 5)
        val_idx = train_available[-val_size:]
        train_idx = train_available[:-val_size]
        
        X_train_enh = X_enhanced.loc[train_idx].copy()
        X_val_enh = X_enhanced.loc[val_idx].copy()
        y_train_enh = y_enhanced.loc[train_idx].copy()
        y_val_enh = y_enhanced.loc[val_idx].copy()
    else:
        X_val_enh = X_enhanced.loc[val_available].copy() 
        y_val_enh = y_enhanced.loc[val_available].copy()
    
    # Handle test set - if empty, use a portion of training data
    if len(test_available) == 0:
        print("Warning: Empty test set. Using last 20% of available data for testing.")
        test_size = max(1, len(train_available) // 5)
        test_idx = train_available[-test_size:]
        X_test_enh = X_enhanced.loc[test_idx].copy()
        y_test_enh = y_enhanced.loc[test_idx].copy()
    else:
        X_test_enh = X_enhanced.loc[test_available].copy()
        y_test_enh = y_enhanced.loc[test_available].copy()
    
    # Apply feature scaling
    scaler_enh = StandardScaler()
    X_train_enh_scaled = scaler_enh.fit_transform(X_train_enh)
    X_val_enh_scaled = scaler_enh.transform(X_val_enh)
    X_test_enh_scaled = scaler_enh.transform(X_test_enh)
    
    # Convert back to DataFrames
    X_train_enh_scaled = pd.DataFrame(X_train_enh_scaled, columns=feature_list, index=X_train_enh.index)
    X_val_enh_scaled = pd.DataFrame(X_val_enh_scaled, columns=feature_list, index=X_val_enh.index)
    X_test_enh_scaled = pd.DataFrame(X_test_enh_scaled, columns=feature_list, index=X_test_enh.index)
    
    # Store in enhanced datasets
    enhanced_datasets[model_name] = {
        'X_train': X_train_enh_scaled,
        'X_val': X_val_enh_scaled,
        'X_test': X_test_enh_scaled,
        'y_train': y_train_enh,
        'y_val': y_val_enh,
        'y_test': y_test_enh,
        'scaler': scaler_enh,
        'features': feature_list
    }
    
    # Save enhanced scaler
    with open(os.path.join(run_directory, f'scaler_{model_name}_enhanced.pkl'), 'wb') as f:
        pickle.dump(scaler_enh, f)

# Define hyperparameter grids
rf_param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, 15, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2', None]
}

xgb_param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 6, 9],
    'learning_rate': [0.01, 0.1, 0.2],
    'subsample': [0.8, 0.9, 1.0],
    'colsample_bytree': [0.8, 0.9, 1.0]
}

# Store best parameters
best_params = {}

# Hyperparameter tuning for Random Forest
rf_data = enhanced_datasets['rf']

rf_grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42, n_jobs=-1),
    rf_param_grid,
    cv=3,  # 3-fold CV for time efficiency
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

# Combine train and validation for hyperparameter tuning
X_rf_tune = pd.concat([rf_data['X_train'], rf_data['X_val']])
y_rf_tune = pd.concat([rf_data['y_train'], rf_data['y_val']])

rf_grid_search.fit(X_rf_tune, y_rf_tune)

best_params['rf'] = rf_grid_search.best_params_

# Save RF best parameters
with open(os.path.join(run_directory, 'rf_enhanced_best_params.json'), 'w') as f:
    json.dump(rf_grid_search.best_params_, f, indent=2)

# Hyperparameter tuning for XGBoost
xgb_data = enhanced_datasets['xgb']

xgb_grid_search = GridSearchCV(
    XGBClassifier(random_state=42, eval_metric='logloss'),
    xgb_param_grid,
    cv=3,  # 3-fold CV for time efficiency
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

# Combine train and validation for hyperparameter tuning
X_xgb_tune = pd.concat([xgb_data['X_train'], xgb_data['X_val']])
y_xgb_tune = pd.concat([xgb_data['y_train'], xgb_data['y_val']])

xgb_grid_search.fit(X_xgb_tune, y_xgb_tune)

best_params['xgb'] = xgb_grid_search.best_params_

# Save XGBoost best parameters
with open(os.path.join(run_directory, 'xgb_enhanced_best_params.json'), 'w') as f:
    json.dump(xgb_grid_search.best_params_, f, indent=2)



# Train Enhanced Models with Tuned Hyperparameters
# Train Enhanced Random Forest Model with best parameters
rf_enhanced = RandomForestClassifier(
    random_state=42,
    n_jobs=-1,
    **best_params['rf']
)

rf_enhanced.fit(X_rf_tune, y_rf_tune)

# Save enhanced Random Forest model
with open(os.path.join(run_directory, 'rf_enhanced_tuned.pkl'), 'wb') as f:
    pickle.dump(rf_enhanced, f)

# Train Enhanced XGBoost Model with best parameters
xgb_enhanced = XGBClassifier(
    random_state=42,
    eval_metric='logloss',
    **best_params['xgb']
)

xgb_enhanced.fit(X_xgb_tune, y_xgb_tune)

# Save enhanced XGBoost model
with open(os.path.join(run_directory, 'xgb_enhanced_tuned.pkl'), 'wb') as f:
    pickle.dump(xgb_enhanced, f)

