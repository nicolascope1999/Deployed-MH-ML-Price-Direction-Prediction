"""
Backtesting Script for ML Price Direction Prediction Model

This script performs walk-forward backtesting by:
1. Removing the last TESTING_PERIOD rows from the dataset
2. Training an initial model with remaining data
3. Making predictions on held-out data one row at a time
4. Retraining the model incrementally with each new data point
5. Saving all prediction results for later evaluation

Usage:
    python backtesting.py
"""

import os
import sys
import pandas as pd
import numpy as np
import json
import pickle
import csv
import time
import requests
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Simple function to load .env file
def load_env_file(filepath='.env'):
    """Simple .env file loader"""
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    os.environ[key.strip()] = value.strip()

# Load environment variables
load_env_file()

# Import our custom modules
from MH_feature_engineering_baseline import compute_baseline_features, compute_target_rule

# Configuration
DATASET_PATH = "raw_data/BRENTCMDUSD_H1.csv"
TESTING_PERIOD = 5  # Number of days to hold out for backtesting
BACKTESTING_MODEL_DIR = "backtesting_model"
RESULTS_DIR = "backtesting_results"
VOLUME_TYPE_TICKER = True

# ============================================================================
# TIME PERIOD CONFIGURATION
# ============================================================================
# Configure how much historical data to use for training
# This allows you to limit the dataset to recent periods for faster processing
# or to test performance on specific market conditions

USE_LIMITED_TIME_PERIOD = True  # Set to False to use all available data
TIME_PERIOD_MONTHS = 6         # Number of months of data to use (when USE_LIMITED_TIME_PERIOD=True)

# Additional time period options:
TIME_PERIOD_OPTIONS = {
    "3_months": 3,
    "6_months": 6,
    "12_months": 12,
    "24_months": 24,
    "36_months": 36,
    "all_data": None  # Use all available data
}

# Alternative: Use specific date range instead of months
USE_CUSTOM_DATE_RANGE = False
CUSTOM_START_DATE = "2024-01-01"  # Format: "YYYY-MM-DD"
CUSTOM_END_DATE = "2024-12-31"    # Format: "YYYY-MM-DD"

print("Time Period Configuration:")
if USE_CUSTOM_DATE_RANGE:
    print(f"   Using custom date range: {CUSTOM_START_DATE} to {CUSTOM_END_DATE}")
elif USE_LIMITED_TIME_PERIOD:
    print(f"   Using last {TIME_PERIOD_MONTHS} months of data")
else:
    print("   Using all available historical data")
print("=" * 60)

# Telegram Configuration
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

# Prediction labels
PREDICTION_LABELS = {
    0: "DOWN ⬇️",
    1: "UP ⬆️", 
    2: "SIDEWAYS ↔️"
}

class TelegramNotifier:
    """Class to handle Telegram notifications for backtesting"""
    
    def __init__(self, bot_token=None, chat_id=None):
        self.bot_token = bot_token or TELEGRAM_BOT_TOKEN
        self.chat_id = chat_id or TELEGRAM_CHAT_ID
        self.enabled = bool(self.bot_token and self.chat_id)
        
        if not self.enabled:
            print("Telegram notifications disabled: Missing bot token or chat ID")
    
    def send_message(self, message, parse_mode='HTML'):
        """Send a message to Telegram"""
        if not self.enabled:
            print("Telegram disabled - would have sent:", message[:100] + "...")
            return False
        
        try:
            url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
            payload = {
                'chat_id': self.chat_id,
                'text': message,
                'parse_mode': parse_mode
            }
            
            response = requests.post(url, json=payload)
            response.raise_for_status()
            
            print("Telegram message sent successfully!")
            return True
            
        except Exception as e:
            print(f"Failed to send Telegram message: {e}")
            return False
    
    def format_backtesting_message(self, step, total_steps, date, close_price, predictions, probabilities):
        """Format backtesting prediction results for Telegram"""
        # Create emoji based on ensemble prediction
        ensemble_pred = predictions.get('ensemble', predictions.get('rf', 0))
        if ensemble_pred == 1:
            trend_emoji = "📈"
        elif ensemble_pred == 0:
            trend_emoji = "📉"
        else:
            trend_emoji = "↔️"
        
        message = f"""🧪 <b>Backtesting Step {step}/{total_steps}</b> {trend_emoji}

📊 <b>Dataset:</b> BRENTCMDUSD_H1.csv
📅 <b>Date:</b> {date.strftime('%Y-%m-%d %H:%M:%S')}
💰 <b>Close Price:</b> {close_price:.5f}
🎯 <b>Prediction Horizon:</b> Next 5 days

📊 <b>MODEL PREDICTIONS:</b>"""
        
        # Add individual model predictions
        for model_name, pred in predictions.items():
            if model_name == 'ensemble':
                continue
                
            if model_name in probabilities:
                proba = probabilities[model_name]
                confidence = max(proba) * 100
                label = PREDICTION_LABELS[pred]
                
                message += f"\n🔸 <b>{model_name.upper()}:</b> {label} ({confidence:.1f}%)"
        
        # Add ensemble prediction if available
        if 'ensemble' in predictions:
            proba = probabilities['ensemble']
            confidence = max(proba) * 100
            label = PREDICTION_LABELS[predictions['ensemble']]
            
            message += f"\n\n🏆 <b>ENSEMBLE:</b> {label} ({confidence:.1f}%)"
            message += f"\n📊 Down: {proba[0]*100:.1f}% | Up: {proba[1]*100:.1f}% | Sideways: {proba[2]*100:.1f}%"
        
        message += f"\n\n🔬 Backtesting in progress..."
        
        return message
    
    def format_detailed_results_message(self, result, model_artifacts, execution_time=None):
        """Format detailed results for Telegram including all model parameters"""
        step = result['step']
        date = result['date']
        close_price = result['close_price']
        predictions = result.get('predictions', {})
        probabilities = result.get('probabilities', {})
        training_details = model_artifacts.get('training_details', {})
        
        # Header
        message = f"""📋 <b>Detailed Results - Step {step}</b>

📊 <b>Dataset:</b> BRENTCMDUSD_H1.csv
📅 <b>Date:</b> {date.strftime('%Y-%m-%d %H:%M:%S')}
💰 <b>Close Price:</b> {close_price:.5f}
📊 <b>Training Samples:</b> {result.get('model_training_samples', 0):,}
⏱️ <b>Execution Time:</b> {execution_time:.2f}s

🎯 <b>PREDICTIONS & CONFIDENCE:</b>"""
        
        # Add predictions with probabilities
        for model_name in ['rf', 'xgb', 'ensemble']:
            if model_name in predictions:
                pred = predictions[model_name]
                label = PREDICTION_LABELS.get(pred, 'UNKNOWN')
                
                if model_name in probabilities:
                    proba = probabilities[model_name]
                    confidence = max(proba) * 100
                    message += f"\n🔸 <b>{model_name.upper()}:</b> {label} ({confidence:.1f}%)"
                    message += f"\n   📊 Down:{proba[0]*100:.1f}% Up:{proba[1]*100:.1f}% Side:{proba[2]*100:.1f}%"
                else:
                    message += f"\n🔸 <b>{model_name.upper()}:</b> {label}"
        
        # Feature selection details
        message += f"\n\n🔍 <b>FEATURE SELECTION:</b>"
        message += f"\n🌲 RF Features: {training_details.get('rf_selected_features_count', 0)}"
        message += f"\n🚀 XGB Features: {training_details.get('xgb_selected_features_count', 0)}"
        
        return message
    
    def send_detailed_results(self, result, model_artifacts, execution_time=None):
        """Send detailed results via Telegram"""
        if not self.enabled:
            return False
        
        message = self.format_detailed_results_message(result, model_artifacts, execution_time)
        return self.send_message(message)
    
    def send_final_results_summary(self, detailed_file, summary_file, total_steps):
        """Send final results summary with file information"""
        message = f"""📊 <b>Final Backtesting Results Summary</b>

📊 <b>Dataset:</b> BRENTCMDUSD_H1.csv
✅ <b>Completion Status:</b>
🔢 Total Steps Completed: {total_steps}
📈 All predictions processed successfully!

📁 <b>Generated Files:</b>
📋 Detailed Results: <code>{os.path.basename(detailed_file)}</code>
📊 Summary Results: <code>{os.path.basename(summary_file)}</code>

📈 <b>Data Included:</b>
🎯 Model predictions & confidence scores
🔍 Feature selection details  
🧬 GA optimization parameters
📊 Hyperparameter tuning results
⚡ Performance metrics & execution times

🔬 <b>Analysis Ready:</b>
• All model decisions documented
• Complete parameter transparency  
• Performance tracking included
• Error handling captured

💡 Files are saved locally and ready for analysis!

🤖 <i>Metaheuristic ML Backtesting Complete</i>"""
        
        return self.send_message(message)

    def send_backtesting_start(self, total_steps, testing_period, dataset_name=None):
        """Send backtesting start notification"""
        if dataset_name is None:
            dataset_name = os.path.basename(DATASET_PATH).replace('.csv', '')
        
        message = f"""🚀 <b>{dataset_name} Backtesting Started</b>

📊 <b>Dataset:</b> {os.path.basename(DATASET_PATH)}
📊 <b>Configuration:</b>
🔢 Testing Period: {testing_period} days
📈 Total Steps: {total_steps}
🎯 Strategy: Walk-forward analysis

⏱️ Starting backtesting process...
📱 You'll receive updates for each prediction step!

🤖 Powered by Metaheuristic ML"""
        
        return self.send_message(message)
    
    def send_backtesting_complete(self, total_steps, successful_predictions, failed_predictions):
        """Send backtesting completion notification"""
        success_rate = (successful_predictions / total_steps) * 100 if total_steps > 0 else 0
        
        message = f"""✅ <b>Backtesting Completed!</b>

📊 <b>Results Summary:</b>
🔢 Total Steps: {total_steps}
✅ Successful Predictions: {successful_predictions}
❌ Failed Predictions: {failed_predictions}
📈 Success Rate: {success_rate:.1f}%

💾 Results saved to backtesting_results/
📋 Detailed analysis available in CSV/JSON format

🎉 Backtesting process completed successfully!
🤖 Powered by Metaheuristic ML"""
        
        return self.send_message(message)

class BacktestingTrainer:
    """Class to handle model training for backtesting"""
    
    def __init__(self, model_dir=BACKTESTING_MODEL_DIR):
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)
        
        # Import training components
        self.import_training_modules()
    
    def import_training_modules(self):
        """Import necessary modules for training"""
        try:
            from MH_Feature_Selection import GeneticAlgorithm
            from MH_Feature_Engineering import engineer_adaptive_moving_average, engineer_fractal_dimension_indicator
            from sklearn.model_selection import GridSearchCV
            from sklearn.preprocessing import StandardScaler
            from sklearn.ensemble import RandomForestClassifier
            from xgboost import XGBClassifier
            
            self.GeneticAlgorithm = GeneticAlgorithm
            self.engineer_adaptive_moving_average = engineer_adaptive_moving_average
            self.engineer_fractal_dimension_indicator = engineer_fractal_dimension_indicator
            self.GridSearchCV = GridSearchCV
            self.StandardScaler = StandardScaler
            self.RandomForestClassifier = RandomForestClassifier
            self.XGBClassifier = XGBClassifier
            
        except ImportError as e:
            print(f"Error importing training modules: {e}")
            raise
    
    def prepare_data(self, data):
        """Prepare data for training with configurable time period"""
        print(f"Preparing training data...")
        
        # Apply time period filtering based on configuration
        if USE_CUSTOM_DATE_RANGE:
            # Use custom date range
            start_date = pd.to_datetime(CUSTOM_START_DATE)
            end_date = pd.to_datetime(CUSTOM_END_DATE)
            
            # Ensure we have enough data before the start date for lookback calculations
            buffer_start = start_date - timedelta(days=100)
            
            print(f"   Using custom date range: {CUSTOM_START_DATE} to {CUSTOM_END_DATE}")
            print(f"   (with {buffer_start.strftime('%Y-%m-%d')} buffer for feature calculations)")
            
            # Filter data
            mask = (data.index >= buffer_start) & (data.index <= end_date)
            filtered_data = data.loc[mask]
            
        elif USE_LIMITED_TIME_PERIOD and TIME_PERIOD_MONTHS:
            # Use last N months of data
            end_date = data.index.max()
            start_date = end_date - timedelta(days=TIME_PERIOD_MONTHS * 30)
            
            # Add buffer for feature calculations (100 days)
            buffer_start = start_date - timedelta(days=100)
            
            print(f"   Using last {TIME_PERIOD_MONTHS} months of data")
            print(f"   Date range: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
            print(f"   (with {buffer_start.strftime('%Y-%m-%d')} buffer for feature calculations)")
            
            # Filter data
            mask = data.index >= buffer_start
            filtered_data = data.loc[mask]
            
        else:
            # Use all available data
            print(f"   Using all available data ({len(data)} rows)")
            print(f"   Date range: {data.index.min().strftime('%Y-%m-%d')} to {data.index.max().strftime('%Y-%m-%d')}")
            filtered_data = data.copy()
        
        print(f"   Filtered dataset size: {len(filtered_data)} rows")
        
        # Ensure we have minimum required data
        min_required_rows = 200  # Minimum for stable feature engineering
        if len(filtered_data) < min_required_rows:
            print(f"   Warning: Only {len(filtered_data)} rows available, minimum recommended: {min_required_rows}")
            print(f"   Consider increasing TIME_PERIOD_MONTHS or using more historical data")
        
        # Compute baseline features
        feature_df = compute_baseline_features(filtered_data, volume_type_ticker=VOLUME_TYPE_TICKER)
        
        # Create target variable
        feature_df = compute_target_rule(
            feature_df,
            lookback=20,
            prediction_horizon=5,
            multiplier=1
        )
        
        # Remove NaN values
        feature_df = feature_df.dropna()
        
        print(f"   Final feature dataset size: {len(feature_df)} rows")
        print(f"   Features available: {len([col for col in feature_df.columns if col != 'Target'])}")
        
        return feature_df
    
    def run_feature_selection(self, X_scaled, y, feature_names):
        """Run genetic algorithm feature selection"""
        ga_params = {
            'pop_size': 50,
            'elite_size': 5,
            'max_generations': 15,
            'min_features': 15,
            'max_features': 50,
            'cv_folds': 3,
            'diversity_threshold': 0,
            'calm_before_storm': 5,
            'debug': True  # Reduced verbosity for backtesting
        }
        
        # Feature selection for Random Forest
        ga_rf = self.GeneticAlgorithm(
            X_scaled, y, feature_names,
            model_type='random_forest',
            **ga_params
        )
        selected_features_rf = ga_rf.run(verbose=True)
        
        # Feature selection for XGBoost
        ga_xgb = self.GeneticAlgorithm(
            X_scaled, y, feature_names,
            model_type='xgboost',
            **ga_params
        )
        selected_features_xgb = ga_xgb.run(verbose=True)
        
        return selected_features_rf, selected_features_xgb
    
    def engineer_features(self, engineering_data, engineering_target):
        """Engineer AMA and FDI features"""
        ga_fe_params = {
            'pop_size': 30,
            'max_generations': 20,
            'crossover_rate': 0.8,
            'mutation_rate': 0.2,
            'cv_folds': 3,
            'random_state': 42
        }
        
        # Engineer AMA feature
        print("   Optimizing AMA (Adaptive Moving Average) parameters with GA...")
        ama_feature, ama_details = self.engineer_adaptive_moving_average(
            engineering_data, engineering_target, **ga_fe_params
        )
        
        # Engineer FDI feature
        print("   Optimizing FDI (Fractal Dimension Indicator) parameters with GA...")
        fdi_feature, fdi_details = self.engineer_fractal_dimension_indicator(
            engineering_data, engineering_target, **ga_fe_params
        )
        
        return ama_feature, fdi_feature, ama_details, fdi_details
    
    def train_models(self, data, step_num):
        """Train models and save to backtesting model directory"""
        print(f"Training models for step {step_num}...")
        
        # Prepare data
        feature_df = self.prepare_data(data)
        
        if len(feature_df) < 100:
            print(f"Warning: Only {len(feature_df)} samples available for training")
        
        # Prepare features and target
        feature_names = [col for col in feature_df.columns if col != 'Target']
        X = feature_df[feature_names].copy()
        y = feature_df['Target'].copy()
        
        # Scale features
        scaler = self.StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=feature_names, index=X.index)
        
        # Feature selection
        print("   Running feature selection...")
        selected_features_rf, selected_features_xgb = self.run_feature_selection(X_scaled, y, feature_names)
        
        # Feature engineering
        print("   Engineering advanced features...")
        engineering_data = feature_df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
        engineering_target = feature_df['Target'].copy()
        
        ama_feature, fdi_feature, ama_details, fdi_details = self.engineer_features(engineering_data, engineering_target)
        
        # Add engineered features to dataset
        feature_df_enhanced = feature_df.copy()
        
        # Ensure feature lengths match - fix array comparison issue
        ama_len = len(ama_feature) if hasattr(ama_feature, '__len__') else 1
        fdi_len = len(fdi_feature) if hasattr(fdi_feature, '__len__') else 1
        feature_len = len(feature_df_enhanced)
        
        if ama_len != feature_len:
            if hasattr(ama_feature, '__getitem__'):
                ama_feature = ama_feature[:feature_len]
            
        if fdi_len != feature_len:
            if hasattr(fdi_feature, '__getitem__'):
                fdi_feature = fdi_feature[:feature_len]
        
        feature_df_enhanced['AMA_GA_Optimized'] = ama_feature
        feature_df_enhanced['FDI_GA_Optimized'] = fdi_feature
        feature_df_enhanced = feature_df_enhanced.dropna()
        
        # Prepare enhanced feature sets
        enhanced_features_rf = list(selected_features_rf[2]) + ['AMA_GA_Optimized', 'FDI_GA_Optimized']
        enhanced_features_xgb = list(selected_features_xgb[2]) + ['AMA_GA_Optimized', 'FDI_GA_Optimized']
        
        # Prepare data for model training
        models_data = {}
        for model_name, features in [('rf', enhanced_features_rf), ('xgb', enhanced_features_xgb)]:
            X_model = feature_df_enhanced[features].copy()
            y_model = feature_df_enhanced['Target'].copy()
            
            # Scale features
            scaler_model = self.StandardScaler()
            X_model_scaled = scaler_model.fit_transform(X_model)
            X_model_scaled = pd.DataFrame(X_model_scaled, columns=features, index=X_model.index)
            
            models_data[model_name] = {
                'X': X_model_scaled,
                'y': y_model,
                'scaler': scaler_model,
                'features': features
            }
        
        # Define hyperparameter grids (simplified for backtesting speed)
        rf_param_grid = {
            'n_estimators': [50, 100],
            'max_depth': [10, 15, None],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2],
            'max_features': ['sqrt', 'log2']
        }
        
        xgb_param_grid = {
            'n_estimators': [50, 100],
            'max_depth': [3, 6],
            'learning_rate': [0.01, 0.1],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0]
        }
        
        trained_models = {}
        
        # Train Random Forest
        print("   Training Random Forest...")
        rf_grid = self.GridSearchCV(
            self.RandomForestClassifier(random_state=42, n_jobs=-1),
            rf_param_grid,
            cv=3,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        rf_grid.fit(models_data['rf']['X'], models_data['rf']['y'])
        trained_models['rf'] = rf_grid.best_estimator_
        print(f"   Random Forest best params: {rf_grid.best_params_}")
        print(f"   Random Forest CV score: {rf_grid.best_score_:.4f}")
        
        # Train XGBoost
        print("   Training XGBoost...")
        xgb_grid = self.GridSearchCV(
            self.XGBClassifier(random_state=42, eval_metric='logloss'),
            xgb_param_grid,
            cv=3,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        xgb_grid.fit(models_data['xgb']['X'], models_data['xgb']['y'])
        trained_models['xgb'] = xgb_grid.best_estimator_
        print(f"   XGBoost best params: {xgb_grid.best_params_}")
        print(f"   XGBoost CV score: {xgb_grid.best_score_:.4f}")
        
        # Save models and components with comprehensive details
        model_artifacts = {
            'models': trained_models,
            'scalers': {name: data['scaler'] for name, data in models_data.items()},
            'features': {name: data['features'] for name, data in models_data.items()},
            'ama_params': ama_details['best_parameters'],
            'fdi_params': fdi_details['best_parameters'],
            'step': step_num,
            'training_samples': len(feature_df_enhanced),
            # Add comprehensive training details
            'training_details': {
                'rf_best_params': rf_grid.best_params_,
                'rf_cv_score': rf_grid.best_score_,
                'rf_selected_features': models_data['rf']['features'],
                'rf_selected_features_count': len(models_data['rf']['features']),
                'xgb_best_params': xgb_grid.best_params_,
                'xgb_cv_score': xgb_grid.best_score_,
                'xgb_selected_features': models_data['xgb']['features'],
                'xgb_selected_features_count': len(models_data['xgb']['features']),
                'ama_fitness': ama_details.get('fitness', 0),
                'fdi_fitness': fdi_details.get('fitness', 0)
            }
        }
        
        # Save to file
        model_file = os.path.join(self.model_dir, f'model_step_{step_num:03d}.pkl')
        with open(model_file, 'wb') as f:
            pickle.dump(model_artifacts, f)
        
        print(f"   Models saved to {model_file}")
        return model_artifacts


class BacktestingPredictor:
    """Class to handle predictions during backtesting (based on Deployed_Model.py)"""
    
    def __init__(self, model_artifacts):
        self.models = model_artifacts['models']
        self.scalers = model_artifacts['scalers']
        self.features = model_artifacts['features']
        self.ama_params = model_artifacts['ama_params']
        self.fdi_params = model_artifacts['fdi_params']
        
        # Import prediction modules
        self.import_prediction_modules()
    
    def import_prediction_modules(self):
        """Import necessary modules for prediction"""
        try:
            from MH_Feature_Engineering import calculate_ama_with_params, calculate_fdi_with_params
            self.calculate_ama_with_params = calculate_ama_with_params
            self.calculate_fdi_with_params = calculate_fdi_with_params
        except ImportError as e:
            print(f"Error importing prediction modules: {e}")
            raise
    
    def prepare_features(self, historical_data, latest_data):
        """Prepare features for prediction (similar to Deployed_Model.py)"""
        try:
            # Combine historical data with latest data point
            combined_data = pd.concat([historical_data, latest_data], ignore_index=True)
            combined_data = combined_data.set_index('Datetime')
            
            # Compute baseline features
            print(f"     Computing baseline features...")
            feature_df = compute_baseline_features(combined_data, volume_type_ticker=VOLUME_TYPE_TICKER)
            print(f"     Baseline features computed, shape: {feature_df.shape}")
            
            # Add engineered features
            engineering_data = combined_data[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
            
            try:
                print(f"     Engineering AMA feature...")
                # Engineer AMA feature
                ama_feature = self.calculate_ama_with_params(engineering_data, self.ama_params)
                print(f"     AMA feature computed, type: {type(ama_feature)}")
                
                print(f"     Engineering FDI feature...")
                # Engineer FDI feature
                fdi_feature = self.calculate_fdi_with_params(engineering_data, self.fdi_params)
                print(f"     FDI feature computed, type: {type(fdi_feature)}")
                
                # Add to feature dataframe - ensure proper array handling
                ama_len = len(ama_feature) if hasattr(ama_feature, '__len__') else 1
                feature_len = len(feature_df)
                
                print(f"     Adding features to dataframe - AMA len: {ama_len}, Feature len: {feature_len}")
                
                if ama_len == feature_len:
                    feature_df['AMA_GA_Optimized'] = ama_feature.values if hasattr(ama_feature, 'values') else ama_feature
                else:
                    if hasattr(ama_feature, 'values'):
                        feature_df['AMA_GA_Optimized'] = ama_feature.values[-feature_len:]
                    else:
                        feature_df['AMA_GA_Optimized'] = ama_feature[-feature_len:] if hasattr(ama_feature, '__getitem__') else ama_feature
                
                fdi_len = len(fdi_feature) if hasattr(fdi_feature, '__len__') else 1
                
                if fdi_len == feature_len:
                    feature_df['FDI_GA_Optimized'] = fdi_feature.values if hasattr(fdi_feature, 'values') else fdi_feature
                else:
                    if hasattr(fdi_feature, 'values'):
                        feature_df['FDI_GA_Optimized'] = fdi_feature.values[-feature_len:]
                    else:
                        feature_df['FDI_GA_Optimized'] = fdi_feature[-feature_len:] if hasattr(fdi_feature, '__getitem__') else fdi_feature
                
                print(f"     Engineered features added successfully")
                
            except Exception as e:
                print(f"     Warning: Could not create engineered features: {e}")
                feature_df['AMA_GA_Optimized'] = 0.0
                feature_df['FDI_GA_Optimized'] = 0.0
            
            # Get latest features
            print(f"     Extracting latest features...")
            latest_features = feature_df.iloc[-1:].copy()
            
            # Handle NaN values - use pandas methods compatible with newer versions
            if latest_features.isnull().any().any():
                print(f"     Handling NaN values...")
                latest_features = latest_features.ffill().fillna(0)
            
            print(f"     Features prepared successfully, final shape: {latest_features.shape}")
            return latest_features
            
        except Exception as e:
            print(f"     Error in prepare_features: {e}")
            import traceback
            print(f"     Traceback: {traceback.format_exc()}")
            raise
    
    def make_predictions(self, features_df):
        """Make predictions using trained models"""
        predictions = {}
        probabilities = {}
        
        for model_name in ['rf', 'xgb']:
            try:
                # Select features for this model
                selected_cols = self.features[model_name]
                
                # Check for missing features
                missing_features = set(selected_cols) - set(features_df.columns)
                if missing_features:
                    print(f"   Warning: Missing features for {model_name}: {missing_features}")
                    continue
                
                model_features = features_df[selected_cols].copy()
                
                # Scale features
                model_features_scaled = self.scalers[model_name].transform(model_features)
                
                # Make prediction
                prediction = self.models[model_name].predict(model_features_scaled)[0]
                prediction_proba = self.models[model_name].predict_proba(model_features_scaled)[0]
                
                predictions[model_name] = prediction
                probabilities[model_name] = prediction_proba
                
            except Exception as e:
                print(f"   Error making prediction with {model_name}: {e}")
                continue
        
        # Create ensemble prediction
        if len(predictions) >= 2:
            rf_proba = probabilities['rf']
            xgb_proba = probabilities['xgb']
            ensemble_proba = (rf_proba + xgb_proba) / 2
            ensemble_pred = np.argmax(ensemble_proba)
            
            predictions['ensemble'] = ensemble_pred
            probabilities['ensemble'] = ensemble_proba
        
        return predictions, probabilities


def configure_time_period():
    """Display current time period configuration and options"""
    print("\nTIME PERIOD CONFIGURATION")
    print("=" * 60)
    
    if USE_CUSTOM_DATE_RANGE:
        print(f"✓ Current Mode: Custom Date Range")
        print(f"  Start Date: {CUSTOM_START_DATE}")
        print(f"  End Date: {CUSTOM_END_DATE}")
    elif USE_LIMITED_TIME_PERIOD:
        print(f"✓ Current Mode: Limited Time Period")
        print(f"  Months to use: {TIME_PERIOD_MONTHS}")
    else:
        print(f"✓ Current Mode: All Available Data")
    
    print(f"\nAvailable Time Period Options:")
    print(f"  • 3 months  - Quick testing, recent data only")
    print(f"  • 6 months  - Balanced performance/speed [CURRENT: {TIME_PERIOD_MONTHS == 6}]")
    print(f"  • 12 months - More data for training")
    print(f"  • 24 months - Comprehensive training")
    print(f"  • 36 months - Maximum historical context")
    print(f"  • All data  - Use complete dataset")
    
    print(f"\nTo modify time period:")
    print(f"  1. Edit TIME_PERIOD_MONTHS = {TIME_PERIOD_MONTHS}")
    print(f"  2. Set USE_LIMITED_TIME_PERIOD = {USE_LIMITED_TIME_PERIOD}")
    print(f"  3. Or use USE_CUSTOM_DATE_RANGE = {USE_CUSTOM_DATE_RANGE}")
    
    print("=" * 60)

def get_data_info(dataset_path):
    """Get information about the dataset"""
    try:
        # Read just the first and last few rows to get date range
        data = pd.read_csv(dataset_path)
        data.columns = ['Datetime', 'Open', 'High', 'Low', 'Close', 'Volume']
        data['Datetime'] = pd.to_datetime(data['Datetime'])
        
        total_rows = len(data)
        start_date = data['Datetime'].min()
        end_date = data['Datetime'].max()
        date_range_days = (end_date - start_date).days
        
        print(f"\nDATASET INFORMATION")
        print(f"  File: {dataset_path}")
        print(f"  Total Rows: {total_rows:,}")
        print(f"  Date Range: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
        print(f"  Total Days: {date_range_days:,}")
        print(f"  Approximate Years: {date_range_days/365:.1f}")
        
        return {
            'total_rows': total_rows,
            'start_date': start_date,
            'end_date': end_date,
            'date_range_days': date_range_days
        }
    except Exception as e:
        print(f"Error reading dataset info: {e}")
        return None


class BacktestingRunner:
    """Main class to orchestrate the backtesting process"""
    
    def __init__(self, testing_period=TESTING_PERIOD):
        self.testing_period = testing_period
        self.trainer = BacktestingTrainer()
        self.telegram = TelegramNotifier()
        
        # Create results directory
        os.makedirs(RESULTS_DIR, exist_ok=True)
        
        # Setup immediate file saving
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.detailed_results_file = os.path.join(RESULTS_DIR, f'detailed_results_{self.timestamp}.csv')
        self.summary_results_file = os.path.join(RESULTS_DIR, f'summary_results_{self.timestamp}.csv')
        
        # Initialize CSV files with headers
        self._initialize_csv_files()
    
    def _initialize_csv_files(self):
        """Initialize CSV files with headers"""
        
        # Detailed results headers
        detailed_headers = [
            'step', 'date', 'close_price', 'training_samples',
            # Predictions and probabilities
            'rf_prediction', 'rf_confidence', 'rf_prob_down', 'rf_prob_up', 'rf_prob_sideways',
            'xgb_prediction', 'xgb_confidence', 'xgb_prob_down', 'xgb_prob_up', 'xgb_prob_sideways',
            'ensemble_prediction', 'ensemble_confidence',
            # Feature selection details
            'rf_selected_features_count', 'rf_selected_features',
            'xgb_selected_features_count', 'xgb_selected_features',
            # GA Feature Engineering parameters
            'ama_alpha', 'ama_fast_sc', 'ama_slow_sc', 'ama_period',
            'fdi_period', 'fdi_smoothing', 'fdi_noise_factor',
            # Hyperparameter tuning results
            'rf_best_params', 'xgb_best_params',
            # GA fitness scores
            'ama_fitness', 'fdi_fitness',
            'rf_cv_score', 'xgb_cv_score',
            # Execution details
            'execution_time', 'error_message'
        ]
        
        # Summary results headers (simplified)
        summary_headers = [
            'step', 'date', 'close_price', 'training_samples',
            'rf_prediction', 'rf_confidence', 
            'xgb_prediction', 'xgb_confidence',
            'ensemble_prediction', 'ensemble_confidence'
        ]
        
        # Write headers
        with open(self.detailed_results_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(detailed_headers)
        
        with open(self.summary_results_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(summary_headers)
    
    def save_step_result(self, result, model_artifacts, execution_time=None, error_message=None):
        """Save results for a single step immediately to CSV files"""
        
        # Convert numpy types to Python native types
        def convert_value(val):
            if hasattr(val, 'item'):
                return val.item()
            elif isinstance(val, (list, dict)):
                return str(val)
            return val
        
        # Prepare detailed result row
        detailed_row = [
            result['step'],
            result['date'].strftime('%Y-%m-%d') if hasattr(result['date'], 'strftime') else str(result['date']),
            convert_value(result['close_price']),
            convert_value(result.get('model_training_samples', 0))
        ]
        
        # Add predictions and probabilities
        predictions = result.get('predictions', {})
        probabilities = result.get('probabilities', {})
        
        # RF predictions
        rf_pred = predictions.get('rf', -1)
        rf_proba = probabilities.get('rf', [0, 0, 0])
        detailed_row.extend([
            convert_value(rf_pred),
            convert_value(max(rf_proba) if len(rf_proba) > 0 else 0),
            convert_value(rf_proba[0] if len(rf_proba) > 0 else 0),
            convert_value(rf_proba[1] if len(rf_proba) > 1 else 0),
            convert_value(rf_proba[2] if len(rf_proba) > 2 else 0)
        ])
        
        # XGB predictions
        xgb_pred = predictions.get('xgb', -1)
        xgb_proba = probabilities.get('xgb', [0, 0, 0])
        detailed_row.extend([
            convert_value(xgb_pred),
            convert_value(max(xgb_proba) if len(xgb_proba) > 0 else 0),
            convert_value(xgb_proba[0] if len(xgb_proba) > 0 else 0),
            convert_value(xgb_proba[1] if len(xgb_proba) > 1 else 0),
            convert_value(xgb_proba[2] if len(xgb_proba) > 2 else 0)
        ])
        
        # Ensemble prediction
        ensemble_pred = predictions.get('ensemble', -1)
        ensemble_confidence = 0
        if 'ensemble' in probabilities:
            ensemble_confidence = max(probabilities['ensemble'])
        detailed_row.extend([
            convert_value(ensemble_pred),
            convert_value(ensemble_confidence)
        ])
        
        # Feature selection details
        training_details = model_artifacts.get('training_details', {})
        detailed_row.extend([
            training_details.get('rf_selected_features_count', 0),
            str(training_details.get('rf_selected_features', [])),
            training_details.get('xgb_selected_features_count', 0),
            str(training_details.get('xgb_selected_features', []))
        ])
        
        # GA parameters
        ama_params = model_artifacts.get('ama_params', [])
        fdi_params = model_artifacts.get('fdi_params', [])
        detailed_row.extend([
            convert_value(ama_params[0] if len(ama_params) > 0 else 0),  # alpha
            convert_value(ama_params[1] if len(ama_params) > 1 else 0),  # fast_sc
            convert_value(ama_params[2] if len(ama_params) > 2 else 0),  # slow_sc
            convert_value(ama_params[3] if len(ama_params) > 3 else 0),  # period
            convert_value(fdi_params[0] if len(fdi_params) > 0 else 0),  # period
            convert_value(fdi_params[1] if len(fdi_params) > 1 else 0),  # smoothing
            convert_value(fdi_params[2] if len(fdi_params) > 2 else 0)   # noise_factor
        ])
        
        # Hyperparameter tuning results
        detailed_row.extend([
            str(training_details.get('rf_best_params', {})),
            str(training_details.get('xgb_best_params', {}))
        ])
        
        # GA fitness scores and CV scores
        detailed_row.extend([
            convert_value(training_details.get('ama_fitness', 0)),
            convert_value(training_details.get('fdi_fitness', 0)),
            convert_value(training_details.get('rf_cv_score', 0)),
            convert_value(training_details.get('xgb_cv_score', 0))
        ])
        
        # Execution details
        detailed_row.extend([
            convert_value(execution_time or 0),
            str(error_message or "")
        ])
        
        # Prepare summary row
        summary_row = [
            result['step'],
            result['date'].strftime('%Y-%m-%d') if hasattr(result['date'], 'strftime') else str(result['date']),
            convert_value(result['close_price']),
            convert_value(result.get('model_training_samples', 0)),
            convert_value(rf_pred),
            convert_value(max(rf_proba) if len(rf_proba) > 0 else 0),
            convert_value(xgb_pred),
            convert_value(max(xgb_proba) if len(xgb_proba) > 0 else 0),
            convert_value(ensemble_pred),
            convert_value(ensemble_confidence)
        ]
        
        # Write to files
        try:
            with open(self.detailed_results_file, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(detailed_row)
            
            with open(self.summary_results_file, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(summary_row)
                
            print(f"   Results saved for step {result['step']}")
            
            # Send detailed results via Telegram
            self.telegram.send_detailed_results(result, model_artifacts, execution_time)
            
        except Exception as e:
            print(f"   Error saving results: {e}")
    
    def load_and_split_data(self):
        """Load data and split into training and testing sets"""
        print("Loading and splitting data...")
        
        # Load data
        data = pd.read_csv(DATASET_PATH)
        data.columns = ['Datetime', 'Open', 'High', 'Low', 'Close', 'Volume']
        data['Datetime'] = pd.to_datetime(data['Datetime'])
        data = data.set_index('Datetime')
        
        # Split data
        total_rows = len(data)
        training_rows = total_rows - self.testing_period
        
        training_data = data.iloc[:training_rows].copy()
        testing_data = data.iloc[training_rows:].copy()
        
        print(f"   Total rows: {total_rows}")
        print(f"   Training rows: {len(training_data)}")
        print(f"   Testing rows: {len(testing_data)}")
        
        return training_data, testing_data
    
    def run_backtesting(self):
        """Run the complete backtesting process"""
        print("Starting Backtesting Process")
        print("=" * 60)
        
        # Load and split data
        training_data, testing_data = self.load_and_split_data()
        
        # Convert testing data back to dataframe format for iteration
        testing_df = testing_data.reset_index()
        
        # Send backtesting start notification
        dataset_name = os.path.basename(DATASET_PATH).replace('.csv', '')
        self.telegram.send_backtesting_start(len(testing_df), self.testing_period, dataset_name)
        
        # Load existing model 000 instead of training
        print(f"\nLoading existing model 000...")
        model_file = os.path.join(BACKTESTING_MODEL_DIR, 'model_step_000.pkl')
        try:
            with open(model_file, 'rb') as f:
                initial_model = pickle.load(f)
            print(f"   Model 000 loaded successfully from {model_file}")
        except Exception as e:
            print(f"   Failed to load model 000: {e}")
            print(f"   Training new initial model as fallback...")
            initial_model = self.trainer.train_models(training_data, step_num=0)
        
        # Initialize cumulative training data
        cumulative_training = training_data.copy()
        
        # Iterate through testing period
        for i in range(len(testing_df)):
            step_num = i + 1
            current_date = testing_df.iloc[i]['Datetime']
            
            print(f"\nStep {step_num}/{len(testing_df)}: {current_date.strftime('%Y-%m-%d')}")
            
            # Get current test row
            current_test_row = testing_df.iloc[i:i+1].copy()
            
            # Load model for prediction
            if i == 0:
                model_artifacts = initial_model
            else:
                # Load the most recent model
                model_file = os.path.join(BACKTESTING_MODEL_DIR, f'model_step_{i:03d}.pkl')
                with open(model_file, 'rb') as f:
                    model_artifacts = pickle.load(f)
            
            # Make prediction
            predictor = BacktestingPredictor(model_artifacts)
            
            # Get historical data (last 100 rows)
            historical_data = cumulative_training.tail(100).reset_index()
            
            # Make prediction
            start_time = time.time()
            try:
                print(f"   Preparing features for prediction...")
                features_df = predictor.prepare_features(historical_data, current_test_row)
                print(f"   Features prepared successfully, shape: {features_df.shape}")
                
                print(f"   Making predictions...")
                predictions, probabilities = predictor.make_predictions(features_df)
                print(f"   Predictions completed successfully")
                
                # Calculate actual result (for later evaluation)
                current_close = current_test_row['Close'].iloc[0]
                
                # Store results
                result = {
                    'step': step_num,
                    'date': current_date,
                    'close_price': current_close,
                    'predictions': predictions,
                    'probabilities': probabilities,
                    'model_training_samples': model_artifacts.get('training_samples', 0)
                }
                
                execution_time = time.time() - start_time
                
                # Save results immediately to file
                self.save_step_result(result, model_artifacts, execution_time)
                
                # Print prediction results with clear labels
                print("   Predictions:")
                for model_name, pred in predictions.items():
                    proba = probabilities[model_name]
                    confidence = max(proba)
                    label = PREDICTION_LABELS[pred]
                    print(f"      {model_name.upper()}: {pred} -> {label} ({confidence:.1%})")
                
            except Exception as e:
                execution_time = time.time() - start_time
                print(f"   Prediction failed: {e}")
                print(f"   Error details: {type(e).__name__}")
                import traceback
                print(f"   Traceback: {traceback.format_exc()}")
                
                result = {
                    'step': step_num,
                    'date': current_date,
                    'close_price': current_test_row['Close'].iloc[0],
                    'predictions': {},
                    'probabilities': {},
                    'model_training_samples': model_artifacts.get('training_samples', 0)
                }
                
                # Save error result immediately to file
                self.save_step_result(result, model_artifacts, execution_time, str(e))
            
            # Add current row to cumulative training data for next iteration
            current_row_indexed = current_test_row.set_index('Datetime')
            cumulative_training = pd.concat([cumulative_training, current_row_indexed])
            
            # Retrain model with updated data (if not the last step)
            if i < len(testing_df) - 1:
                print(f"   Retraining model with {len(cumulative_training)} samples...")
                self.trainer.train_models(cumulative_training, step_num=step_num)
        
        # Send completion notification with file details
        self.telegram.send_final_results_summary(
            self.detailed_results_file, 
            self.summary_results_file, 
            len(testing_df)
        )
        
        print(f"\nBacktesting completed!")
        print(f"   Detailed results: {self.detailed_results_file}")
        print(f"   Summary results: {self.summary_results_file}")
        print(f"   Total predictions: {len(testing_df)}")
        print(f"   Detailed results sent via Telegram!")


def main():
    """Main function to run backtesting"""
    try:
        print("Starting ML Model Backtesting")
        print("=" * 60)
        
        # Display dataset information
        dataset_info = get_data_info(DATASET_PATH)
        
        # Display time period configuration
        configure_time_period()
        
        # Validate configuration
        if USE_LIMITED_TIME_PERIOD and TIME_PERIOD_MONTHS:
            estimated_rows = TIME_PERIOD_MONTHS * 30  # Rough estimate
            print(f"\nEstimated training data: ~{estimated_rows} days")
            
        if USE_CUSTOM_DATE_RANGE:
            start_dt = pd.to_datetime(CUSTOM_START_DATE)
            end_dt = pd.to_datetime(CUSTOM_END_DATE)
            custom_days = (end_dt - start_dt).days
            print(f"\nCustom date range: {custom_days} days")
        
        print(f"\nBacktesting Configuration:")
        print(f"  Testing Period: {TESTING_PERIOD} days")
        print(f"  Results Directory: {RESULTS_DIR}")
        print(f"  Model Directory: {BACKTESTING_MODEL_DIR}")
        
        # Automatically start backtesting (removed interactive prompt for automation)
        print("\nStarting backtesting automatically...")
        print("   Set USE_LIMITED_TIME_PERIOD = False if you want to use all data")
        
        # Initialize and run backtesting
        backtester = BacktestingRunner(testing_period=TESTING_PERIOD)
        backtester.run_backtesting()
        
        print("\nBacktesting completed successfully!")
        
    except KeyboardInterrupt:
        print("\nBacktesting cancelled by user")
    except Exception as e:
        print(f"\nBacktesting failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
