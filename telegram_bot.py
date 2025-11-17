"""
Telegram Bot for EUR/USD Price Direction Prediction Demonstration

This bot responds to:
- /last_move: Uses the last row from historical dataset for prediction
- /next_move: Fetches latest data and makes prediction

Usage:
    python telegram_bot.py
"""

import os
import requests
import pandas as pd
import numpy as np
import pickle
import json
import time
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
from MH_Feature_Engineering import calculate_ama_with_params, calculate_fdi_with_params, engineer_adaptive_moving_average, engineer_fractal_dimension_indicator
from MH_Feature_Selection import GeneticAlgorithm
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# Configuration
POLYGON_API_KEY = os.getenv("POLYGON_API_KEY", "ySVTqEYU5OoF_j9Ic5mufeVhvvMFyhLt")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")  # For testing, but bot will respond to any chat
TICKER = "C:EURUSD"
DATASET_PATH = "raw_data/BRENTCMDUSD_H1.csv"  # Using available data file
MODEL_DIR = "model"
VOLUME_TYPE_TICKER = True

# Prediction labels
PREDICTION_LABELS = {
    0: "SELL 📉",
    1: "BUY 📈",
    2: "HOLD ↔️"
}

class TelegramBot:
    """Telegram Bot for handling messages"""

    def __init__(self, token):
        self.token = token
        self.base_url = f"https://api.telegram.org/bot{token}"
        self.last_update_id = 0

    def get_updates(self):
        """Get updates from Telegram"""
        url = f"{self.base_url}/getUpdates"
        params = {'offset': self.last_update_id + 1, 'timeout': 30}
        try:
            response = requests.get(url, params=params)
            response.raise_for_status()
            data = response.json()
            if data['ok'] and data['result']:
                self.last_update_id = data['result'][-1]['update_id']
                return data['result']
        except Exception as e:
            print(f"Error getting updates: {e}")
        return []

    def send_message(self, chat_id, text, parse_mode='HTML'):
        """Send message to Telegram"""
        url = f"{self.base_url}/sendMessage"
        payload = {
            'chat_id': chat_id,
            'text': text,
            'parse_mode': parse_mode
        }
        try:
            response = requests.post(url, json=payload)
            response.raise_for_status()
            return True
        except Exception as e:
            print(f"Error sending message: {e}")
            return False

class PredictionEngine:
    """Engine for making predictions"""

    def __init__(self, telegram_bot=None):
        self.telegram_bot = telegram_bot
        self.models = {}
        self.scalers = {}
        self.selected_features = {}
        self.load_optimized_parameters()
        self.load_models()

    def load_optimized_parameters(self):
        """Load the pre-optimized AMA and FDI parameters"""
        try:
            # Load AMA parameters
            with open(os.path.join(MODEL_DIR, 'ama_optimized_params.json'), 'r') as f:
                ama_data = json.load(f)
                self.ama_params = ama_data['best_params']

            # Load FDI parameters
            with open(os.path.join(MODEL_DIR, 'fdi_optimized_params.json'), 'r') as f:
                fdi_data = json.load(f)
                self.fdi_params = fdi_data['best_params']

            print("Optimized parameters loaded")

        except Exception as e:
            print(f"⚠️  Warning: Could not load optimized parameters: {e}")
            self.ama_params = [0.5, 10, 2, 30]
            self.fdi_params = [20, 1.0, 1.0]

    def load_models(self):
        """Load the trained models, scalers, and selected features"""
        try:
            # Load Random Forest model and components
            with open(os.path.join(MODEL_DIR, 'rf_enhanced_tuned.pkl'), 'rb') as f:
                self.models['rf'] = pickle.load(f)

            with open(os.path.join(MODEL_DIR, 'scaler_rf_enhanced.pkl'), 'rb') as f:
                self.scalers['rf'] = pickle.load(f)

            with open(os.path.join(MODEL_DIR, 'selected_features_rf.pkl'), 'rb') as f:
                rf_selection_result = pickle.load(f)
                self.selected_features['rf'] = list(rf_selection_result[2]) + ['AMA_GA_Optimized', 'FDI_GA_Optimized']

            # Load XGBoost model and components
            with open(os.path.join(MODEL_DIR, 'xgb_enhanced_tuned.pkl'), 'rb') as f:
                self.models['xgb'] = pickle.load(f)

            with open(os.path.join(MODEL_DIR, 'scaler_xgb_enhanced.pkl'), 'rb') as f:
                self.scalers['xgb'] = pickle.load(f)

            with open(os.path.join(MODEL_DIR, 'selected_features_xgb.pkl'), 'rb') as f:
                xgb_selection_result = pickle.load(f)
                self.selected_features['xgb'] = list(xgb_selection_result[2]) + ['AMA_GA_Optimized', 'FDI_GA_Optimized']

            print("✅ All models loaded successfully!")

        except Exception as e:
            print(f"❌ Error loading models: {e}")
            raise

    def load_historical_data(self, num_rows=100):
        """Load the last N rows from the historical CSV file"""
        try:
            historical_data = pd.read_csv(DATASET_PATH)
            historical_data.columns = ['Datetime', 'Open', 'High', 'Low', 'Close', 'Volume']
            historical_data['Datetime'] = pd.to_datetime(historical_data['Datetime'])
            last_rows = historical_data.tail(num_rows).copy()
            return last_rows
        except Exception as e:
            print(f"❌ Error loading historical data: {e}")
            raise

    def fetch_latest_data(self):
        """Fetch the latest daily bar from Polygon API"""
        url = f"https://api.polygon.io/v2/aggs/ticker/{TICKER}/prev"
        params = {
            'adjusted': 'true',
            'apiKey': POLYGON_API_KEY
        }

        try:
            response = requests.get(url, params=params)
            response.raise_for_status()

            data = response.json()

            if data['status'] != 'OK' or not data.get('results'):
                raise ValueError(f"API returned status: {data.get('status', 'Unknown')}")

            result = data['results'][0]
            timestamp = pd.to_datetime(result['t'], unit='ms')

            latest_data = pd.DataFrame({
                'Datetime': [timestamp],
                'Open': [result['o']],
                'High': [result['h']],
                'Low': [result['l']],
                'Close': [result['c']],
                'Volume': [result['n']]
            })

            return latest_data

        except Exception as e:
            print(f"❌ Error fetching data: {e}")
            raise

    def prepare_features(self, data):
        """Prepare features from data"""
        try:
            data = data.set_index('Datetime')
            feature_df = compute_baseline_features(data, volume_type_ticker=VOLUME_TYPE_TICKER)

            # Add engineered features
            engineering_data = data[['Open', 'High', 'Low', 'Close', 'Volume']].copy()

            try:
                ama_feature = calculate_ama_with_params(engineering_data, self.ama_params)
                fdi_feature = calculate_fdi_with_params(engineering_data, self.fdi_params)

                if len(ama_feature) == len(feature_df):
                    feature_df['AMA_GA_Optimized'] = ama_feature
                else:
                    feature_df['AMA_GA_Optimized'] = ama_feature[-len(feature_df):].values

                if len(fdi_feature) == len(feature_df):
                    feature_df['FDI_GA_Optimized'] = fdi_feature
                else:
                    feature_df['FDI_GA_Optimized'] = fdi_feature[-len(feature_df):].values

            except Exception as e:
                print(f"⚠️  Warning: Could not create engineered features: {e}")
                feature_df['AMA_GA_Optimized'] = 0.0
                feature_df['FDI_GA_Optimized'] = 0.0

            latest_features = feature_df.iloc[-1:].copy()

            if latest_features.isnull().any().any():
                latest_features = latest_features.fillna(method='ffill').fillna(0)

            return latest_features, data.iloc[-1:]

        except Exception as e:
            print(f"❌ Error preparing features: {e}")
            raise

    def make_predictions(self, features_df):
        """Make predictions using both models"""
        predictions = {}
        probabilities = {}

        try:
            for model_name in ['rf', 'xgb']:
                selected_cols = self.selected_features[model_name]

                missing_features = set(selected_cols) - set(features_df.columns)
                if missing_features:
                    print(f"⚠️  Warning: Missing features for {model_name}: {missing_features}")
                    continue

                model_features = features_df[selected_cols].copy()
                model_features_scaled = self.scalers[model_name].transform(model_features)

                prediction = self.models[model_name].predict(model_features_scaled)[0]
                prediction_proba = self.models[model_name].predict_proba(model_features_scaled)[0]

                predictions[model_name] = prediction
                probabilities[model_name] = prediction_proba

            # Ensemble
            if len(predictions) == 2:
                rf_proba = probabilities['rf']
                xgb_proba = probabilities['xgb']
                ensemble_proba = (rf_proba + xgb_proba) / 2
                ensemble_pred = np.argmax(ensemble_proba)
                predictions['ensemble'] = ensemble_pred
                probabilities['ensemble'] = ensemble_proba

            return predictions, probabilities

        except Exception as e:
            print(f"❌ Error making predictions: {e}")
            raise

    def train_enhanced_model(self, chat_id=None):
        """Train the enhanced model using all but the last row of the dataset"""
        try:
            # Send start message
            if self.telegram_bot and chat_id:
                self.telegram_bot.send_message(chat_id, "🚀 <b>Starting Enhanced Model Training</b>\n\n📊 <b>Dataset:</b> BRENTCMDUSD_H1.csv\n🎯 <b>Training on:</b> All data except last row\n⏱️ <b>Status:</b> Loading data...")

            print("🚀 Starting enhanced model training...")

            # Load full dataset
            data = pd.read_csv(DATASET_PATH)
            data.columns = ['Datetime', 'Open', 'High', 'Low', 'Close', 'Volume']
            data['Datetime'] = pd.to_datetime(data['Datetime'])
            data = data.set_index('Datetime')

            # Filter to last 6 months plus 100 rows for lookback periods
            end_date = data.index.max()
            start_date_6months = end_date - pd.DateOffset(months=6)
            start_date_with_buffer = start_date_6months - pd.DateOffset(days=100)  # Extra buffer for lookback calculations
            
            # Filter data
            filtered_data = data.loc[start_date_with_buffer:end_date].copy()
            
            # Use all but the last row for training
            training_data = filtered_data.iloc[:-1].copy()
            last_row = filtered_data.iloc[-1:].copy()

            print(f"📊 Training on last 6 months + buffer: {len(training_data)} rows")
            print(f"   Date range: {training_data.index.min()} to {training_data.index.max()}")

            if self.telegram_bot and chat_id:
                date_range_str = f"{training_data.index.min().strftime('%Y-%m-%d')} to {training_data.index.max().strftime('%Y-%m-%d')}"
                self.telegram_bot.send_message(chat_id, f"📊 <b>Data Filtered</b>\n🔢 Training samples: {len(training_data):,}\n📅 Date range: {date_range_str}\n🔢 Test samples: {len(last_row)}\n⏱️ <b>Status:</b> Computing features...")

            # Compute baseline features
            feature_df = compute_baseline_features(training_data, volume_type_ticker=VOLUME_TYPE_TICKER)

            # Create target variable
            feature_df = compute_target_rule(
                feature_df,
                lookback=20,
                prediction_horizon=5,
                multiplier=1
            )

            # Remove NaN values
            feature_df = feature_df.dropna()

            print(f"🔧 Features computed: {len(feature_df)} samples, {len([col for col in feature_df.columns if col != 'Target'])} features")

            if self.telegram_bot and chat_id:
                self.telegram_bot.send_message(chat_id, f"🔧 <b>Features Computed</b>\n🔢 Final samples: {len(feature_df):,}\n🔢 Features: {len([col for col in feature_df.columns if col != 'Target'])}\n⏱️ <b>Status:</b> Running feature selection...")

            # Prepare data for feature selection
            feature_names = [col for col in feature_df.columns if col != 'Target']
            X = feature_df[feature_names].copy()
            y = feature_df['Target'].copy()

            # Scale features
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            X_scaled = pd.DataFrame(X_scaled, columns=feature_names, index=X.index)

            # Feature selection
            ga_params = {
                'pop_size': 50,
                'elite_size': 5,
                'max_generations': 15,
                'min_features': 15,
                'max_features': 50,
                'cv_folds': 3,
                'diversity_threshold': 0,
                'calm_before_storm': 5,
                'debug': False
            }

            # Feature selection for Random Forest
            ga_rf = GeneticAlgorithm(
                X_scaled, y, feature_names,
                model_type='random_forest',
                **ga_params
            )
            selected_features_rf = ga_rf.run(verbose=False)

            # Feature selection for XGBoost
            ga_xgb = GeneticAlgorithm(
                X_scaled, y, feature_names,
                model_type='xgboost',
                **ga_params
            )
            selected_features_xgb = ga_xgb.run(verbose=False)

            print("🔍 Feature selection completed")

            if self.telegram_bot and chat_id:
                self.telegram_bot.send_message(chat_id, f"🔍 <b>Feature Selection Complete</b>\n🌲 RF Features: {len(selected_features_rf[2])}\n🚀 XGB Features: {len(selected_features_xgb[2])}\n⏱️ <b>Status:</b> Engineering advanced features...")

            # Feature engineering
            engineering_data = training_data[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
            engineering_target = feature_df['Target'].copy()

            # Engineer AMA feature
            ama_feature, ama_details = engineer_adaptive_moving_average(
                engineering_data, engineering_target,
                pop_size=30, max_generations=20, cv_folds=3, random_state=42
            )

            # Engineer FDI feature
            fdi_feature, fdi_details = engineer_fractal_dimension_indicator(
                engineering_data, engineering_target,
                pop_size=30, max_generations=20, cv_folds=3, random_state=42
            )

            # Add engineered features
            feature_df_enhanced = feature_df.copy()
            feature_df_enhanced['AMA_GA_Optimized'] = ama_feature
            feature_df_enhanced['FDI_GA_Optimized'] = fdi_feature
            feature_df_enhanced = feature_df_enhanced.dropna()

            print("🔬 Advanced features engineered")

            if self.telegram_bot and chat_id:
                self.telegram_bot.send_message(chat_id, f"🔬 <b>Advanced Features Engineered</b>\n📈 AMA Fitness: {ama_details.get('fitness', 0):.3f}\n📊 FDI Fitness: {fdi_details.get('fitness', 0):.3f}\n⏱️ <b>Status:</b> Training models...")

            # Prepare enhanced feature sets
            enhanced_features_rf = list(selected_features_rf[2]) + ['AMA_GA_Optimized', 'FDI_GA_Optimized']
            enhanced_features_xgb = list(selected_features_xgb[2]) + ['AMA_GA_Optimized', 'FDI_GA_Optimized']

            # Prepare data for model training
            models_data = {}
            for model_name, features in [('rf', enhanced_features_rf), ('xgb', enhanced_features_xgb)]:
                X_model = feature_df_enhanced[features].copy()
                y_model = feature_df_enhanced['Target'].copy()

                # Scale features
                scaler_model = StandardScaler()
                X_model_scaled = scaler_model.fit_transform(X_model)
                X_model_scaled = pd.DataFrame(X_model_scaled, columns=features, index=X_model.index)

                models_data[model_name] = {
                    'X': X_model_scaled,
                    'y': y_model,
                    'scaler': scaler_model,
                    'features': features
                }

            # Hyperparameter grids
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
            rf_grid = GridSearchCV(
                RandomForestClassifier(random_state=42, n_jobs=-1),
                rf_param_grid,
                cv=3,
                scoring='accuracy',
                n_jobs=-1,
                verbose=0
            )
            rf_grid.fit(models_data['rf']['X'], models_data['rf']['y'])
            trained_models['rf'] = rf_grid.best_estimator_

            # Train XGBoost
            xgb_grid = GridSearchCV(
                XGBClassifier(random_state=42, eval_metric='logloss'),
                xgb_param_grid,
                cv=3,
                scoring='accuracy',
                n_jobs=-1,
                verbose=0
            )
            xgb_grid.fit(models_data['xgb']['X'], models_data['xgb']['y'])
            trained_models['xgb'] = xgb_grid.best_estimator_

            print("✅ Models trained successfully")

            if self.telegram_bot and chat_id:
                self.telegram_bot.send_message(chat_id, f"✅ <b>Models Trained</b>\n🌲 RF CV Score: {rf_grid.best_score_:.3f}\n🚀 XGB CV Score: {xgb_grid.best_score_:.3f}\n⏱️ <b>Status:</b> Saving models...")

            # Save models and components
            os.makedirs(MODEL_DIR, exist_ok=True)

            # Save models
            with open(os.path.join(MODEL_DIR, 'rf_enhanced_tuned.pkl'), 'wb') as f:
                pickle.dump(trained_models['rf'], f)

            with open(os.path.join(MODEL_DIR, 'xgb_enhanced_tuned.pkl'), 'wb') as f:
                pickle.dump(trained_models['xgb'], f)

            # Save scalers
            with open(os.path.join(MODEL_DIR, 'scaler_rf_enhanced.pkl'), 'wb') as f:
                pickle.dump(models_data['rf']['scaler'], f)

            with open(os.path.join(MODEL_DIR, 'scaler_xgb_enhanced.pkl'), 'wb') as f:
                pickle.dump(models_data['xgb']['scaler'], f)

            # Save selected features
            with open(os.path.join(MODEL_DIR, 'selected_features_rf.pkl'), 'wb') as f:
                pickle.dump(selected_features_rf, f)

            with open(os.path.join(MODEL_DIR, 'selected_features_xgb.pkl'), 'wb') as f:
                pickle.dump(selected_features_xgb, f)

            # Save optimized parameters
            ama_params = {
                'best_params': ama_details['best_parameters'],
                'fitness': ama_details.get('fitness', 0)
            }
            with open(os.path.join(MODEL_DIR, 'ama_optimized_params.json'), 'w') as f:
                json.dump(ama_params, f)

            fdi_params = {
                'best_params': fdi_details['best_parameters'],
                'fitness': fdi_details.get('fitness', 0)
            }
            with open(os.path.join(MODEL_DIR, 'fdi_optimized_params.json'), 'w') as f:
                json.dump(fdi_params, f)

            print("💾 Models saved successfully")

            # Reload models in the engine
            self.load_optimized_parameters()
            self.load_models()

            if self.telegram_bot and chat_id:
                self.telegram_bot.send_message(chat_id, f"💾 <b>Training Complete!</b>\n\n✅ <b>Enhanced Model Updated</b>\n📊 Dataset: BRENTCMDUSD_H1.csv\n🔢 Training Samples: {len(feature_df_enhanced):,}\n🌲 RF Features: {len(enhanced_features_rf)}\n🚀 XGB Features: {len(enhanced_features_xgb)}\n\n🎯 <b>Ready for predictions!</b>\n⚡ Powered by Metaheuristic ML")

            return True

        except Exception as e:
            error_msg = f"❌ Training failed: {str(e)}"
            print(error_msg)
            if self.telegram_bot and chat_id:
                self.telegram_bot.send_message(chat_id, error_msg)
            raise

    def predict_last_move(self):
        """Predict using the last row from historical data"""
        try:
            # Load last 101 rows for context
            historical_data = self.load_historical_data(num_rows=101)
            features_df, data_row = self.prepare_features(historical_data)
            predictions, probabilities = self.make_predictions(features_df)
            return predictions, probabilities, data_row
        except Exception as e:
            raise

    def predict_next_move(self):
        """Predict using latest fetched data"""
        try:
            # Load historical data
            historical_data = self.load_historical_data(num_rows=100)
            # Fetch latest data
            latest_data = self.fetch_latest_data()
            # Combine
            combined_data = pd.concat([historical_data, latest_data], ignore_index=True)
            features_df, data_row = self.prepare_features(combined_data)
            predictions, probabilities = self.make_predictions(features_df)
            return predictions, probabilities, data_row
        except Exception as e:
            raise

def format_prediction_message(predictions, probabilities, data_row, command):
    """Format the prediction results for Telegram"""
    row = data_row.iloc[0]

    message = f"""🤖 <b>EUR/USD AI Prediction</b>

📊 <b>Dataset:</b> BRENTCMDUSD_H1.csv
📅 <b>Date:</b> {row.name.strftime('%Y-%m-%d %H:%M:%S') if hasattr(row.name, 'strftime') else str(row.name)}
💰 <b>OHLCV:</b> O:{row['Open']:.5f} H:{row['High']:.5f} L:{row['Low']:.5f} C:{row['Close']:.5f} V:{row['Volume']}

🎯 <b>Command:</b> {command}

📊 <b>MODEL PREDICTIONS:</b>"""

    for model_name, pred in predictions.items():
        if model_name == 'ensemble':
            continue

        proba = probabilities[model_name]
        confidence = max(proba) * 100
        label = PREDICTION_LABELS[pred]

        message += f"\n🔸 <b>{model_name.upper()}:</b> {label} ({confidence:.1f}%)"

    if 'ensemble' in predictions:
        proba = probabilities['ensemble']
        confidence = max(proba) * 100
        label = PREDICTION_LABELS[predictions['ensemble']]

        message += f"\n\n🏆 <b>ENSEMBLE:</b> {label} ({confidence:.1f}%)"
        message += f"\n📊 Sell: {proba[0]*100:.1f}% | Buy: {proba[1]*100:.1f}% | Hold: {proba[2]*100:.1f}%"

    message += f"\n\n⚡ Powered by Metaheuristic ML"

    return message

def main():
    """Main function to run the Telegram bot"""
    if not TELEGRAM_BOT_TOKEN:
        print("❌ TELEGRAM_BOT_TOKEN not set in environment variables")
        return

    bot = TelegramBot(TELEGRAM_BOT_TOKEN)
    engine = PredictionEngine(telegram_bot=bot)

    print("🤖 Telegram Bot started! Listening for messages...")
    print("Available commands: /last_move, /next_move, /train_model")

    while True:
        try:
            updates = bot.get_updates()

            for update in updates:
                if 'message' in update and 'text' in update['message']:
                    chat_id = update['message']['chat']['id']
                    text = update['message']['text'].strip()

                    print(f"📩 Received: {text} from chat {chat_id}")

                    if text == '/last_move':
                        try:
                            predictions, probabilities, data_row = engine.predict_last_move()
                            message = format_prediction_message(predictions, probabilities, data_row, '/last_move')
                            bot.send_message(chat_id, message)
                        except Exception as e:
                            bot.send_message(chat_id, f"❌ Error processing /last_move: {str(e)}")

                    elif text == '/next_move':
                        try:
                            predictions, probabilities, data_row = engine.predict_next_move()
                            message = format_prediction_message(predictions, probabilities, data_row, '/next_move')
                            bot.send_message(chat_id, message)
                        except Exception as e:
                            bot.send_message(chat_id, f"❌ Error processing /next_move: {str(e)}")

                    elif text == '/train_model':
                        try:
                            bot.send_message(chat_id, "🔄 <b>Training request received</b>\n⏱️ Starting enhanced model training...\n⚠️ This may take several minutes!")
                            engine.train_enhanced_model(chat_id=chat_id)
                        except Exception as e:
                            bot.send_message(chat_id, f"❌ Training failed: {str(e)}")

                    else:
                        bot.send_message(chat_id, "🤖 Available commands:\n/last_move - Predict using last historical data\n/next_move - Predict using latest data\n/train_model - Train enhanced model on all data except last row")

        except Exception as e:
            print(f"❌ Error in main loop: {e}")
            time.sleep(5)

if __name__ == "__main__":
    main()