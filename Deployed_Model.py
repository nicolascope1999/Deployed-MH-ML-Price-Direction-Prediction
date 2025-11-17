"""
Deployed Model Script for Real-time EUR/USD Price Direction Prediction

This script:
1. Fetches the latest daily bar from Polygon API
2. Combines it with the last 100 rows from historical data
3. Calculates baseline features using the feature engineering module
4. Makes predictions using the trained Random Forest and XGBoost models
5. Outputs the prediction results

Usage:
    python Deployed_Model.py
"""

import os
import requests
import pandas as pd
import numpy as np
import pickle
import json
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
from MH_Feature_Engineering import calculate_ama_with_params, calculate_fdi_with_params

# Configuration
POLYGON_API_KEY = os.getenv("POLYGON_API_KEY", "ySVTqEYU5OoF_j9Ic5mufeVhvvMFyhLt")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
TICKER = "C:EURUSD"
DATASET_PATH = "raw_data/EURUSD_D1.csv"
MODEL_DIR = "model"
VOLUME_TYPE_TICKER = True

# Prediction labels
PREDICTION_LABELS = {
    0: "DOWN ⬇️",
    1: "UP ⬆️", 
    2: "SIDEWAYS ↔️"
}

class TelegramNotifier:
    """Class to handle Telegram notifications"""
    
    def __init__(self, bot_token=None, chat_id=None):
        self.bot_token = bot_token or TELEGRAM_BOT_TOKEN
        self.chat_id = chat_id or TELEGRAM_CHAT_ID
        self.enabled = bool(self.bot_token and self.chat_id)
        
        if not self.enabled:
            print("⚠️  Telegram notifications disabled: Missing bot token or chat ID")
    
    def send_message(self, message, parse_mode='HTML'):
        """Send a message to Telegram"""
        if not self.enabled:
            print("📱 Telegram disabled - would have sent:", message[:100] + "...")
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
            
            print("📱 Telegram message sent successfully!")
            return True
            
        except Exception as e:
            print(f"📱 Failed to send Telegram message: {e}")
            return False
    
    def format_prediction_message(self, predictions, probabilities, latest_data):
        """Format the prediction results for Telegram"""
        latest_close = latest_data['Close'].iloc[0]
        latest_date = latest_data['Datetime'].iloc[0]
        
        # Create emoji based on ensemble prediction
        ensemble_pred = predictions.get('ensemble', predictions.get('rf', 0))
        if ensemble_pred == 1:
            trend_emoji = "📈"
        elif ensemble_pred == 0:
            trend_emoji = "📉"
        else:
            trend_emoji = "↔️"
        
        message = f"""🤖 <b>EUR/USD AI Prediction</b> {trend_emoji}

📅 <b>Date:</b> {latest_date.strftime('%Y-%m-%d')}
💰 <b>Current Price:</b> {latest_close:.5f}
🎯 <b>Prediction Horizon:</b> Next 5 days

📊 <b>MODEL PREDICTIONS:</b>"""
        
        # Add individual model predictions
        for model_name, pred in predictions.items():
            if model_name == 'ensemble':
                continue
                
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
        
        message += f"\n\n⚡ Powered by Metaheuristic ML"
        
        return message

class ModelDeployment:
    def __init__(self):
        """Initialize the deployment class and load trained models"""
        self.models = {}
        self.scalers = {}
        self.selected_features = {}
        self.telegram = TelegramNotifier()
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
            
            print(f"✅ Optimized parameters loaded:")
            print(f"   - AMA params: {self.ama_params}")
            print(f"   - FDI params: {self.fdi_params}")
            
        except Exception as e:
            print(f"⚠️  Warning: Could not load optimized parameters: {e}")
            # Use default parameters as fallback
            self.ama_params = [0.5, 10, 2, 30]  # Default AMA parameters
            self.fdi_params = [20, 1.0, 1.0]    # Default FDI parameters
            print("   Using default parameters as fallback")
    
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
                # Extract feature names from the GA result tuple and add engineered features
                self.selected_features['rf'] = list(rf_selection_result[2]) + ['AMA_GA_Optimized', 'FDI_GA_Optimized']
            
            # Load XGBoost model and components  
            with open(os.path.join(MODEL_DIR, 'xgb_enhanced_tuned.pkl'), 'rb') as f:
                self.models['xgb'] = pickle.load(f)
            
            with open(os.path.join(MODEL_DIR, 'scaler_xgb_enhanced.pkl'), 'rb') as f:
                self.scalers['xgb'] = pickle.load(f)
            
            with open(os.path.join(MODEL_DIR, 'selected_features_xgb.pkl'), 'rb') as f:
                xgb_selection_result = pickle.load(f)
                # Extract feature names from the GA result tuple and add engineered features
                self.selected_features['xgb'] = list(xgb_selection_result[2]) + ['AMA_GA_Optimized', 'FDI_GA_Optimized']
            
            print("✅ All models and components loaded successfully!")
            print(f"   - Random Forest: {len(self.selected_features['rf'])} features")
            print(f"   - XGBoost: {len(self.selected_features['xgb'])} features")
            
        except Exception as e:
            print(f"❌ Error loading models: {e}")
            raise
    
    def fetch_latest_data(self):
        """Fetch the latest daily bar from Polygon API"""
        url = f"https://api.polygon.io/v2/aggs/ticker/{TICKER}/prev"
        params = {
            'adjusted': 'true',
            'apiKey': POLYGON_API_KEY
        }
        
        try:
            print("🌐 Fetching latest data from Polygon API...")
            response = requests.get(url, params=params)
            response.raise_for_status()
            
            data = response.json()
            
            if data['status'] != 'OK' or not data.get('results'):
                raise ValueError(f"API returned status: {data.get('status', 'Unknown')}")
            
            result = data['results'][0]
            
            # Convert timestamp to datetime
            timestamp = pd.to_datetime(result['t'], unit='ms')
            
            # Create dataframe with the new data point
            latest_data = pd.DataFrame({
                'Datetime': [timestamp],
                'Open': [result['o']],
                'High': [result['h']],
                'Low': [result['l']],
                'Close': [result['c']],
                'Volume': [result['n']]  # Using number of transactions as volume
            })
            
            print(f"✅ Latest data fetched: {timestamp.strftime('%Y-%m-%d')} | Close: {result['c']}")
            return latest_data
            
        except Exception as e:
            print(f"❌ Error fetching data: {e}")
            raise
    
    def load_historical_data(self, num_rows=100):
        """Load the last N rows from the historical CSV file"""
        try:
            print(f"📊 Loading last {num_rows} rows from historical data...")
            
            # Read the CSV file
            historical_data = pd.read_csv(DATASET_PATH)
            
            # Rename columns to match our format
            historical_data.columns = ['Datetime', 'Open', 'High', 'Low', 'Close', 'Volume']
            
            # Convert datetime and get last N rows
            historical_data['Datetime'] = pd.to_datetime(historical_data['Datetime'])
            last_rows = historical_data.tail(num_rows).copy()
            
            print(f"✅ Historical data loaded: {len(last_rows)} rows")
            print(f"   Date range: {last_rows['Datetime'].min()} to {last_rows['Datetime'].max()}")
            
            return last_rows
            
        except Exception as e:
            print(f"❌ Error loading historical data: {e}")
            raise
    
    def prepare_features(self, historical_data, latest_data):
        """Combine historical and latest data, then compute features"""
        try:
            print("🔧 Preparing features...")
            
            # Combine historical data with the latest data point
            combined_data = pd.concat([historical_data, latest_data], ignore_index=True)
            
            # Set datetime as index
            combined_data = combined_data.set_index('Datetime')
            
            # Compute baseline features
            feature_df = compute_baseline_features(combined_data, volume_type_ticker=VOLUME_TYPE_TICKER)
            
            # Add engineered features (AMA and FDI) using pre-optimized parameters
            print("🧠 Engineering advanced features...")
            
            # Prepare data for feature engineering (need OHLCV only)
            engineering_data = combined_data[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
            
            try:
                # Engineer AMA feature using pre-optimized parameters
                print("   Creating AMA feature with optimized parameters...")
                ama_feature = calculate_ama_with_params(engineering_data, self.ama_params)
                
                # Engineer FDI feature using pre-optimized parameters
                print("   Creating FDI feature with optimized parameters...")
                fdi_feature = calculate_fdi_with_params(engineering_data, self.fdi_params)
                
                # Add engineered features to the feature dataframe
                if len(ama_feature) == len(feature_df):
                    feature_df['AMA_GA_Optimized'] = ama_feature
                else:
                    # If lengths don't match, take the last N values
                    feature_df['AMA_GA_Optimized'] = ama_feature[-len(feature_df):].values
                
                if len(fdi_feature) == len(feature_df):
                    feature_df['FDI_GA_Optimized'] = fdi_feature
                else:
                    # If lengths don't match, take the last N values
                    feature_df['FDI_GA_Optimized'] = fdi_feature[-len(feature_df):].values
                
                print("   ✅ Engineered features added successfully")
                
            except Exception as e:
                print(f"   ⚠️  Warning: Could not create engineered features: {e}")
                # Create dummy features to prevent model errors
                feature_df['AMA_GA_Optimized'] = 0.0
                feature_df['FDI_GA_Optimized'] = 0.0
                print("   Created dummy features to maintain compatibility")
            
            # Get the last row (latest data point with features)
            latest_features = feature_df.iloc[-1:].copy()
            
            # Remove any NaN values - if the latest row has NaNs, we can't make a prediction
            if latest_features.isnull().any().any():
                print("⚠️  Warning: Some features have NaN values. Forward filling...")
                latest_features = latest_features.fillna(method='ffill')
                
                # If still NaN after forward fill, fill with 0
                if latest_features.isnull().any().any():
                    latest_features = latest_features.fillna(0)
                    print("   Filled remaining NaNs with 0")
            
            print(f"✅ Features prepared: {latest_features.shape[1]} total features")
            
            return latest_features
            
        except Exception as e:
            print(f"❌ Error preparing features: {e}")
            raise
    
    def make_predictions(self, features_df):
        """Make predictions using both models"""
        predictions = {}
        probabilities = {}
        
        try:
            print("🔮 Making predictions...")
            
            for model_name in ['rf', 'xgb']:
                # Select only the features used by this model
                selected_cols = self.selected_features[model_name]
                
                # Check if all required features are available
                missing_features = set(selected_cols) - set(features_df.columns)
                if missing_features:
                    print(f"⚠️  Warning: Missing features for {model_name}: {missing_features}")
                    continue
                
                model_features = features_df[selected_cols].copy()
                
                # Scale the features
                model_features_scaled = self.scalers[model_name].transform(model_features)
                
                # Make prediction
                prediction = self.models[model_name].predict(model_features_scaled)[0]
                prediction_proba = self.models[model_name].predict_proba(model_features_scaled)[0]
                
                predictions[model_name] = prediction
                probabilities[model_name] = prediction_proba
                
                print(f"   {model_name.upper()}: {PREDICTION_LABELS[prediction]} (confidence: {max(prediction_proba):.3f})")
            
            return predictions, probabilities
            
        except Exception as e:
            print(f"❌ Error making predictions: {e}")
            raise
    
    def ensemble_prediction(self, predictions, probabilities):
        """Create an ensemble prediction from both models"""
        if len(predictions) < 2:
            return predictions, probabilities
        
        try:
            # Simple ensemble: average the probabilities
            rf_proba = probabilities['rf']
            xgb_proba = probabilities['xgb']
            
            ensemble_proba = (rf_proba + xgb_proba) / 2
            ensemble_pred = np.argmax(ensemble_proba)
            
            predictions['ensemble'] = ensemble_pred
            probabilities['ensemble'] = ensemble_proba
            
            print(f"   ENSEMBLE: {PREDICTION_LABELS[ensemble_pred]} (confidence: {max(ensemble_proba):.3f})")
            
            return predictions, probabilities
            
        except Exception as e:
            print(f"❌ Error creating ensemble: {e}")
            return predictions, probabilities
    
    def run_prediction(self):
        """Main method to run the complete prediction pipeline"""
        try:
            print("🚀 Starting EUR/USD Price Direction Prediction")
            print("=" * 60)
            
            # Step 1: Fetch latest data
            latest_data = self.fetch_latest_data()
            
            # Step 2: Load historical data
            historical_data = self.load_historical_data(num_rows=100)
            
            # Step 3: Prepare features
            features_df = self.prepare_features(historical_data, latest_data)
            
            # Step 4: Make predictions
            predictions, probabilities = self.make_predictions(features_df)
            
            # Step 5: Create ensemble prediction
            predictions, probabilities = self.ensemble_prediction(predictions, probabilities)
            
            # Step 6: Display results
            print("\n" + "=" * 60)
            print("📊 PREDICTION RESULTS")
            print("=" * 60)
            
            latest_close = latest_data['Close'].iloc[0]
            latest_date = latest_data['Datetime'].iloc[0]
            
            print(f"📅 Date: {latest_date.strftime('%Y-%m-%d')}")
            print(f"💰 EUR/USD Close: {latest_close:.5f}")
            print(f"🎯 Prediction Horizon: Next 5 days")
            print("\n📈 MODEL PREDICTIONS:")
            
            for model_name, pred in predictions.items():
                proba = probabilities[model_name]
                confidence = max(proba)
                
                if model_name == 'ensemble':
                    print(f"\n🏆 {model_name.upper():>10}: {PREDICTION_LABELS[pred]} (Confidence: {confidence:.1%})")
                    print(f"             Down: {proba[0]:.1%} | Up: {proba[1]:.1%} | Sideways: {proba[2]:.1%}")
                else:
                    print(f"   {model_name.upper():>10}: {PREDICTION_LABELS[pred]} (Confidence: {confidence:.1%})")
            
            print("\n" + "=" * 60)
            print("✅ Prediction completed successfully!")
            
            # Step 7: Send Telegram notification
            if self.telegram.enabled:
                print("\n📱 Sending Telegram notification...")
                telegram_message = self.telegram.format_prediction_message(predictions, probabilities, latest_data)
                self.telegram.send_message(telegram_message)
            
            return predictions, probabilities, latest_data
            
        except Exception as e:
            print(f"\n❌ Prediction failed: {e}")
            import traceback
            traceback.print_exc()
            return None, None, None


def main():
    """Main function to run the deployment script"""
    try:
        # Initialize the deployment
        deployment = ModelDeployment()
        
        # Run prediction
        predictions, probabilities, latest_data = deployment.run_prediction()
        
        if predictions is not None:
            print("\n🎉 Deployment script completed successfully!")
        else:
            print("\n💥 Deployment script failed!")
            
    except Exception as e:
        print(f"\n💥 Fatal error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
