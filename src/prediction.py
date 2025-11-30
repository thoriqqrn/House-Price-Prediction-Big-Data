"""
Prediction Module
Generate predictions for test set using trained models
"""

import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime

class Predictor:
    def __init__(self, model_path='models/'):
        self.model_path = model_path
        self.model = None
        self.scaler = None
        self.label_encoders = None
        
    def load_model(self, model_name='stacking'):
        """Load trained model"""
        print(f"Loading {model_name} model...")
        
        model_file = f"{self.model_path}{model_name}_model.pkl"
        
        if not os.path.exists(model_file):
            print(f"Model file not found: {model_file}")
            print("Available models:")
            for file in os.listdir(self.model_path):
                if file.endswith('_model.pkl'):
                    print(f"  - {file}")
            return False
        
        self.model = joblib.load(model_file)
        print(f"✓ Model loaded: {model_file}")
        return True
    
    def load_preprocessor(self):
        """Load scaler and encoders"""
        print("Loading preprocessor objects...")
        
        scaler_file = f"{self.model_path}scaler.pkl"
        encoders_file = f"{self.model_path}label_encoders.pkl"
        
        if os.path.exists(scaler_file):
            self.scaler = joblib.load(scaler_file)
            print("✓ Scaler loaded")
        
        if os.path.exists(encoders_file):
            self.label_encoders = joblib.load(encoders_file)
            print("✓ Label encoders loaded")
        
        return True
    
    def load_test_data(self, test_path='models/test_processed.csv'):
        """Load preprocessed test data"""
        print(f"Loading test data from {test_path}...")
        
        if not os.path.exists(test_path):
            print(f"Test data not found: {test_path}")
            return None
        
        test_df = pd.read_csv(test_path)
        print(f"✓ Test data loaded: {test_df.shape}")
        
        return test_df
    
    def predict(self, test_df):
        """Generate predictions"""
        print("\nGenerating predictions...")
        
        # Keep Id column
        test_ids = test_df['Id'].copy()
        
        # Remove Id column for prediction
        X_test = test_df.drop(['Id'], axis=1, errors='ignore')
        
        print(f"Test features shape: {X_test.shape}")
        
        # Make predictions
        predictions = self.model.predict(X_test)
        
        # Ensure predictions are positive
        predictions = np.maximum(predictions, 0)
        
        print(f"✓ Predictions generated: {len(predictions)}")
        print(f"  - Min predicted price: ${predictions.min():,.2f}")
        print(f"  - Max predicted price: ${predictions.max():,.2f}")
        print(f"  - Mean predicted price: ${predictions.mean():,.2f}")
        
        return test_ids, predictions
    
    def create_submission(self, test_ids, predictions, output_path='outputs/'):
        """Create submission file"""
        print("\nCreating submission file...")
        
        # Create submission dataframe
        submission = pd.DataFrame({
            'Id': test_ids,
            'SalePrice': predictions
        })
        
        # Save submission
        os.makedirs(output_path, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        submission_file = f"{output_path}submission_{timestamp}.csv"
        
        submission.to_csv(submission_file, index=False)
        
        print(f"✓ Submission file created: {submission_file}")
        print(f"  - Total predictions: {len(submission)}")
        
        # Also save as latest
        latest_file = f"{output_path}submission_latest.csv"
        submission.to_csv(latest_file, index=False)
        print(f"✓ Latest submission saved: {latest_file}")
        
        return submission
    
    def predict_pipeline(self, model_name='stacking', test_path='models/test_processed.csv'):
        """Complete prediction pipeline"""
        print("="*80)
        print("STARTING PREDICTION PIPELINE")
        print("="*80)
        
        # 1. Load model
        if not self.load_model(model_name):
            print("\nERROR: Failed to load model!")
            return None
        
        # 2. Load preprocessor (optional, already applied)
        self.load_preprocessor()
        
        # 3. Load test data
        test_df = self.load_test_data(test_path)
        if test_df is None:
            print("\nERROR: Failed to load test data!")
            return None
        
        # 4. Generate predictions
        test_ids, predictions = self.predict(test_df)
        
        # 5. Create submission
        submission = self.create_submission(test_ids, predictions)
        
        # 6. Display sample predictions
        print("\n--- Sample Predictions ---")
        print(submission.head(10))
        
        print("\n" + "="*80)
        print("PREDICTION COMPLETED SUCCESSFULLY!")
        print("="*80)
        
        return submission

def predict_single_house(features_dict, model_name='stacking', model_path='models/'):
    """
    Predict price for a single house
    
    Parameters:
    -----------
    features_dict : dict
        Dictionary containing house features
        Example: {
            'LotArea': 8450,
            'OverallQual': 7,
            'YearBuilt': 2003,
            'GrLivArea': 1710,
            'GarageCars': 2,
            'FullBath': 2,
            'Bedrooms': 3,
            'Neighborhood': 'Central',
            'BuildingType': '1Fam',
            'RoofStyle': 'Gable'
        }
    """
    predictor = Predictor(model_path)
    
    # Load model
    if not predictor.load_model(model_name):
        return None
    
    # Load preprocessors
    predictor.load_preprocessor()
    
    # Create dataframe
    df = pd.DataFrame([features_dict])
    
    # Apply same preprocessing as training data
    from src.preprocessing import DataPreprocessor
    preprocessor = DataPreprocessor()
    
    # Create features
    df = preprocessor.create_features(df)
    
    # Encode categorical
    for col in ['Neighborhood', 'BuildingType', 'RoofStyle']:
        if col in df.columns and col in predictor.label_encoders:
            le = predictor.label_encoders[col]
            df[col] = df[col].astype(str).apply(
                lambda x: le.transform([x])[0] if x in le.classes_ else -1
            )
    
    # Scale features
    numerical_cols = [col for col in df.columns if col not in ['Id'] and df[col].dtype in ['int64', 'float64']]
    if predictor.scaler and numerical_cols:
        df[numerical_cols] = predictor.scaler.transform(df[numerical_cols])
    
    # Predict
    prediction = predictor.model.predict(df)[0]
    
    return max(prediction, 0)

def main():
    """Main execution function"""
    predictor = Predictor()
    
    # Run prediction pipeline
    # Try stacking first, if not available try ensemble
    model_name = 'stacking'
    submission = predictor.predict_pipeline(model_name=model_name)
    
    if submission is None:
        print("\nTrying ensemble model...")
        submission = predictor.predict_pipeline(model_name='ensemble')
    
    if submission is not None:
        print("\n✓ Predictions completed!")
        print(f"✓ Submission file saved in 'outputs/' directory")
    else:
        print("\nERROR: Prediction failed!")
        print("Make sure to run preprocessing.py and training.py first!")

if __name__ == "__main__":
    main()
