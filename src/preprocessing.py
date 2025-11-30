"""
Data Preprocessing Module
Handles data cleaning, feature engineering, and transformation
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import os

class DataPreprocessor:
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_stats = {}
        
    def load_data(self, train_path, test_path):
        """Load training and testing data"""
        print("Loading data...")
        self.train_df = pd.read_csv(train_path)
        self.test_df = pd.read_csv(test_path)
        print(f"Train shape: {self.train_df.shape}")
        print(f"Test shape: {self.test_df.shape}")
        return self.train_df.copy(), self.test_df.copy()
    
    def check_missing_values(self, df):
        """Check for missing values"""
        missing = df.isnull().sum()
        missing_pct = 100 * missing / len(df)
        missing_table = pd.DataFrame({
            'Missing Values': missing,
            'Percentage': missing_pct
        })
        return missing_table[missing_table['Missing Values'] > 0].sort_values('Percentage', ascending=False)
    
    def handle_outliers(self, df, columns, method='iqr', threshold=1.5):
        """Handle outliers using IQR method"""
        df_clean = df.copy()
        
        for col in columns:
            if col in df_clean.columns and df_clean[col].dtype in ['int64', 'float64']:
                Q1 = df_clean[col].quantile(0.25)
                Q3 = df_clean[col].quantile(0.75)
                IQR = Q3 - Q1
                
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                
                # Cap outliers instead of removing
                df_clean[col] = df_clean[col].clip(lower_bound, upper_bound)
                
        return df_clean
    
    def create_features(self, df):
        """Feature Engineering"""
        df_feat = df.copy()
        
        # Age of the house
        current_year = 2025
        df_feat['HouseAge'] = current_year - df_feat['YearBuilt']
        
        # Total rooms
        df_feat['TotalRooms'] = df_feat['FullBath'] + df_feat['Bedrooms']
        
        # Area per room
        df_feat['AreaPerRoom'] = df_feat['GrLivArea'] / (df_feat['TotalRooms'] + 1)
        
        # Lot Area per Living Area ratio
        df_feat['LotLivAreaRatio'] = df_feat['LotArea'] / (df_feat['GrLivArea'] + 1)
        
        # Quality score combinations
        df_feat['QualityAreaScore'] = df_feat['OverallQual'] * df_feat['GrLivArea']
        
        # Garage availability
        df_feat['HasGarage'] = (df_feat['GarageCars'] > 0).astype(int)
        
        # Luxury score (combination of quality and features)
        df_feat['LuxuryScore'] = (
            df_feat['OverallQual'] * 0.4 +
            df_feat['GarageCars'] * 0.2 +
            df_feat['FullBath'] * 0.2 +
            (df_feat['GrLivArea'] / 1000) * 0.2
        )
        
        return df_feat
    
    def encode_categorical(self, train_df, test_df, categorical_columns):
        """Encode categorical variables"""
        train_encoded = train_df.copy()
        test_encoded = test_df.copy()
        
        for col in categorical_columns:
            if col in train_df.columns:
                le = LabelEncoder()
                # Fit on train data
                train_encoded[col] = le.fit_transform(train_df[col].astype(str))
                self.label_encoders[col] = le
                
                # Transform test data (handle unseen categories)
                test_encoded[col] = test_df[col].astype(str).apply(
                    lambda x: le.transform([x])[0] if x in le.classes_ else -1
                )
        
        return train_encoded, test_encoded
    
    def scale_features(self, train_df, test_df, numerical_columns, target_col='SalePrice'):
        """Scale numerical features"""
        train_scaled = train_df.copy()
        test_scaled = test_df.copy()
        
        # Separate features from target
        cols_to_scale = [col for col in numerical_columns if col in train_df.columns and col != target_col]
        
        if cols_to_scale:
            # Fit scaler on train data
            self.scaler.fit(train_df[cols_to_scale])
            
            # Transform both train and test
            train_scaled[cols_to_scale] = self.scaler.transform(train_df[cols_to_scale])
            
            # Only scale columns that exist in test
            test_cols_to_scale = [col for col in cols_to_scale if col in test_df.columns]
            if test_cols_to_scale:
                test_scaled[test_cols_to_scale] = self.scaler.transform(test_df[test_cols_to_scale])
        
        return train_scaled, test_scaled
    
    def preprocess_pipeline(self, train_path, test_path, save_path='models/'):
        """Complete preprocessing pipeline"""
        print("="*50)
        print("STARTING DATA PREPROCESSING PIPELINE")
        print("="*50)
        
        # 1. Load data
        train_df, test_df = self.load_data(train_path, test_path)
        
        # 2. Check missing values
        print("\n--- Checking Missing Values (Train) ---")
        missing_train = self.check_missing_values(train_df)
        if len(missing_train) > 0:
            print(missing_train)
        else:
            print("No missing values found!")
        
        print("\n--- Checking Missing Values (Test) ---")
        missing_test = self.check_missing_values(test_df)
        if len(missing_test) > 0:
            print(missing_test)
        else:
            print("No missing values found!")
        
        # 3. Handle outliers in numerical columns
        print("\n--- Handling Outliers ---")
        numerical_cols = ['LotArea', 'GrLivArea', 'SalePrice']
        train_df = self.handle_outliers(train_df, numerical_cols, threshold=3)
        test_df = self.handle_outliers(test_df, ['LotArea', 'GrLivArea'], threshold=3)
        print("Outliers handled!")
        
        # 4. Feature Engineering
        print("\n--- Creating New Features ---")
        train_df = self.create_features(train_df)
        test_df = self.create_features(test_df)
        print("New features created!")
        
        # 5. Encode categorical variables
        print("\n--- Encoding Categorical Variables ---")
        categorical_cols = ['Neighborhood', 'BuildingType', 'RoofStyle']
        train_df, test_df = self.encode_categorical(train_df, test_df, categorical_cols)
        print("Categorical variables encoded!")
        
        # 6. Scale numerical features
        print("\n--- Scaling Numerical Features ---")
        numerical_cols = [col for col in train_df.columns if col not in ['Id', 'SalePrice'] and train_df[col].dtype in ['int64', 'float64']]
        train_df, test_df = self.scale_features(train_df, test_df, numerical_cols)
        print("Features scaled!")
        
        # 7. Save preprocessed data
        print("\n--- Saving Preprocessed Data ---")
        os.makedirs(save_path, exist_ok=True)
        train_df.to_csv(f'{save_path}train_processed.csv', index=False)
        test_df.to_csv(f'{save_path}test_processed.csv', index=False)
        
        # Save preprocessor
        joblib.dump(self.label_encoders, f'{save_path}label_encoders.pkl')
        joblib.dump(self.scaler, f'{save_path}scaler.pkl')
        
        print(f"Preprocessed data saved to {save_path}")
        print(f"Train shape after preprocessing: {train_df.shape}")
        print(f"Test shape after preprocessing: {test_df.shape}")
        
        # 8. Show statistics
        print("\n--- Data Statistics (Train) ---")
        print(train_df.describe())
        
        print("\n"+"="*50)
        print("PREPROCESSING COMPLETED!")
        print("="*50)
        
        return train_df, test_df

def main():
    """Main execution function"""
    preprocessor = DataPreprocessor()
    
    # Define paths
    train_path = 'train_100k.csv'
    test_path = 'test_100k.csv'
    save_path = 'models/'
    
    # Run preprocessing pipeline
    train_processed, test_processed = preprocessor.preprocess_pipeline(
        train_path, test_path, save_path
    )
    
    print("\n✓ Preprocessing completed successfully!")
    print(f"✓ Processed files saved in '{save_path}' directory")

if __name__ == "__main__":
    main()
