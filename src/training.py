"""
Model Training Module
Train multiple models and create ensemble for high accuracy prediction
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor, StackingRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
import joblib
import warnings
warnings.filterwarnings('ignore')

class ModelTrainer:
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.ensemble_model = None
        self.results = {}
        
    def load_processed_data(self, train_path='models/train_processed.csv'):
        """Load preprocessed data"""
        print("Loading preprocessed data...")
        df = pd.read_csv(train_path)
        
        # Separate features and target
        X = df.drop(['Id', 'SalePrice'], axis=1)
        y = df['SalePrice']
        
        print(f"Features shape: {X.shape}")
        print(f"Target shape: {y.shape}")
        
        return X, y
    
    def split_data(self, X, y, test_size=0.2, random_state=42):
        """Split data into train and validation sets"""
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        print(f"\nTrain set: {X_train.shape}")
        print(f"Validation set: {X_val.shape}")
        
        return X_train, X_val, y_train, y_val
    
    def evaluate_model(self, model, X_val, y_val, model_name):
        """Evaluate model performance"""
        y_pred = model.predict(X_val)
        
        mse = mean_squared_error(y_val, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_val, y_pred)
        r2 = r2_score(y_val, y_pred)
        
        # Calculate accuracy (as percentage - closer predictions)
        # Using MAPE (Mean Absolute Percentage Error) inverted
        mape = np.mean(np.abs((y_val - y_pred) / y_val)) * 100
        accuracy = 100 - mape
        
        results = {
            'Model': model_name,
            'RMSE': rmse,
            'MAE': mae,
            'R2 Score': r2,
            'MAPE': mape,
            'Accuracy': accuracy
        }
        
        return results
    
    def train_random_forest(self, X_train, y_train, X_val, y_val):
        """Train Random Forest model"""
        print("\n--- Training Random Forest ---")
        
        rf_model = RandomForestRegressor(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1,
            verbose=0
        )
        
        rf_model.fit(X_train, y_train)
        self.models['RandomForest'] = rf_model
        
        results = self.evaluate_model(rf_model, X_val, y_val, 'Random Forest')
        self.results['RandomForest'] = results
        
        print(f"✓ Random Forest trained | R2: {results['R2 Score']:.4f} | Accuracy: {results['Accuracy']:.2f}%")
        
        return rf_model
    
    def train_xgboost(self, X_train, y_train, X_val, y_val):
        """Train XGBoost model"""
        print("\n--- Training XGBoost ---")
        
        xgb_model = xgb.XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=8,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            gamma=0.1,
            reg_alpha=0.1,
            reg_lambda=1,
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )
        
        xgb_model.fit(X_train, y_train)
        self.models['XGBoost'] = xgb_model
        
        results = self.evaluate_model(xgb_model, X_val, y_val, 'XGBoost')
        self.results['XGBoost'] = results
        
        print(f"✓ XGBoost trained | R2: {results['R2 Score']:.4f} | Accuracy: {results['Accuracy']:.2f}%")
        
        return xgb_model
    
    def train_lightgbm(self, X_train, y_train, X_val, y_val):
        """Train LightGBM model"""
        print("\n--- Training LightGBM ---")
        
        lgb_model = lgb.LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=8,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
        
        lgb_model.fit(X_train, y_train)
        self.models['LightGBM'] = lgb_model
        
        results = self.evaluate_model(lgb_model, X_val, y_val, 'LightGBM')
        self.results['LightGBM'] = results
        
        print(f"✓ LightGBM trained | R2: {results['R2 Score']:.4f} | Accuracy: {results['Accuracy']:.2f}%")
        
        return lgb_model
    
    def train_catboost(self, X_train, y_train, X_val, y_val):
        """Train CatBoost model"""
        print("\n--- Training CatBoost ---")
        
        cb_model = CatBoostRegressor(
            iterations=300,
            learning_rate=0.05,
            depth=8,
            l2_leaf_reg=3,
            random_state=42,
            verbose=0
        )
        
        cb_model.fit(X_train, y_train)
        self.models['CatBoost'] = cb_model
        
        results = self.evaluate_model(cb_model, X_val, y_val, 'CatBoost')
        self.results['CatBoost'] = results
        
        print(f"✓ CatBoost trained | R2: {results['R2 Score']:.4f} | Accuracy: {results['Accuracy']:.2f}%")
        
        return cb_model
    
    def train_gradient_boosting(self, X_train, y_train, X_val, y_val):
        """Train Gradient Boosting model"""
        print("\n--- Training Gradient Boosting ---")
        
        gb_model = GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            min_samples_split=5,
            min_samples_leaf=2,
            subsample=0.8,
            random_state=42,
            verbose=0
        )
        
        gb_model.fit(X_train, y_train)
        self.models['GradientBoosting'] = gb_model
        
        results = self.evaluate_model(gb_model, X_val, y_val, 'Gradient Boosting')
        self.results['GradientBoosting'] = results
        
        print(f"✓ Gradient Boosting trained | R2: {results['R2 Score']:.4f} | Accuracy: {results['Accuracy']:.2f}%")
        
        return gb_model
    
    def create_ensemble(self, X_train, y_train, X_val, y_val):
        """Create ensemble model from best performers"""
        print("\n--- Creating Ensemble Model ---")
        
        # Voting Regressor (averaging predictions)
        voting_model = VotingRegressor(
            estimators=[
                ('rf', self.models['RandomForest']),
                ('xgb', self.models['XGBoost']),
                ('lgb', self.models['LightGBM']),
                ('cb', self.models['CatBoost']),
                ('gb', self.models['GradientBoosting'])
            ],
            weights=[2, 3, 3, 3, 2]  # Higher weight for best performers
        )
        
        voting_model.fit(X_train, y_train)
        self.ensemble_model = voting_model
        self.models['Ensemble'] = voting_model
        
        results = self.evaluate_model(voting_model, X_val, y_val, 'Ensemble (Voting)')
        self.results['Ensemble'] = results
        
        print(f"✓ Ensemble trained | R2: {results['R2 Score']:.4f} | Accuracy: {results['Accuracy']:.2f}%")
        
        return voting_model
    
    def create_stacking_ensemble(self, X_train, y_train, X_val, y_val):
        """Create stacking ensemble"""
        print("\n--- Creating Stacking Ensemble ---")
        
        # Base models
        base_models = [
            ('rf', self.models['RandomForest']),
            ('xgb', self.models['XGBoost']),
            ('lgb', self.models['LightGBM']),
            ('cb', self.models['CatBoost'])
        ]
        
        # Meta model
        meta_model = Ridge(alpha=1.0)
        
        stacking_model = StackingRegressor(
            estimators=base_models,
            final_estimator=meta_model,
            cv=5
        )
        
        stacking_model.fit(X_train, y_train)
        self.models['Stacking'] = stacking_model
        
        results = self.evaluate_model(stacking_model, X_val, y_val, 'Stacking Ensemble')
        self.results['Stacking'] = results
        
        print(f"✓ Stacking trained | R2: {results['R2 Score']:.4f} | Accuracy: {results['Accuracy']:.2f}%")
        
        return stacking_model
    
    def display_results(self):
        """Display all model results"""
        print("\n" + "="*80)
        print("MODEL PERFORMANCE COMPARISON")
        print("="*80)
        
        results_df = pd.DataFrame(self.results).T
        results_df = results_df.sort_values('Accuracy', ascending=False)
        
        print(results_df.to_string())
        
        print("\n" + "="*80)
        print(f"BEST MODEL: {results_df.index[0]} with {results_df['Accuracy'].iloc[0]:.2f}% accuracy")
        print("="*80)
        
        return results_df
    
    def save_models(self, save_path='models/'):
        """Save all trained models"""
        print("\n--- Saving Models ---")
        
        for model_name, model in self.models.items():
            model_file = f"{save_path}{model_name.lower()}_model.pkl"
            joblib.dump(model, model_file)
            print(f"✓ Saved: {model_file}")
        
        # Save results
        results_df = pd.DataFrame(self.results).T
        results_df.to_csv(f"{save_path}model_results.csv")
        print(f"✓ Saved: {save_path}model_results.csv")
        
        print("\nAll models saved successfully!")
    
    def get_feature_importance(self, X, top_n=15):
        """Get feature importance from ensemble model"""
        print("\n--- Feature Importance Analysis ---")
        
        # Get importance from tree-based models
        importances = {}
        
        if 'RandomForest' in self.models:
            importances['RandomForest'] = self.models['RandomForest'].feature_importances_
        
        if 'XGBoost' in self.models:
            importances['XGBoost'] = self.models['XGBoost'].feature_importances_
        
        if 'LightGBM' in self.models:
            importances['LightGBM'] = self.models['LightGBM'].feature_importances_
        
        # Average importance across models
        avg_importance = np.mean(list(importances.values()), axis=0)
        
        # Create dataframe
        importance_df = pd.DataFrame({
            'Feature': X.columns,
            'Importance': avg_importance
        }).sort_values('Importance', ascending=False).head(top_n)
        
        print(importance_df.to_string())
        
        return importance_df
    
    def train_pipeline(self):
        """Complete training pipeline"""
        print("="*80)
        print("STARTING MODEL TRAINING PIPELINE")
        print("="*80)
        
        # 1. Load data
        X, y = self.load_processed_data()
        
        # 2. Split data
        X_train, X_val, y_train, y_val = self.split_data(X, y)
        
        # 3. Train individual models
        self.train_random_forest(X_train, y_train, X_val, y_val)
        self.train_xgboost(X_train, y_train, X_val, y_val)
        self.train_lightgbm(X_train, y_train, X_val, y_val)
        self.train_catboost(X_train, y_train, X_val, y_val)
        self.train_gradient_boosting(X_train, y_train, X_val, y_val)
        
        # 4. Create ensemble models
        self.create_ensemble(X_train, y_train, X_val, y_val)
        self.create_stacking_ensemble(X_train, y_train, X_val, y_val)
        
        # 5. Display results
        results_df = self.display_results()
        
        # 6. Feature importance
        importance_df = self.get_feature_importance(X_train)
        
        # 7. Save models
        self.save_models()
        
        # 8. Select best model
        best_model_name = results_df.index[0]
        self.best_model = self.models[best_model_name]
        
        print("\n" + "="*80)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print(f"Best Model: {best_model_name}")
        print(f"Accuracy: {results_df['Accuracy'].iloc[0]:.2f}%")
        print("="*80)
        
        return self.best_model, results_df, importance_df

def main():
    """Main execution function"""
    trainer = ModelTrainer()
    
    # Run training pipeline
    best_model, results, importance = trainer.train_pipeline()
    
    print("\n✓ Training completed!")
    print(f"✓ Models saved in 'models/' directory")

if __name__ == "__main__":
    main()
