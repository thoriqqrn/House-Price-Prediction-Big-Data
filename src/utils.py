"""
Utility functions for House Price Prediction Project
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os

def print_section(title, char='=', length=80):
    """Print a formatted section header"""
    print("\n" + char * length)
    print(f"  {title}")
    print(char * length + "\n")

def get_timestamp():
    """Get current timestamp as string"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def ensure_dir(directory):
    """Ensure directory exists, create if not"""
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"Created directory: {directory}")
    return directory

def save_dataframe(df, filepath, index=False):
    """Save dataframe to CSV with error handling"""
    try:
        df.to_csv(filepath, index=index)
        print(f"✓ Saved: {filepath}")
        return True
    except Exception as e:
        print(f"✗ Error saving {filepath}: {str(e)}")
        return False

def load_dataframe(filepath):
    """Load dataframe from CSV with error handling"""
    try:
        df = pd.read_csv(filepath)
        print(f"✓ Loaded: {filepath} - Shape: {df.shape}")
        return df
    except Exception as e:
        print(f"✗ Error loading {filepath}: {str(e)}")
        return None

def calculate_metrics(y_true, y_pred):
    """Calculate comprehensive regression metrics"""
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    # MAPE
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    # Accuracy (100 - MAPE)
    accuracy = 100 - mape
    
    return {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2,
        'MAPE': mape,
        'Accuracy': accuracy
    }

def print_metrics(metrics, model_name='Model'):
    """Print metrics in a formatted way"""
    print(f"\n{model_name} Performance:")
    print("-" * 50)
    for metric, value in metrics.items():
        if metric in ['Accuracy', 'MAPE']:
            print(f"  {metric:15s}: {value:>10.2f}%")
        elif metric == 'R2':
            print(f"  {metric:15s}: {value:>10.4f}")
        else:
            print(f"  {metric:15s}: ${value:>10,.2f}")
    print("-" * 50)

def plot_predictions(y_true, y_pred, title='Predictions vs Actual', save_path=None):
    """Plot predictions vs actual values"""
    plt.figure(figsize=(10, 6))
    
    # Scatter plot
    plt.scatter(y_true, y_pred, alpha=0.5, s=10)
    
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    plt.xlabel('Actual Price', fontsize=12)
    plt.ylabel('Predicted Price', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Plot saved: {save_path}")
    
    plt.tight_layout()
    plt.show()

def plot_feature_importance(importance_df, top_n=15, title='Feature Importance', save_path=None):
    """Plot feature importance"""
    plt.figure(figsize=(10, 8))
    
    importance_df = importance_df.head(top_n).sort_values('Importance', ascending=True)
    
    plt.barh(importance_df['Feature'], importance_df['Importance'], color='steelblue')
    plt.xlabel('Importance', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3, axis='x')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Plot saved: {save_path}")
    
    plt.tight_layout()
    plt.show()

def plot_residuals(y_true, y_pred, title='Residual Plot', save_path=None):
    """Plot residuals"""
    residuals = y_true - y_pred
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Residuals vs Predicted
    axes[0].scatter(y_pred, residuals, alpha=0.5, s=10)
    axes[0].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[0].set_xlabel('Predicted Price', fontsize=12)
    axes[0].set_ylabel('Residuals', fontsize=12)
    axes[0].set_title('Residuals vs Predicted', fontsize=12, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    # Residuals distribution
    axes[1].hist(residuals, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
    axes[1].axvline(x=0, color='r', linestyle='--', lw=2)
    axes[1].set_xlabel('Residuals', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title('Residuals Distribution', fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Plot saved: {save_path}")
    
    plt.tight_layout()
    plt.show()

def create_summary_report(results_df, output_path='outputs/'):
    """Create a summary report of model performance"""
    ensure_dir(output_path)
    
    timestamp = get_timestamp()
    report_file = f"{output_path}summary_report_{timestamp}.txt"
    
    with open(report_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("HOUSE PRICE PREDICTION - MODEL PERFORMANCE SUMMARY\n")
        f.write("="*80 + "\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("Model Results:\n")
        f.write("-"*80 + "\n")
        f.write(results_df.to_string())
        f.write("\n\n")
        
        best_model = results_df.sort_values('Accuracy', ascending=False).iloc[0]
        f.write("Best Model:\n")
        f.write("-"*80 + "\n")
        f.write(f"Model: {results_df.sort_values('Accuracy', ascending=False).index[0]}\n")
        f.write(f"Accuracy: {best_model['Accuracy']:.2f}%\n")
        f.write(f"R² Score: {best_model['R2 Score']:.4f}\n")
        f.write(f"RMSE: ${best_model['RMSE']:,.2f}\n")
        f.write(f"MAE: ${best_model['MAE']:,.2f}\n")
        f.write("\n")
        
        f.write("="*80 + "\n")
    
    print(f"✓ Summary report saved: {report_file}")
    return report_file

def check_dataset_quality(df, name='Dataset'):
    """Check and report dataset quality"""
    print_section(f"Dataset Quality Check: {name}")
    
    print(f"Shape: {df.shape}")
    print(f"Total cells: {df.shape[0] * df.shape[1]:,}")
    
    # Missing values
    missing = df.isnull().sum().sum()
    missing_pct = (missing / (df.shape[0] * df.shape[1])) * 100
    print(f"\nMissing values: {missing:,} ({missing_pct:.2f}%)")
    
    if missing > 0:
        print("\nColumns with missing values:")
        missing_cols = df.isnull().sum()[df.isnull().sum() > 0]
        for col, count in missing_cols.items():
            print(f"  - {col}: {count} ({count/len(df)*100:.2f}%)")
    
    # Duplicates
    duplicates = df.duplicated().sum()
    print(f"\nDuplicate rows: {duplicates:,}")
    
    # Data types
    print("\nData types:")
    print(df.dtypes.value_counts())
    
    # Memory usage
    memory = df.memory_usage(deep=True).sum() / 1024**2
    print(f"\nMemory usage: {memory:.2f} MB")
    
    print("-" * 80)

def format_price(price):
    """Format price with currency symbol"""
    return f"${price:,.2f}"

def format_percentage(value):
    """Format value as percentage"""
    return f"{value:.2f}%"
