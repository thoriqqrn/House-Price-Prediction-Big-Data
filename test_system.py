"""
Quick Test Script
Test individual components without running full pipeline
"""

import os
import sys

def print_header(text):
    print("\n" + "="*60)
    print(f"  {text}")
    print("="*60 + "\n")

def test_imports():
    """Test if all required packages are installed"""
    print_header("Testing Package Imports")
    
    packages = [
        'pandas', 'numpy', 'sklearn', 'xgboost', 
        'lightgbm', 'catboost', 'streamlit', 
        'plotly', 'matplotlib', 'seaborn'
    ]
    
    failed = []
    
    for package in packages:
        try:
            __import__(package)
            print(f"✓ {package:20s} OK")
        except ImportError:
            print(f"✗ {package:20s} FAILED")
            failed.append(package)
    
    if failed:
        print(f"\n⚠️  Missing packages: {', '.join(failed)}")
        print("Install with: pip install -r requirements.txt")
        return False
    else:
        print("\n✅ All packages installed successfully!")
        return True

def test_data_files():
    """Test if data files exist"""
    print_header("Testing Data Files")
    
    files = ['train_100k.csv', 'test_100k.csv', 'sample_submission_100k.csv']
    
    all_exist = True
    
    for file in files:
        if os.path.exists(file):
            size = os.path.getsize(file) / (1024 * 1024)  # MB
            print(f"✓ {file:30s} ({size:.2f} MB)")
        else:
            print(f"✗ {file:30s} NOT FOUND")
            all_exist = False
    
    if all_exist:
        print("\n✅ All data files found!")
        return True
    else:
        print("\n⚠️  Some data files are missing!")
        return False

def test_data_loading():
    """Test if data can be loaded"""
    print_header("Testing Data Loading")
    
    try:
        import pandas as pd
        
        print("Loading train data...")
        train_df = pd.read_csv('train_100k.csv')
        print(f"✓ Train data loaded: {train_df.shape}")
        
        print("\nLoading test data...")
        test_df = pd.read_csv('test_100k.csv')
        print(f"✓ Test data loaded: {test_df.shape}")
        
        print("\n✅ Data loading successful!")
        
        # Show sample
        print("\nSample data (first 3 rows):")
        print(train_df.head(3))
        
        return True
        
    except Exception as e:
        print(f"\n✗ Error loading data: {str(e)}")
        return False

def test_preprocessing():
    """Test preprocessing module"""
    print_header("Testing Preprocessing")
    
    try:
        from src.preprocessing import DataPreprocessor
        
        preprocessor = DataPreprocessor()
        print("✓ DataPreprocessor imported successfully")
        
        # Test loading small sample
        import pandas as pd
        train_df = pd.read_csv('train_100k.csv').head(100)
        test_df = pd.read_csv('test_100k.csv').head(100)
        
        print("✓ Sample data loaded (100 rows)")
        
        # Test feature creation
        train_df = preprocessor.create_features(train_df)
        print(f"✓ Feature engineering successful - New shape: {train_df.shape}")
        
        print("\n✅ Preprocessing module working!")
        return True
        
    except Exception as e:
        print(f"\n✗ Error in preprocessing: {str(e)}")
        return False

def test_directory_structure():
    """Test if directory structure is correct"""
    print_header("Testing Directory Structure")
    
    dirs = ['src', 'notebooks', 'models', 'outputs']
    
    all_exist = True
    
    for dir in dirs:
        if os.path.exists(dir):
            print(f"✓ {dir:20s} exists")
        else:
            print(f"✗ {dir:20s} missing - creating...")
            os.makedirs(dir, exist_ok=True)
    
    print("\n✅ Directory structure OK!")
    return True

def quick_model_test():
    """Quick test with a simple model"""
    print_header("Quick Model Test")
    
    try:
        import pandas as pd
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import r2_score
        
        # Load small sample
        print("Loading sample data (1000 rows)...")
        df = pd.read_csv('train_100k.csv').head(1000)
        
        # Simple feature selection
        features = ['LotArea', 'OverallQual', 'YearBuilt', 'GrLivArea', 
                   'GarageCars', 'FullBath', 'Bedrooms']
        
        X = df[features]
        y = df['SalePrice']
        
        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        print("Training simple Random Forest...")
        model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        
        # Predict
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        
        print(f"\n✓ Model trained successfully!")
        print(f"✓ R² Score on test set: {r2:.4f}")
        
        if r2 > 0.7:
            print("✅ Model performing well on sample data!")
        else:
            print("⚠️  Model performance could be better")
        
        return True
        
    except Exception as e:
        print(f"\n✗ Error in model test: {str(e)}")
        return False

def main():
    """Run all tests"""
    print("\n" + "="*60)
    print("  HOUSE PRICE PREDICTION - SYSTEM TEST")
    print("="*60)
    
    results = {
        'Imports': test_imports(),
        'Data Files': test_data_files(),
        'Data Loading': test_data_loading(),
        'Directory Structure': test_directory_structure(),
        'Preprocessing': test_preprocessing(),
        'Quick Model': quick_model_test()
    }
    
    # Summary
    print_header("TEST SUMMARY")
    
    passed = sum(results.values())
    total = len(results)
    
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:25s}: {status}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! System is ready.")
        print("\nNext steps:")
        print("  1. Run full pipeline: python run_pipeline.py")
        print("  2. Or use quick start: quick_start.bat")
    else:
        print("\n⚠️  Some tests failed. Please fix the issues above.")
    
    print("\n" + "="*60)

if __name__ == "__main__":
    main()
