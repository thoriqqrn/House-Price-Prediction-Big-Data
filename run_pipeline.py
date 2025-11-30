"""
Main Runner Script
Run entire pipeline: preprocessing -> training -> prediction
"""

import os
import sys

# Add current directory to path to ensure imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from datetime import datetime

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*80)
    print(f"  {text}")
    print("="*80 + "\n")

def run_pipeline():
    """Run complete ML pipeline"""
    
    print_header("🚀 HOUSE PRICE PREDICTION - COMPLETE PIPELINE")
    
    start_time = datetime.now()
    
    # Step 1: Preprocessing
    print_header("STEP 1: DATA PREPROCESSING")
    print("Running preprocessing.py...")
    
    try:
        from src.preprocessing import main as preprocess_main
        preprocess_main()
        print("\n✅ Preprocessing completed successfully!\n")
    except Exception as e:
        print(f"\n❌ Error in preprocessing: {str(e)}\n")
        return False
    
    # Step 2: Training
    print_header("STEP 2: MODEL TRAINING")
    print("Running training.py...")
    
    try:
        from src.training import main as training_main
        training_main()
        print("\n✅ Training completed successfully!\n")
    except Exception as e:
        print(f"\n❌ Error in training: {str(e)}\n")
        return False
    
    # Step 3: Prediction
    print_header("STEP 3: GENERATING PREDICTIONS")
    print("Running prediction.py...")
    
    try:
        from src.prediction import main as prediction_main
        prediction_main()
        print("\n✅ Predictions completed successfully!\n")
    except Exception as e:
        print(f"\n❌ Error in prediction: {str(e)}\n")
        return False
    
    # Summary
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    
    print_header("🎉 PIPELINE COMPLETED SUCCESSFULLY!")
    
    print("Summary:")
    print(f"  ⏱️  Total Duration: {duration:.2f} seconds ({duration/60:.2f} minutes)")
    print(f"  📁 Preprocessed data saved in: models/")
    print(f"  🤖 Trained models saved in: models/")
    print(f"  📊 Predictions saved in: outputs/")
    print(f"\nNext Steps:")
    print(f"  1. Check model performance in: models/model_results.csv")
    print(f"  2. View predictions in: outputs/submission_latest.csv")
    print(f"  3. Run dashboard: streamlit run app.py")
    
    print("\n" + "="*80)
    
    return True

def main():
    """Main function"""
    
    # Check if required files exist
    if not os.path.exists('train_100k.csv'):
        print("❌ Error: train_100k.csv not found!")
        print("   Make sure you are in the correct directory.")
        return
    
    if not os.path.exists('test_100k.csv'):
        print("❌ Error: test_100k.csv not found!")
        print("   Make sure you are in the correct directory.")
        return
    
    # Run pipeline
    success = run_pipeline()
    
    if success:
        print("\n✨ All done! You can now run the dashboard with: streamlit run app.py")
    else:
        print("\n⚠️  Pipeline encountered errors. Please check the logs above.")

if __name__ == "__main__":
    main()
