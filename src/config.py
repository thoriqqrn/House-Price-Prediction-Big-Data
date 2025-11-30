"""
Configuration file for House Price Prediction Project
"""

# Paths
DATA_PATH = './'
MODELS_PATH = 'models/'
OUTPUTS_PATH = 'outputs/'
NOTEBOOKS_PATH = 'notebooks/'

# File names
TRAIN_FILE = 'train_100k.csv'
TEST_FILE = 'test_100k.csv'
SAMPLE_SUBMISSION = 'sample_submission_100k.csv'

# Model parameters
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Feature columns
NUMERICAL_FEATURES = [
    'LotArea', 
    'OverallQual', 
    'YearBuilt', 
    'GrLivArea', 
    'GarageCars', 
    'FullBath', 
    'Bedrooms'
]

CATEGORICAL_FEATURES = [
    'Neighborhood',
    'BuildingType', 
    'RoofStyle'
]

TARGET_COLUMN = 'SalePrice'
ID_COLUMN = 'Id'

# Model configurations
RANDOM_FOREST_PARAMS = {
    'n_estimators': 200,
    'max_depth': 20,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'max_features': 'sqrt',
    'random_state': RANDOM_STATE,
    'n_jobs': -1
}

XGBOOST_PARAMS = {
    'n_estimators': 300,
    'learning_rate': 0.05,
    'max_depth': 8,
    'min_child_weight': 3,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'gamma': 0.1,
    'reg_alpha': 0.1,
    'reg_lambda': 1,
    'random_state': RANDOM_STATE,
    'n_jobs': -1
}

LIGHTGBM_PARAMS = {
    'n_estimators': 300,
    'learning_rate': 0.05,
    'max_depth': 8,
    'num_leaves': 31,
    'min_child_samples': 20,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 0.1,
    'reg_lambda': 1,
    'random_state': RANDOM_STATE,
    'n_jobs': -1
}

CATBOOST_PARAMS = {
    'iterations': 300,
    'learning_rate': 0.05,
    'depth': 8,
    'l2_leaf_reg': 3,
    'random_state': RANDOM_STATE,
    'verbose': 0
}

GRADIENT_BOOSTING_PARAMS = {
    'n_estimators': 200,
    'learning_rate': 0.05,
    'max_depth': 6,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'subsample': 0.8,
    'random_state': RANDOM_STATE
}

# Preprocessing parameters
OUTLIER_THRESHOLD = 3  # IQR multiplier
SCALER_TYPE = 'standard'  # 'standard' or 'minmax'

# Target accuracy
TARGET_ACCURACY = 98.0  # Percentage

# Dashboard configuration
DASHBOARD_TITLE = "House Price Prediction Dashboard"
DASHBOARD_ICON = "🏠"
SAMPLE_SIZE_FOR_PLOTS = 1000  # Number of samples to use in scatter plots
