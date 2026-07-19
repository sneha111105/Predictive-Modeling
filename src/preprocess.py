import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

def load_data(file_path):
    return pd.read_csv(file_path)

def preprocess_data(df, target_col='Churn'):
    # Remove duplicates
    df = df.drop_duplicates()
    
    # Handle missing values
    # Numeric cols: fill with median
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())
        
    # Categorical cols: fill with mode
    cat_cols = df.select_dtypes(include=[object]).columns
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])
        
    # Drop CustomerID as it is an identifier
    if 'CustomerID' in df.columns:
        df = df.drop(columns=['CustomerID'])
        
    # Encode categorical columns
    label_encoders = {}
    cat_cols = df.select_dtypes(include=[object]).columns
    for col in cat_cols:
        if col != target_col:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            label_encoders[col] = le
            
    # Separate features and target
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Scale features
    scaler = StandardScaler()
    feature_names = X.columns.tolist()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=feature_names)
    
    return X_scaled_df, y, scaler, feature_names

def split_data(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
