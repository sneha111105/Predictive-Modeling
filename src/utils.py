import os
import pandas as pd
import numpy as np

def create_directories():
    for folder in ['data', 'models', 'reports', 'notebooks', 'src']:
        os.makedirs(folder, exist_ok=True)

def generate_synthetic_data(file_path):
    if os.path.exists(file_path):
        return
    
    np.random.seed(42)
    n_samples = 1000
    
    data = {
        'CustomerID': np.arange(10001, 10001 + n_samples),
        'Gender': np.random.choice(['Male', 'Female'], size=n_samples, p=[0.51, 0.49]),
        'Age': np.random.randint(18, 70, size=n_samples),
        'Tenure': np.random.randint(0, 10, size=n_samples),
        'Balance': np.random.uniform(0, 250000, size=n_samples),
        'NumOfProducts': np.random.randint(1, 5, size=n_samples),
        'HasCrCard': np.random.choice([0, 1], size=n_samples, p=[0.3, 0.7]),
        'IsActiveMember': np.random.choice([0, 1], size=n_samples, p=[0.45, 0.55]),
        'EstimatedSalary': np.random.uniform(10000, 150000, size=n_samples),
    }
    
    # Generate Churn target with some realistic dependencies
    # Churn is more likely for older age, lower tenure, higher balance, and inactive members
    log_odds = (
        0.05 * (data['Age'] - 40) -
        0.1 * data['Tenure'] +
        0.000005 * data['Balance'] -
        1.0 * data['IsActiveMember'] -
        1.5
    )
    prob = 1 / (1 + np.exp(-log_odds))
    data['Churn'] = np.random.binomial(1, prob)
    
    # Introduce a few random missing values for preprocessing practice
    df = pd.DataFrame(data)
    df.loc[df.sample(frac=0.02).index, 'Age'] = np.nan
    df.loc[df.sample(frac=0.01).index, 'Balance'] = np.nan
    
    df.to_csv(file_path, index=False)
