import os
import pandas as pd
from src.utils import create_directories, generate_synthetic_data
from src.preprocess import load_data, preprocess_data, split_data
from src.train import (
    train_logistic_regression,
    train_decision_tree,
    train_random_forest,
    save_model
)
from src.evaluate import evaluate_classification_model, print_feature_importance

def main():
    # 1. Setup Directories
    create_directories()
    
    # 2. Generate/Load Data
    data_path = os.path.join('data', 'churn_data.csv')
    generate_synthetic_data(data_path)
    
    print("Loading data...")
    df = load_data(data_path)
    print(f"Data Loaded: {df.shape[0]} rows, {df.shape[1]} columns.")
    
    # 3. Preprocess Data
    print("\nPreprocessing data...")
    X, y, scaler, feature_names = preprocess_data(df, target_col='Churn')
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"Train set: {X_train.shape[0]} samples. Test set: {X_test.shape[0]} samples.")
    
    # 4. Train Models
    print("\nTraining models...")
    models = {
        'Logistic Regression': train_logistic_regression(X_train, y_train),
        'Decision Tree': train_decision_tree(X_train, y_train),
        'Random Forest': train_random_forest(X_train, y_train)
    }
    
    # 5. Evaluate and Compare Models
    print("\nEvaluating models...")
    reports_dir = 'reports'
    results = {}
    
    for name, model in models.items():
        print(f"Evaluating {name}...")
        metrics = evaluate_classification_model(model, X_test, y_test, name, reports_dir)
        results[name] = metrics
        
        # 6. Feature Importance (Decision Tree & Random Forest)
        if name in ['Decision Tree', 'Random Forest']:
            print_feature_importance(model, feature_names, name)
            
    # Print results summary
    results_df = pd.DataFrame(results).T
    print("\nModel Comparison Summary:")
    print(results_df.to_string())
    
    # Save metrics comparison to reports
    results_df.to_csv(os.path.join(reports_dir, 'model_comparison.csv'))
    
    # 7. Save Best Model
    best_model_name = results_df['F1 Score'].idxmax()
    best_model = models[best_model_name]
    best_model_path = os.path.join('models', 'best_model.pkl')
    save_model(best_model, best_model_path)
    print(f"\nBest model ({best_model_name}) saved to {best_model_path} with F1-Score of {results_df.loc[best_model_name, 'F1 Score']:.4f}")

if __name__ == '__main__':
    main()
