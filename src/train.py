import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

def train_logistic_regression(X_train, y_train, random_state=42):
    model = LogisticRegression(random_state=random_state, max_iter=1000)
    model.fit(X_train, y_train)
    return model

def train_decision_tree(X_train, y_train, random_state=42):
    model = DecisionTreeClassifier(random_state=random_state, max_depth=5)
    model.fit(X_train, y_train)
    return model

def train_random_forest(X_train, y_train, random_state=42):
    model = RandomForestClassifier(random_state=random_state, n_estimators=100, max_depth=6)
    model.fit(X_train, y_train)
    return model

def save_model(model, file_path):
    with open(file_path, 'wb') as f:
        pickle.dump(model, f)
