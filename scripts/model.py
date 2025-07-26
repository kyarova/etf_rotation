from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV
import pickle


def prepare_labels(df, return_col, threshold):
    df = df.copy()
    df['label'] = (df[return_col] > threshold).astype(int)
    return df.dropna()


# Original simple model
# def train_model(X_train, y_train, model_path):
#     model = RandomForestClassifier(n_estimators=100, random_state=42)
#     model.fit(X_train, y_train)
#     with open(model_path, 'wb') as f:
#         pickle.dump(model, f)
#     return model


# Hyperparameter tuning and gridsearch
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import GridSearchCV
import pickle

def train_model(X_train, y_train, model_type, model_path):
    if model_type == 'random_forest':
        model = RandomForestClassifier(random_state=42)
        param_grid = {
            'n_estimators': [100],
            'max_depth': [5, 10],
            'min_samples_split': [5],
            'min_samples_leaf': [2],
            'class_weight': ['balanced']
        }
        grid_search = GridSearchCV(model, param_grid, cv=3, scoring='roc_auc', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        best_model = grid_search.best_estimator_
        print(f"Best {model_type} params:", grid_search.best_params_)

    elif model_type == 'gradient_boosting':
        model = GradientBoostingClassifier(random_state=42)
        param_grid = {
            'n_estimators': [100],
            'learning_rate': [0.05, 0.1],
            'max_depth': [3, 5],
            'min_samples_split': [5],
            'min_samples_leaf': [2]
        }
        grid_search = GridSearchCV(model, param_grid, cv=3, scoring='roc_auc', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        best_model = grid_search.best_estimator_
        print(f"Best {model_type} params:", grid_search.best_params_)

    elif model_type == 'logistic_regression':
        model = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
        model.fit(X_train, y_train)
        best_model = model
        print("Trained Logistic Regression model")

    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    with open(model_path, 'wb') as f:
        pickle.dump(best_model, f)

    return best_model


def test_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)

    print(f"Test Accuracy:  {accuracy:.3f}")
    print(f"Test Precision: {precision:.3f}")
    print(f"Test Recall:    {recall:.3f}")
    print(f"Test ROC AUC:   {roc_auc:.3f}")


def predict(model, df, feature_cols):
    return model.predict_proba(df[feature_cols])[:, 1]
