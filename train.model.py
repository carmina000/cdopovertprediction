import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize
import pickle
import sys
from pathlib import Path
from datetime import datetime

def load_data(file_path):
    try:
        df = pd.read_csv(file_path, encoding='latin-1')
        print("✅ Dataset loaded successfully.")
        return df
    except Exception as e:
        print(f"🚨 FATAL ERROR: Could not load file '{file_path}'. Error: {e}")
        sys.exit(1)

def preprocess_data(df):
    try:
        df.columns = df.columns.str.strip()
        print("\n🔍 Found these columns in the dataset:")
        for col in df.columns:
            print(f"- '{col}'", end="")
            if col in ['Population', 'Average Income (PHP)', 'Unemployment Rate', 'Poverty Incidence (%)']:
                print("  ✅")
            else:
                print()
                
        required_columns = {
            'Population': 'Population',
            'Average Income (PHP)': 'Average_Income_PHP',
            'Unemployment Rate': 'Unemployment_Rate',
            'Poverty Incidence (%)': 'Poverty_Incidence'
        }
        
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
            
        df = df[list(required_columns.keys())].rename(columns=required_columns)
        df['Population'] = pd.to_numeric(df['Population'].astype(str).str.replace(',', ''), errors='coerce')
        df['Average_Income_PHP'] = pd.to_numeric(df['Average_Income_PHP'].astype(str).str.replace(',', ''), errors='coerce')
        df['Unemployment_Rate'] = pd.to_numeric(df['Unemployment_Rate'].astype(str).str.replace('%', ''), errors='coerce') / 100
        df['Poverty_Incidence'] = pd.to_numeric(df['Poverty_Incidence'].astype(str).str.replace('%', ''), errors='coerce') / 100
        
        if df.isnull().sum().sum() > 0:
            print("\n⚠️  Missing values found. Filling with median...")
            df = df.fillna(df.median(numeric_only=True))
        
        print("\n✅ Data preprocessing completed successfully.")
        return df
    except Exception as e:
        print(f"🚨 Error during preprocessing: {e}")
        sys.exit(1)

def train_model(X, y):
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1
        )
        
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
        print(f"Cross-validation R² scores: {cv_scores}")
        print(f"Mean CV R²: {np.mean(cv_scores):.3f} (±{np.std(cv_scores):.3f})")
        
        model.fit(X_train, y_train)
        return model, X_test, y_test
    except Exception as e:
        print(f"🚨 Error during model training: {e}")
        sys.exit(1)

def evaluate_model(model, X_test, y_test):
    try:
        y_pred = model.predict(X_test)
        
        def get_risk_level(rate):
            if rate >= 0.4: return 3  # Highest Risk
            elif rate >= 0.25: return 2  # High Risk
            elif rate >= 0.1: return 1  # Moderate Risk
            else: return 0  # Low Risk

        y_test_classes = np.array([get_risk_level(x) for x in y_test])
        y_pred_classes = np.array([get_risk_level(x) for x in y_pred])
        
        regression_metrics = {
            'MAE': mean_absolute_error(y_test, y_pred),
            'MSE': mean_squared_error(y_test, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
            'R2': r2_score(y_test, y_pred)
        }
        
        classification_metrics = {
            'Accuracy': accuracy_score(y_test_classes, y_pred_classes),
            'Precision (weighted)': precision_score(y_test_classes, y_pred_classes, average='weighted', zero_division=0),
            'Recall (weighted)': recall_score(y_test_classes, y_pred_classes, average='weighted', zero_division=0),
            'F1 Score (weighted)': f1_score(y_test_classes, y_pred_classes, average='weighted', zero_division=0)
        }
        
        print("\n📊 Model Performance:")
        print("\nRegression Metrics:")
        for name, value in regression_metrics.items():
            print(f"{name}: {value:.4f}")
            
        print("\nClassification Metrics (based on risk levels):")
        for name, value in classification_metrics.items():
            print(f"{name}: {value:.4f}")

        try:
            y_test_bin = label_binarize(y_test_classes, classes=[0, 1, 2, 3])
            n_classes = y_test_bin.shape[1]
            
            y_score = np.zeros((len(y_pred), n_classes))
            for i in range(len(y_pred)):
                risk_level = get_risk_level(y_pred[i])
                y_score[i, risk_level] = 1.0
                
            roc_auc = roc_auc_score(y_test_bin, y_score, multi_class='ovr')
            print(f"\nROC AUC (One-vs-Rest): {roc_auc:.4f}")
            classification_metrics['ROC AUC (OvR)'] = roc_auc
            
        except Exception as e:
            print(f"\n⚠️ Could not calculate ROC AUC: {str(e)}")

        feature_importance = pd.DataFrame({
            'Feature': X_test.columns,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        print("\n🔍 Feature Importance:")
        print(feature_importance)
        
        return {**regression_metrics, **classification_metrics}
        
    except Exception as e:
        print(f"🚨 Error during model evaluation: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

def save_model(model, feature_names):
    try:
        model_dir = Path("models")
        model_dir.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = f"poverty_model_{timestamp}.pkl"
        model_path = model_dir / model_name
        
        model_data = {
            'model': model,
            'feature_names': feature_names,
            'timestamp': timestamp,
            'model_type': 'RandomForestRegressor'
        }
        
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)
            
        print(f"\n💾 Model saved as: {model_path}")
        return model_path
    except Exception as e:
        print(f"🚨 Error saving model: {e}")
        sys.exit(1)

if __name__ == "__main__":
    # File path
    file_path = "Dataset.csv"
    
    # 1. Load data
    df = load_data(file_path)
    
    # 2. Preprocess data
    df = preprocess_data(df)
    
    # 3. Prepare features and target
    X = df[['Population', 'Average_Income_PHP', 'Unemployment_Rate']]
    y = df['Poverty_Incidence']
    
    # 4. Train model
    model, X_test, y_test = train_model(X, y)
    
    # 5. Evaluate model
    metrics = evaluate_model(model, X_test, y_test)
    
    # 6. Save model
    save_model(model, X.columns.tolist())
    
    print("\n✨ Training pipeline completed successfully!")