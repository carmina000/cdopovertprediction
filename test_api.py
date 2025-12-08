import pickle
import numpy as np
import pandas as pd
import warnings
from sklearn.exceptions import DataConversionWarning

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning)

# Define feature names (must match training data)
FEATURE_NAMES = ['Population', 'Average_Income_PHP', 'Unemployment_Rate']

# Test cases with descriptions
test_cases = [
    {"input": [100000, 10000, 30.0], "desc": "High risk inputs"},
    {"input": [50000, 15000, 15.0], "desc": "Medium risk inputs"},
    {"input": [20000, 30000, 8.0], "desc": "Low risk inputs"},
    {"input": [10000, 50000, 5.0], "desc": "Very low risk inputs"},
]

# Load the saved model
with open('models/poverty_model_20251208_012928.pkl', 'rb') as f:
    model_data = pickle.load(f)
    print(f"Model type: {type(model_data)}")
    
    if isinstance(model_data, dict):
        print("Model keys:", model_data.keys())
        
        # Extract the trained model
        if 'model' in model_data:
            model = model_data['model']
            print(f"Loaded Model Type: {type(model)}")

            print("\nTesting model predictions:")
            print("=" * 50)

            for i, test_case in enumerate(test_cases, 1):
                # Create DataFrame with correct feature names
                test_df = pd.DataFrame([test_case["input"]], columns=FEATURE_NAMES)
                
                print(f"\nTest Case {i}: {test_case['desc']}")
                print("-" * 30)
                print(f"Input: {test_case['input']}")
                
                try:
                    # Get prediction (direct value for regression)
                    poverty_rate = model.predict(test_df)[0] * 100  # Convert to percentage
                    
                    # Determine risk level based on poverty rate
                    if poverty_rate >= 40:
                        risk = "Highest Risk Area"
                    elif poverty_rate >= 25:
                        risk = "High Risk Area"
                    elif poverty_rate >= 10:
                        risk = "Moderate Risk Area"
                    else:
                        risk = "Low Risk Area"

                    print(f"Poverty Incidence: {poverty_rate:.2f}%")
                    print(f"Risk Level: {risk}")
                    print("-" * 50)

                except Exception as e:
                    print(f"Prediction error: {str(e)}")
                    print("-" * 50)
        else:
            print("Error: No 'model' key found in the loaded file.")
    else:
        print("Error: Loaded file is not a dictionary format.")