# download_real_data.py
import pandas as pd
import numpy as np
import requests
import os
from io import StringIO

def download_laptop_dataset():
    """Download a real laptop dataset from online sources"""
    
    # Try to download from various sources
    urls = [
        "https://raw.githubusercontent.com/amankharwal/Website-data/master/laptop_data.csv",
        "https://raw.githubusercontent.com/codebasics/py/master/ML/9_decision_tree/Exercise/titanic.csv"
    ]
    
    for url in urls:
        try:
            print(f"Trying to download from: {url}")
            response = requests.get(url)
            response.raise_for_status()
            
            # Try to read as CSV
            df = pd.read_csv(StringIO(response.text))
            print(f"✅ Successfully downloaded dataset with {len(df)} rows and {len(df.columns)} columns")
            
            # Basic cleaning
            df = clean_dataset(df)
            
            # Save locally
            df.to_csv('laptop_dataset_real.csv', index=False)
            print("Dataset saved as 'laptop_dataset_real.csv'")
            return df
            
        except Exception as e:
            print(f"Failed to download from {url}: {e}")
            continue
    
    print("❌ Could not download any dataset. Using generated data instead.")
    return None

def clean_dataset(df):
    """Clean and prepare the dataset"""
    # Remove duplicates
    df = df.drop_duplicates()
    
    # Handle missing values
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    for col in numeric_columns:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())
    
    # Remove columns with too many missing values
    threshold = len(df) * 0.5  # 50% threshold
    df = df.dropna(axis=1, thresh=threshold)
    
    print(f"Dataset cleaned. Final shape: {df.shape}")
    return df

if __name__ == "__main__":
    download_laptop_dataset()