# analyze_data.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from train_model import LaptopPricePredictor

def analyze_dataset():
    """Analyze the generated laptop dataset"""
    
    # Load or generate dataset
    try:
        df = pd.read_csv('laptop_dataset.csv')
        print("Loaded existing dataset")
    except:
        print("Generating new dataset...")
        predictor = LaptopPricePredictor()
        df = predictor.generate_comprehensive_dataset(n_samples=50000)
        df.to_csv('laptop_dataset.csv', index=False)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    # Basic statistics
    print("\n📊 BASIC STATISTICS:")
    print("=" * 40)
    print(df.describe())
    
    # Price distribution by brand
    plt.figure(figsize=(15, 10))
    
    # Plot 1: Price distribution
    plt.subplot(2, 2, 1)
    plt.hist(df['price'], bins=50, edgecolor='black', alpha=0.7)
    plt.title('Laptop Price Distribution')
    plt.xlabel('Price (₹)')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Average price by brand
    plt.subplot(2, 2, 2)
    brand_prices = df.groupby('brand')['price'].mean().sort_values(ascending=False)
    brand_prices.plot(kind='bar', color='skyblue')
    plt.title('Average Price by Brand')
    plt.xlabel('Brand')
    plt.ylabel('Average Price (₹)')
    plt.xticks(rotation=45)
    
    # Plot 3: Price by RAM
    plt.subplot(2, 2, 3)
    ram_prices = df.groupby('ram_gb')['price'].mean()
    ram_prices.plot(kind='line', marker='o', color='green')
    plt.title('Price vs RAM Size')
    plt.xlabel('RAM (GB)')
    plt.ylabel('Average Price (₹)')
    plt.grid(True, alpha=0.3)
    
    # Plot 4: Price by condition
    plt.subplot(2, 2, 4)
    condition_prices = df.groupby('condition')['price'].mean().sort_values(ascending=False)
    condition_prices.plot(kind='bar', color='orange')
    plt.title('Average Price by Condition')
    plt.xlabel('Condition')
    plt.ylabel('Average Price (₹)')
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.savefig('laptop_data_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Correlation analysis
    print("\n🔍 CORRELATION ANALYSIS:")
    print("=" * 40)
    
    # Select numerical columns for correlation
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    correlation_with_price = df[numerical_cols].corr()['price'].sort_values(ascending=False)
    
    print("Correlation with Price:")
    for feature, corr in correlation_with_price.items():
        if feature != 'price':
            print(f"{feature:20} {corr:7.3f}")
    
    # Brand analysis
    print("\n🏷️ BRAND ANALYSIS:")
    print("=" * 40)
    brand_stats = df.groupby('brand').agg({
        'price': ['count', 'mean', 'min', 'max'],
        'ram_gb': 'mean',
        'storage_gb': 'mean'
    }).round(2)
    
    print(brand_stats)
    
    # Save detailed analysis
    with open('dataset_analysis.txt', 'w') as f:
        f.write("LAPTOP DATASET ANALYSIS REPORT\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Total samples: {len(df):,}\n")
        f.write(f"Date generated: {pd.Timestamp.now()}\n\n")
        
        f.write("PRICE STATISTICS:\n")
        f.write(f"Minimum price: ₹{df['price'].min():,}\n")
        f.write(f"Maximum price: ₹{df['price'].max():,}\n")
        f.write(f"Average price: ₹{df['price'].mean():,.2f}\n")
        f.write(f"Median price: ₹{df['price'].median():,.2f}\n\n")
        
        f.write("BRAND DISTRIBUTION:\n")
        brand_counts = df['brand'].value_counts()
        for brand, count in brand_counts.items():
            f.write(f"{brand:15} {count:5,} samples\n")

if __name__ == "__main__":
    analyze_dataset()