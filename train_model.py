# train_model.py
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
import joblib
import warnings
warnings.filterwarnings('ignore')
import os

class LaptopPricePredictor:
    def __init__(self):
        self.model = None
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_names = []
        
    def generate_comprehensive_dataset(self, n_samples=50000):
        """Generate a comprehensive laptop dataset with realistic pricing"""
        print(f"Generating {n_samples} laptop samples...")
        np.random.seed(42)
        
        # Expanded feature options
        brands = ['Dell', 'HP', 'Lenovo', 'Apple', 'Asus', 'Acer', 'MSI', 'Samsung', 
                 'Toshiba', 'Sony', 'Microsoft', 'Razer', 'LG', 'Huawei', 'Xiaomi']
        
        processors = {
            'Intel': ['i3-1115G4', 'i5-1135G7', 'i5-1240P', 'i7-1165G7', 'i7-1260P', 
                     'i7-12700H', 'i9-12900H', 'i9-13900HX'],
            'AMD': ['Ryzen3-5300U', 'Ryzen5-5500U', 'Ryzen5-6600H', 'Ryzen7-5800H', 
                   'Ryzen7-6800H', 'Ryzen9-5900HX', 'Ryzen9-6900HX']
        }
        
        graphics_cards = {
            'Integrated': ['Intel Iris Xe', 'AMD Radeon Graphics'],
            'Entry': ['NVIDIA GTX 1650', 'NVIDIA RTX 2050', 'AMD RX 5500M'],
            'Mid': ['NVIDIA RTX 3050', 'NVIDIA RTX 3060', 'AMD RX 6600M'],
            'High': ['NVIDIA RTX 4070', 'NVIDIA RTX 4080', 'AMD RX 6800M']
        }
        
        storage_types = ['HDD', 'SSD', 'NVMe SSD']
        conditions = ['New', 'Refurbished', 'Used - Like New', 'Used - Good', 'Used - Fair']
        screen_resolutions = ['1366x768', '1920x1080', '2560x1440', '3840x2160']
        screen_technologies = ['IPS', 'TN', 'OLED', 'Mini-LED']
        
        data = []
        
        for i in range(n_samples):
            # Basic features
            brand = np.random.choice(brands)
            
            # Processor selection with brand correlation
            if brand == 'Apple':
                processor = f"M{np.random.choice(['1', '2', '3'])}"
                processor_brand = 'Apple'
            else:
                processor_brand = np.random.choice(['Intel', 'AMD'])
                processor = np.random.choice(processors[processor_brand])
            
            # RAM with realistic distributions
            ram_options = [4, 8, 16, 32, 64]
            ram_weights = [0.1, 0.4, 0.3, 0.15, 0.05]
            ram_gb = np.random.choice(ram_options, p=ram_weights)
            
            # Storage with realistic combinations
            storage_options = [
                (256, 'SSD'), (512, 'SSD'), (1024, 'SSD'), 
                (1024, 'HDD'), (2048, 'HDD'), (1024, 'NVMe SSD'), 
                (2048, 'NVMe SSD'), (4096, 'NVMe SSD')
            ]
            storage_gb, storage_type = storage_options[np.random.randint(0, len(storage_options))]
            
            # Screen features
            screen_size = np.random.uniform(13, 17.3)
            screen_resolution = np.random.choice(screen_resolutions, p=[0.2, 0.6, 0.15, 0.05])
            screen_tech = np.random.choice(screen_technologies, p=[0.5, 0.3, 0.15, 0.05])
            
            # Graphics card with correlation to processor and brand - FIXED VERSION
            if processor_brand == 'Apple':
                graphics = 'Apple GPU'
            elif 'i3' in processor or 'Ryzen3' in processor:
                graphics = np.random.choice(graphics_cards['Integrated'])
            elif 'i5' in processor or 'Ryzen5' in processor:
                # For i5/Ryzen5: 40% Entry, 60% Integrated
                graphics_choice = np.random.choice(['Entry', 'Integrated'], p=[0.4, 0.6])
                graphics = np.random.choice(graphics_cards[graphics_choice])
            elif 'i7' in processor or 'Ryzen7' in processor:
                # For i7/Ryzen7: 30% Entry, 70% Mid
                graphics_choice = np.random.choice(['Entry', 'Mid'], p=[0.3, 0.7])
                graphics = np.random.choice(graphics_cards[graphics_choice])
            else:  # i9 or Ryzen9
                # For i9/Ryzen9: 40% Mid, 60% High
                graphics_choice = np.random.choice(['Mid', 'High'], p=[0.4, 0.6])
                graphics = np.random.choice(graphics_cards[graphics_choice])
            
            # Condition with realistic distribution
            condition = np.random.choice(conditions, p=[0.3, 0.2, 0.25, 0.15, 0.1])
            
            # Age based on condition
            if condition == 'New':
                age_years = 0
            elif condition == 'Refurbished':
                age_years = np.random.randint(1, 3)
            else:
                age_years = np.random.randint(1, 6)
            
            # Additional features
            weight = np.random.uniform(1.0, 3.5)
            battery_life = np.random.uniform(4, 16)
            has_touchscreen = np.random.choice([0, 1], p=[0.7, 0.3])
            has_backlit_keyboard = np.random.choice([0, 1], p=[0.4, 0.6])
            
            data.append({
                'brand': brand,
                'processor': processor,
                'ram_gb': ram_gb,
                'storage_gb': storage_gb,
                'storage_type': storage_type,
                'screen_size': round(screen_size, 1),
                'screen_resolution': screen_resolution,
                'screen_technology': screen_tech,
                'graphics': graphics,
                'condition': condition,
                'age_years': age_years,
                'weight_kg': round(weight, 1),
                'battery_life_hrs': round(battery_life, 1),
                'has_touchscreen': has_touchscreen,
                'has_backlit_keyboard': has_backlit_keyboard
            })
        
        df = pd.DataFrame(data)
        
        # Generate realistic prices
        df['price'] = self.calculate_realistic_prices(df)
        
        return df
    
    def calculate_realistic_prices(self, df):
        """Calculate realistic prices based on features"""
        prices = []
        
        # Base prices by brand (in INR)
        base_prices = {
            'Apple': 80000, 'Dell': 45000, 'HP': 42000, 'Lenovo': 40000,
            'Asus': 38000, 'Acer': 35000, 'MSI': 50000, 'Samsung': 45000,
            'Toshiba': 35000, 'Sony': 60000, 'Microsoft': 70000, 'Razer': 90000,
            'LG': 50000, 'Huawei': 45000, 'Xiaomi': 35000
        }
        
        # Processor multipliers
        processor_multipliers = {
            'M1': 1.2, 'M2': 1.5, 'M3': 1.8,
            'i3-1115G4': 0.8, 'i5-1135G7': 1.0, 'i5-1240P': 1.1,
            'i7-1165G7': 1.3, 'i7-1260P': 1.4, 'i7-12700H': 1.6,
            'i9-12900H': 2.0, 'i9-13900HX': 2.5,
            'Ryzen3-5300U': 0.8, 'Ryzen5-5500U': 1.0, 'Ryzen5-6600H': 1.1,
            'Ryzen7-5800H': 1.4, 'Ryzen7-6800H': 1.6, 'Ryzen9-5900HX': 2.0,
            'Ryzen9-6900HX': 2.3
        }
        
        # Graphics multipliers
        graphics_multipliers = {
            'Intel Iris Xe': 1.0, 'AMD Radeon Graphics': 1.0, 'Apple GPU': 1.2,
            'NVIDIA GTX 1650': 1.3, 'NVIDIA RTX 2050': 1.4, 'AMD RX 5500M': 1.3,
            'NVIDIA RTX 3050': 1.6, 'NVIDIA RTX 3060': 1.8, 'AMD RX 6600M': 1.7,
            'NVIDIA RTX 4070': 2.2, 'NVIDIA RTX 4080': 2.8, 'AMD RX 6800M': 2.3
        }
        
        # Storage type multipliers
        storage_multipliers = {'HDD': 1.0, 'SSD': 1.2, 'NVMe SSD': 1.4}
        
        # Condition multipliers
        condition_multipliers = {
            'New': 1.0, 'Refurbished': 0.7, 'Used - Like New': 0.6,
            'Used - Good': 0.5, 'Used - Fair': 0.4
        }
        
        # Screen resolution multipliers
        resolution_multipliers = {
            '1366x768': 1.0, '1920x1080': 1.1, '2560x1440': 1.3, '3840x2160': 1.6
        }
        
        # Screen technology multipliers
        tech_multipliers = {'TN': 1.0, 'IPS': 1.1, 'OLED': 1.4, 'Mini-LED': 1.5}
        
        for _, row in df.iterrows():
            price = base_prices[row['brand']]
            
            # Apply multipliers
            price *= processor_multipliers.get(row['processor'], 1.0)
            price *= (row['ram_gb'] / 8) * 1.1  # RAM impact
            price *= (row['storage_gb'] / 512) * 1.05  # Storage size impact
            price *= storage_multipliers.get(row['storage_type'], 1.0)
            price *= graphics_multipliers.get(row['graphics'], 1.0)
            price *= condition_multipliers.get(row['condition'], 1.0)
            price *= (1 - row['age_years'] * 0.12)  # Age depreciation
            price *= resolution_multipliers.get(row['screen_resolution'], 1.0)
            price *= tech_multipliers.get(row['screen_technology'], 1.0)
            price *= (row['screen_size'] / 15.6) * 1.05  # Screen size impact
            
            # Additional features
            if row['has_touchscreen']:
                price *= 1.15
            if row['has_backlit_keyboard']:
                price *= 1.05
            if row['battery_life_hrs'] > 10:
                price *= 1.08
            if row['weight_kg'] < 1.5:
                price *= 1.1  # Premium for lightweight
            
            # Add random variation (±15%)
            price *= np.random.uniform(0.85, 1.15)
            
            # Ensure realistic minimum price
            price = max(20000, price)
            
            # Round to nearest 500
            prices.append(round(price / 500) * 500)
        
        return prices
    
    def preprocess_data(self, df):
        """Preprocess the data for training"""
        print("Preprocessing data...")
        
        # Handle categorical variables
        categorical_columns = [
            'brand', 'processor', 'storage_type', 'graphics', 
            'condition', 'screen_resolution', 'screen_technology'
        ]
        
        for col in categorical_columns:
            if col in df.columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
        
        # Select features for training
        feature_columns = [
            'brand', 'processor', 'ram_gb', 'storage_gb', 'storage_type',
            'screen_size', 'graphics', 'condition', 'age_years',
            'screen_resolution', 'screen_technology', 'weight_kg',
            'battery_life_hrs', 'has_touchscreen', 'has_backlit_keyboard'
        ]
        
        # Ensure all columns exist
        available_features = [col for col in feature_columns if col in df.columns]
        self.feature_names = available_features
        
        X = df[available_features]
        y = df['price']
        
        return X, y
    
    def train_model(self, X, y):
        """Train the Random Forest model"""
        print("Training model...")
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train Random Forest with hyperparameters
        self.model = RandomForestRegressor(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            bootstrap=True,
            random_state=42,
            n_jobs=-1
        )
        
        self.model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        
        # Calculate metrics
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        # Cross-validation
        cv_scores = cross_val_score(self.model, X, y, cv=5, scoring='r2')
        
        print("\n" + "="*50)
        print("MODEL PERFORMANCE METRICS")
        print("="*50)
        print(f"Mean Absolute Error: ₹{mae:,.2f}")
        print(f"Root Mean Squared Error: ₹{rmse:,.2f}")
        print(f"R² Score: {r2:.4f}")
        print(f"Cross-Validation R²: {cv_scores.mean():.4f} (±{cv_scores.std() * 2:.4f})")
        print("="*50)
        
        return X_test, y_test, y_pred
    
    def analyze_model(self, X, y):
        """Analyze model performance and feature importance"""
        print("\nAnalyzing model...")
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\nTOP 10 FEATURE IMPORTANCE:")
        print("-" * 30)
        for i, row in feature_importance.head(10).iterrows():
            print(f"{row['feature']:25} {row['importance']:.4f}")
        
        return feature_importance
    
    def save_model(self, filename='laptop_price_model.joblib'):
        """Save the trained model and encoders"""
        model_data = {
            'model': self.model,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names,
            'model_info': {
                'training_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
                'n_features': len(self.feature_names),
                'feature_names': self.feature_names
            }
        }
        
        joblib.dump(model_data, filename)
        joblib.dump(self.label_encoders, 'label_encoders.joblib')
        
        print(f"\nModel saved as '{filename}'")
        print("Label encoders saved as 'label_encoders.joblib'")
    
    def load_model(self, filename='laptop_price_model.joblib'):
        """Load a trained model"""
        try:
            model_data = joblib.load(filename)
            self.model = model_data['model']
            self.label_encoders = model_data['label_encoders']
            self.feature_names = model_data['feature_names']
            print("Model loaded successfully!")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def predict_price(self, features):
        """Predict price for new features"""
        if self.model is None:
            raise ValueError("Model not trained. Please train or load a model first.")
        
        # Convert features to DataFrame
        input_df = pd.DataFrame([features])
        
        # Encode categorical variables
        for col, encoder in self.label_encoders.items():
            if col in input_df.columns:
                # Handle unseen labels
                input_df[col] = input_df[col].apply(
                    lambda x: x if str(x) in encoder.classes_ else encoder.classes_[0]
                )
                input_df[col] = encoder.transform(input_df[col].astype(str))
        
        # Ensure correct column order
        input_df = input_df[self.feature_names]
        
        # Make prediction
        prediction = self.model.predict(input_df)[0]
        
        return prediction

def main():
    """Main function to train the model"""
    print("🚀 LAPTOP PRICE PREDICTION MODEL TRAINING")
    print("=" * 50)
    
    # Initialize predictor
    predictor = LaptopPricePredictor()
    
    # Generate dataset - start with smaller sample for testing
    try:
        df = predictor.generate_comprehensive_dataset(n_samples=1000)  # Start with 1000
        print("✅ Dataset generated successfully!")
    except Exception as e:
        print(f"❌ Error generating dataset: {e}")
        # Fallback to smaller, simpler dataset
        print("Trying with smaller dataset...")
        return generate_simple_dataset()
    
    print(f"\nDataset Overview:")
    print(f"Total samples: {len(df):,}")
    print(f"Features: {len(df.columns)}")
    print(f"Price range: ₹{df['price'].min():,} - ₹{df['price'].max():,}")
    print(f"Average price: ₹{df['price'].mean():,.2f}")
    
    print("\nDataset Sample:")
    print(df.head(3))
    
    # Preprocess data
    X, y = predictor.preprocess_data(df)
    
    # Train model
    X_test, y_test, y_pred = predictor.train_model(X, y)
    
    # Analyze model
    feature_importance = predictor.analyze_model(X, y)
    
    # Save model
    predictor.save_model()
    
    # Test prediction with sample data
    print("\n" + "="*50)
    print("SAMPLE PREDICTION TEST")
    print("="*50)
    
    sample_features = {
        'brand': 'Dell',
        'processor': 'i5-1240P',
        'ram_gb': 16,
        'storage_gb': 512,
        'storage_type': 'SSD',
        'screen_size': 15.6,
        'graphics': 'NVIDIA RTX 3050',
        'condition': 'New',
        'age_years': 0,
        'screen_resolution': '1920x1080',
        'screen_technology': 'IPS',
        'weight_kg': 1.8,
        'battery_life_hrs': 8.5,
        'has_touchscreen': 0,
        'has_backlit_keyboard': 1
    }
    
    try:
        predicted_price = predictor.predict_price(sample_features)
        print(f"Sample prediction for Dell laptop:")
        for key, value in sample_features.items():
            print(f"  {key}: {value}")
        print(f"Predicted Price: ₹{predicted_price:,.2f}")
    except Exception as e:
        print(f"Prediction test failed: {e}")
    
    print("\n" + "="*50)
    print("TRAINING COMPLETED SUCCESSFULLY! 🎉")
    print("="*50)
    
    # Save dataset for reference
    df.to_csv('laptop_dataset.csv', index=False)
    print("Dataset saved as 'laptop_dataset.csv'")

def generate_simple_dataset():
    """Fallback function to generate a simple dataset if the main one fails"""
    print("Generating simple dataset as fallback...")
    
    np.random.seed(42)
    n_samples = 1000
    
    # Simple features
    brands = ['Dell', 'HP', 'Lenovo', 'Apple', 'Asus']
    processors = ['i3', 'i5', 'i7', 'i9', 'Ryzen5', 'Ryzen7']
    rams = [4, 8, 16, 32]
    storages = [256, 512, 1024]
    storage_types = ['HDD', 'SSD']
    graphics = ['Integrated', 'GTX1650', 'RTX3050', 'RTX4060']
    conditions = ['New', 'Refurbished', 'Used']
    
    data = []
    for i in range(n_samples):
        brand = np.random.choice(brands)
        processor = np.random.choice(processors)
        ram = np.random.choice(rams)
        storage = np.random.choice(storages)
        storage_type = np.random.choice(storage_types)
        screen_size = np.random.uniform(13, 17)
        graphic = np.random.choice(graphics)
        condition = np.random.choice(conditions)
        age = np.random.randint(0, 5)
        
        # Simple price calculation
        base_price = 40000
        price = base_price
        
        # Brand multiplier
        brand_mult = {'Apple': 1.8, 'Dell': 1.2, 'HP': 1.1, 'Lenovo': 1.0, 'Asus': 1.05}
        price *= brand_mult.get(brand, 1.0)
        
        # Processor multiplier
        proc_mult = {'i3': 0.8, 'i5': 1.0, 'i7': 1.4, 'i9': 2.0, 'Ryzen5': 1.0, 'Ryzen7': 1.3}
        price *= proc_mult.get(processor, 1.0)
        
        # RAM multiplier
        price *= (ram / 8) * 1.2
        
        # Storage multiplier
        price *= (storage / 512) * 1.1
        if storage_type == 'SSD':
            price *= 1.2
        
        # Graphics multiplier
        graphics_mult = {'Integrated': 0.8, 'GTX1650': 1.3, 'RTX3050': 1.6, 'RTX4060': 2.0}
        price *= graphics_mult.get(graphic, 1.0)
        
        # Condition multiplier
        condition_mult = {'New': 1.0, 'Refurbished': 0.7, 'Used': 0.5}
        price *= condition_mult.get(condition, 1.0)
        
        # Age depreciation
        price *= (1 - age * 0.15)
        
        # Random variation
        price *= np.random.uniform(0.9, 1.1)
        price = max(15000, price)
        
        data.append({
            'brand': brand,
            'processor': processor,
            'ram_gb': ram,
            'storage_gb': storage,
            'storage_type': storage_type,
            'screen_size': round(screen_size, 1),
            'graphics': graphic,
            'condition': condition,
            'age_years': age,
            'price': round(price, -2)  # Round to nearest 100
        })
    
    df = pd.DataFrame(data)
    df.to_csv('laptop_dataset_simple.csv', index=False)
    print("Simple dataset saved as 'laptop_dataset_simple.csv'")
    return df

if __name__ == "__main__":
    main()