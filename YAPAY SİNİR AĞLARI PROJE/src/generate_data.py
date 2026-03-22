import pandas as pd
import numpy as np
import os

def generate_data():
    np.random.seed(42)
    n_samples = 600  # Increased sample size
    
    # Generate synthetic features
    # Model Year: 70-82 (Classic) + 00-25 (Modern)
    classic_years = np.random.randint(70, 83, int(n_samples * 0.4))
    modern_years = np.random.randint(2000, 2026, int(n_samples * 0.6))
    model_years = np.concatenate([classic_years, modern_years])
    np.random.shuffle(model_years)
    
    data = {
        'cylinders': np.random.choice([3, 4, 6, 8], n_samples, p=[0.1, 0.4, 0.3, 0.2]),
        'displacement': np.random.uniform(68, 500, n_samples),
        'horsepower': np.random.uniform(50, 400, n_samples),
        'weight': np.random.uniform(1800, 5500, n_samples),
        'acceleration': np.random.uniform(3, 25, n_samples),
        'model_year': model_years,
        'origin': np.random.randint(1, 4, n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Adjust physics based on era
    # Modern cars (>= 2000) have better efficiency for same weight/hp
    years_for_formula = df['model_year'].copy()
    # Normalize year for calculation: 70->70, 2000->100, 2025->125
    years_for_formula = np.where(years_for_formula >= 2000, years_for_formula - 1900, years_for_formula)
    
    # MPG Logic
    base_mpg = 45
    weight_factor = -0.006 * df['weight']
    hp_factor = -0.04 * df['horsepower']
    disp_factor = -0.03 * df['displacement']
    acc_factor = 0.2 * df['acceleration']
    tech_factor = 0.5 * (years_for_formula - 70) 
    cyl_factor = -1.5 * (df['cylinders'] - 4)

    mpg = base_mpg + weight_factor + hp_factor + disp_factor + acc_factor + tech_factor + cyl_factor
    origin_bonus = (df['origin'] - 1) * 1.5
    mpg += origin_bonus
    mpg += np.random.normal(0, 2.5, n_samples)
    mpg = np.clip(mpg, 5, 80)
    
    df['mpg'] = np.round(mpg, 1)

    # Price Logic (Approximate)
    # Year factor: Normalize 00-25 to 100-125 for price calc
    year_val = (df['model_year'])
    year_val = np.where(year_val < 50, year_val + 100, year_val) # Safety check, though logic above handles it
    # Use the normalized 'years_for_formula' logic
    # 70s car -> 70. 2025 -> 125.
    
    price_base = 5000
    # Exponential growth for year? Or just strong linear.
    # New cars are expensive. Classics are cheap (unless restored, but let's assume market price for used)
    # Actually, let's model current market value.
    # 70s car: Low value (~5k) unless rare.
    # 2024 car: High value (~40k).
    
    price_year_factor = (years_for_formula - 70) * 800 
    price_hp_factor = df['horsepower'] * 120 
    price_cyl_factor = df['cylinders'] * 1500 
    price_origin_factor = (df['origin'] - 1) * 2000 
    
    price = price_base + price_year_factor + price_hp_factor + price_cyl_factor + price_origin_factor
    price += np.random.normal(0, 4000, n_samples)
    price = np.clip(price, 3000, 150000)
    
    df['price'] = np.round(price, 0)
    
    # Formatting
    for col in ['displacement', 'horsepower', 'weight', 'acceleration']:
        df[col] = np.round(df[col], 1)
        
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/auto_mpg.csv', index=False)
    print("Generated data with PRICE at data/auto_mpg.csv")

if __name__ == "__main__":
    generate_data()
