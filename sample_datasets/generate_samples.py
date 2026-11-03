import numpy as np
import pandas as pd
from pathlib import Path

out_dir = Path("C:/Users/mehes/.gemini/antigravity/scratch/automl-intelligence-agent/sample_datasets")
out_dir.mkdir(parents=True, exist_ok=True)
np.random.seed(42)

# 1. Customer Churn Dataset (Binary Classification - 1000 rows)
n = 1000
geos = ['France', 'Germany', 'Spain']
genders = ['Male', 'Female']
contracts = ['Month-to-month', 'One year', 'Two year']
payment_methods = ['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card']

age = np.random.randint(18, 72, size=n)
tenure = np.random.randint(1, 72, size=n)
credit_score = np.random.randint(400, 850, size=n)
balance = np.round(np.where(np.random.rand(n) > 0.3, np.random.uniform(5000, 200000, size=n), 0), 2)
num_products = np.random.choice([1, 2, 3, 4], p=[0.5, 0.45, 0.04, 0.01], size=n)
has_card = np.random.choice([0, 1], p=[0.3, 0.7], size=n)
is_active = np.random.choice([0, 1], p=[0.48, 0.52], size=n)
salary = np.round(np.random.uniform(20000, 150000, size=n), 2)
geo = np.random.choice(geos, size=n)
gender = np.random.choice(genders, size=n)

# Churn log-odds calculation
z = -1.8 + (age - 35) * 0.06 - (tenure) * 0.03 + (geo == 'Germany') * 0.8 - (is_active) * 0.9 + (num_products > 2) * 1.2
p = 1 / (1 + np.exp(-z))
churn = (np.random.rand(n) < p).astype(int)

# Introduce a small realistic missing value percentage
salary_with_nan = salary.astype(object)
nan_idx = np.random.choice(n, size=25, replace=False)
salary_with_nan[nan_idx] = np.nan

churn_df = pd.DataFrame({
    'CustomerID': [15600000 + i for i in range(n)],
    'CreditScore': credit_score,
    'Geography': geo,
    'Gender': gender,
    'Age': age,
    'Tenure': tenure,
    'Balance': balance,
    'NumOfProducts': num_products,
    'HasCrCard': has_card,
    'IsActiveMember': is_active,
    'EstimatedSalary': salary_with_nan,
    'Exited': churn
})
churn_df.to_csv(out_dir / "customer_churn.csv", index=False)
print("Saved customer_churn.csv")

# 2. House Prices Dataset (Regression - 800 rows)
n_house = 800
neighborhoods = ['Downtown', 'Northside', 'WestEnd', 'Suburbs', 'Lakeview', 'OldTown']
sqft = np.random.randint(700, 4500, size=n_house)
bedrooms = np.random.choice([1, 2, 3, 4, 5], p=[0.05, 0.25, 0.45, 0.20, 0.05], size=n_house)
bathrooms = np.random.choice([1, 1.5, 2, 2.5, 3, 3.5], size=n_house)
year_built = np.random.randint(1950, 2024, size=n_house)
garage_cars = np.random.choice([0, 1, 2, 3], p=[0.1, 0.35, 0.45, 0.1], size=n_house)
lot_area = np.random.randint(2000, 15000, size=n_house)
overall_qual = np.random.randint(3, 10, size=n_house)
neighborhood = np.random.choice(neighborhoods, size=n_house)

base_price = (
    sqft * 145 +
    bedrooms * 8000 +
    bathrooms * 12000 +
    (year_built - 1950) * 850 +
    garage_cars * 15000 +
    overall_qual * 18000 +
    (neighborhood == 'Downtown') * 45000 +
    (neighborhood == 'Lakeview') * 65000 -
    (neighborhood == 'OldTown') * 20000 +
    np.random.normal(0, 18000, size=n_house)
)
price = np.round(np.clip(base_price, 85000, 950000), -2)

lot_area_with_nan = lot_area.astype(object)
lot_area_with_nan[np.random.choice(n_house, size=20, replace=False)] = np.nan

house_df = pd.DataFrame({
    'PropertyID': [9000 + i for i in range(n_house)],
    'SquareFeet': sqft,
    'Bedrooms': bedrooms,
    'Bathrooms': bathrooms,
    'YearBuilt': year_built,
    'GarageCars': garage_cars,
    'LotArea': lot_area_with_nan,
    'OverallQual': overall_qual,
    'Neighborhood': neighborhood,
    'SalePrice': price
})
house_df.to_csv(out_dir / "house_prices.csv", index=False)
print("Saved house_prices.csv")

# 3. Heart Disease Dataset (Clinical Classification - 600 rows)
n_heart = 600
age_h = np.random.randint(28, 77, size=n_heart)
sex_h = np.random.choice(['M', 'F'], p=[0.65, 0.35], size=n_heart)
cp_h = np.random.choice(['ATA', 'NAP', 'ASY', 'TA'], p=[0.2, 0.25, 0.45, 0.1], size=n_heart)
resting_bp = np.random.randint(90, 190, size=n_heart)
cholesterol = np.random.randint(120, 400, size=n_heart)
fasting_bs = np.random.choice([0, 1], p=[0.8, 0.2], size=n_heart)
resting_ecg = np.random.choice(['Normal', 'ST', 'LVH'], p=[0.6, 0.2, 0.2], size=n_heart)
max_hr = np.random.randint(70, 202, size=n_heart)
angina = np.random.choice(['Y', 'N'], p=[0.4, 0.6], size=n_heart)
oldpeak = np.round(np.random.exponential(1.0, size=n_heart), 1)

z_h = -2.2 + (age_h - 45) * 0.05 + (sex_h == 'M') * 0.8 + (cp_h == 'ASY') * 1.4 + (angina == 'Y') * 1.1 + oldpeak * 0.6 - (max_hr - 120) * 0.02
p_h = 1 / (1 + np.exp(-z_h))
heart_target = (np.random.rand(n_heart) < p_h).astype(int)

heart_df = pd.DataFrame({
    'PatientID': [1000 + i for i in range(n_heart)],
    'Age': age_h,
    'Sex': sex_h,
    'ChestPainType': cp_h,
    'RestingBP': resting_bp,
    'Cholesterol': cholesterol,
    'FastingBS': fasting_bs,
    'RestingECG': resting_ecg,
    'MaxHR': max_hr,
    'ExerciseAngina': angina,
    'Oldpeak': oldpeak,
    'HeartDisease': heart_target
})
heart_df.to_csv(out_dir / "heart_disease.csv", index=False)
print("Saved heart_disease.csv")

# 4. Wine Quality Dataset (Multiclass / Score Regression - 700 rows)
n_wine = 700
fixed_acid = np.round(np.random.uniform(4.5, 15.0, size=n_wine), 1)
vol_acid = np.round(np.random.uniform(0.12, 1.3, size=n_wine), 2)
citric = np.round(np.random.uniform(0.0, 0.9, size=n_wine), 2)
sugar = np.round(np.random.uniform(0.8, 20.0, size=n_wine), 1)
chlorides = np.round(np.random.uniform(0.01, 0.25, size=n_wine), 3)
density = np.round(np.random.uniform(0.985, 1.003, size=n_wine), 4)
ph = np.round(np.random.uniform(2.8, 3.9, size=n_wine), 2)
sulphates = np.round(np.random.uniform(0.3, 1.8, size=n_wine), 2)
alcohol = np.round(np.random.uniform(8.5, 14.5, size=n_wine), 1)

raw_quality = 5.5 + alcohol * 0.35 + sulphates * 0.8 - vol_acid * 1.5 - chlorides * 2.0 + np.random.normal(0, 0.6, size=n_wine)
quality = np.clip(np.round(raw_quality), 3, 8).astype(int)

wine_df = pd.DataFrame({
    'FixedAcidity': fixed_acid,
    'VolatileAcidity': vol_acid,
    'CitricAcid': citric,
    'ResidualSugar': sugar,
    'Chlorides': chlorides,
    'Density': density,
    'pH': ph,
    'Sulphates': sulphates,
    'Alcohol': alcohol,
    'Quality': quality
})
wine_df.to_csv(out_dir / "wine_quality.csv", index=False)
print("Saved wine_quality.csv")
