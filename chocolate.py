# ===== [IMPORTS] =====
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ===== [STEP 1 & 2] Load the dataset and drop missing values =====
df = pd.read_csv('flavors_of_cacao.csv')

# The raw headers contain newlines/spaces — rename to clean, predictable names
df.columns = ['company', 'bean_origin', 'ref', 'review_date',
              'cocoa_percent', 'company_location', 'rating',
              'bean_type', 'broad_origin']

# Count missing values BEFORE dropping (for Step 3's bean_type question)
missing_bean_type = df['bean_type'].isnull().sum()

# Drop rows with missing values (Step 2)
df = df.dropna()

# ===== [STEP 3] Exploring the dataset =====
tuple_count        = len(df)                          # how many rows (tuples)
unique_companies   = df['company'].nunique()          # unique company names
reviews_2013       = (df['review_date'] == 2013).sum()  # reviews made in 2013

print("Number of tuples (rows):", tuple_count)
print("Number of unique companies:", unique_companies)
print("Number of reviews in 2013:", reviews_2013)
print("Missing values in bean_type (before dropna):", int(missing_bean_type))

# ===== [STEP 4] Convert cocoa_percent from string to number, histogram of rating =====
# 'cocoa_percent' looks like "63%" (a string). Strip '%' and convert to float.
df['cocoa_percent'] = df['cocoa_percent'].str.replace('%', '', regex=False).astype(float)

plt.figure()
plt.hist(df['rating'], bins=20, color='purple', edgecolor='black')
plt.title('Histogram of Chocolate Bar Ratings')
plt.xlabel('Rating')
plt.ylabel('Frequency')
plt.show()

# ===== [STEP 5] Scatter plot: cocoa percent vs rating =====
plt.figure()
plt.scatter(df['cocoa_percent'], df['rating'], alpha=0.1, color='saddlebrown')
plt.title('Cocoa Percent vs Rating')
plt.xlabel('Cocoa Percent')
plt.ylabel('Rating')
plt.show()

# ===== [STEP 6] Normalize the rating column (min-max scaling to 0..1) =====
r = df['rating']
df['rating_normalized'] = (r - r.min()) / (r.max() - r.min())
print("\nNormalized ratings:")
print(df['rating_normalized'])

# ===== [STEP 7 - Optional] Companies ordered by average score =====
avg_by_company = df.groupby('company')['rating'].mean().sort_values(ascending=False)
print("\nCompanies by average rating:")
print(avg_by_company)

# ===== [STEP 8] Encode the two categorical columns (company + location) =====
from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder(sparse_output=False)
encoded = encoder.fit_transform(df[['company', 'company_location']])
print("\nEncoded shape (rows, one-hot columns):", encoded.shape)