# =========================================================
# CUSTOMER SALES ANALYSIS PROJECT
# SPPU MCA FINAL PROJECT
# =========================================================

# -----------------------------
# IMPORT LIBRARIES
# -----------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

plt.switch_backend('TkAgg')
# -----------------------------
# LOAD DATASETS
# -----------------------------
sales_df = pd.read_csv("sales_data.csv")
customer_df = pd.read_csv("customer_data.csv")
churn_df = pd.read_csv("customer_data.csv")

# -----------------------------
# DISPLAY FIRST 5 ROWS
# -----------------------------
print("\n===== SALES DATA =====")
print(sales_df.head())

print("\n===== CUSTOMER DATA =====")
print(customer_df.head())

print("\n===== CHURN DATA =====")
print(churn_df.head())

# -----------------------------
# CHECK DATA INFORMATION
# -----------------------------
print("\n===== SALES DATA INFO =====")
print(sales_df.info())

print("\n===== MISSING VALUES =====")
print(sales_df.isnull().sum())

# -----------------------------
# DATA CLEANING
# -----------------------------

# Convert Date column into datetime
sales_df['Date'] = pd.to_datetime(sales_df['Date'])

# Remove duplicate rows
sales_df.drop_duplicates(inplace=True)

# Fill missing values if any
sales_df.fillna(0, inplace=True)

# Create Total Sales column
sales_df['Total_Sales'] = sales_df['Quantity'] * sales_df['Price']

# Convert Product names to uppercase
sales_df['Product'] = sales_df['Product'].str.upper()

# -----------------------------
# EXTRACT DATE PARTS
# -----------------------------
sales_df['Year'] = sales_df['Date'].dt.year
sales_df['Month'] = sales_df['Date'].dt.month
sales_df['Day'] = sales_df['Date'].dt.day

# Rename columns for merging
customer_df.rename(columns={'customerID': 'Customer_ID'}, inplace=True)

churn_df.rename(columns={'customerID': 'Customer_ID'}, inplace=True)

# Merge sales and customer data
merged_df = pd.merge(
    sales_df,
    customer_df,
    on='Customer_ID',
    how='left'
)

# Merge churn data
merged_df = pd.merge(
    merged_df,
    churn_df,
    on='Customer_ID',
    how='left'
)

print("\n===== MERGED DATA =====")
print(merged_df.head())

# =========================================================
# CUSTOMER ANALYSIS
# =========================================================

# -----------------------------
# TOP CUSTOMERS
# -----------------------------
top_customers = merged_df.groupby(
    'Customer_ID'
)['Total_Sales'].sum().sort_values(ascending=False)

print("\n===== TOP 10 CUSTOMERS =====")
print(top_customers.head(10))

# -----------------------------
# CUSTOMER LIFETIME VALUE
# -----------------------------
clv = merged_df.groupby(
    'Customer_ID'
)['Total_Sales'].sum().reset_index()

clv.columns = ['Customer_ID', 'Lifetime_Value']

print("\n===== CUSTOMER LIFETIME VALUE =====")
print(clv.head())

# =========================================================
# SALES ANALYSIS
# =========================================================

# -----------------------------
# MONTHLY SALES
# -----------------------------
monthly_sales = merged_df.groupby(
    'Month'
)['Total_Sales'].sum()

print("\n===== MONTHLY SALES =====")
print(monthly_sales)

# -----------------------------
# REGION WISE SALES
# -----------------------------
region_sales = merged_df.groupby(
    'Region'
)['Total_Sales'].sum()

print("\n===== REGION SALES =====")
print(region_sales)

# -----------------------------
# PRODUCT SALES
# -----------------------------
product_sales = merged_df.groupby(
    'Product'
)['Total_Sales'].sum().sort_values(ascending=False)

print("\n===== PRODUCT SALES =====")
print(product_sales)

# =========================================================
# MULTIPLE AGGREGATIONS
# =========================================================

agg_result = merged_df.groupby('Region')['Total_Sales'].agg([
    'sum',
    'mean',
    'max',
    'min',
    'count'
])

print("\n===== AGGREGATION RESULTS =====")
print(agg_result)

# =========================================================
# MULTI-CONDITION FILTERING
# =========================================================

filtered_data = merged_df[
    (merged_df['Region'] == 'West') &
    (merged_df['Total_Sales'] > 5000)
]

print("\n===== FILTERED DATA =====")
print(filtered_data.head())

# =========================================================
# PIVOT TABLE
# =========================================================

pivot_table = pd.pivot_table(
    merged_df,
    values='Total_Sales',
    index='Region',
    columns='Product',
    aggfunc='sum',
    fill_value=0
)

print("\n===== PIVOT TABLE =====")
print(pivot_table)

# =========================================================
# CUSTOMER RETENTION ANALYSIS
# =========================================================
print("\n===== ALL COLUMN NAMES =====")
print(merged_df.columns.tolist())
retention = merged_df['Churn_y'].value_counts()

print("\n===== CUSTOMER RETENTION =====")
print(retention)

# =========================================================
# VISUALIZATIONS
# =========================================================

sns.set(style="whitegrid")

# -----------------------------
# 1. BAR CHART - TOP CUSTOMERS
# -----------------------------
plt.figure(figsize=(10,6))

top_customers.head(10).plot(kind='bar')

plt.title("Top 10 Customers by Revenue")
plt.xlabel("Customer Name")
plt.ylabel("Revenue")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# -----------------------------
# 2. LINE CHART - MONTHLY SALES
# -----------------------------
plt.figure(figsize=(10,6))

monthly_sales.plot(
    kind='line',
    marker='o'
)

plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales")

plt.grid(True)

plt.tight_layout()
plt.show()

# -----------------------------
# 3. PIE CHART - REGION SALES
# -----------------------------
plt.figure(figsize=(8,8))

region_sales.plot(
    kind='pie',
    autopct='%1.1f%%'
)

plt.title("Region Wise Sales Distribution")
plt.ylabel("")

plt.tight_layout()
plt.show()

# -----------------------------
# 4. HEATMAP - PIVOT TABLE
# -----------------------------
plt.figure(figsize=(12,6))

sns.heatmap(
    pivot_table,
    annot=True,
    fmt=".0f"
)

plt.title("Region vs Product Sales Heatmap")

plt.tight_layout()
plt.show()

# -----------------------------
# 5. HISTOGRAM - CUSTOMER SALES
# -----------------------------
plt.figure(figsize=(10,6))

plt.hist(
    merged_df['Total_Sales'],
    bins=20
)

plt.title("Customer Purchase Distribution")
plt.xlabel("Total Sales")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()

# =========================================================
# BUSINESS INSIGHTS
# =========================================================

print("\n================================================")
print("CUSTOMER SALES ANALYSIS REPORT")
print("================================================")

print(f"Total Revenue : {merged_df['Total_Sales'].sum():,.2f}")

print(f"Total Customers : {merged_df['Customer_ID'].nunique()}")

print(f"Average Order Value : {merged_df['Total_Sales'].mean():,.2f}")

print(f"Top Customer : {top_customers.idxmax()}")

print(f"Highest Revenue Product : {product_sales.idxmax()}")

print(f"Best Region : {region_sales.idxmax()}")

print("================================================")

# =========================================================
# EXPORT RESULTS
# =========================================================

# Save cleaned dataset
merged_df.to_csv(
    "cleaned_customer_sales_data.csv",
    index=False
)

# Save pivot table
pivot_table.to_csv(
    "pivot_table_report.csv"
)

print("\nFiles Exported Successfully!")

# =========================================================
# END OF PROJECT
# =========================================================