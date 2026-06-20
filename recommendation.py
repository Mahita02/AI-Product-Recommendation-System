import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer

# Load dataset
df = pd.read_csv("dataset.csv")

# Create customer-product matrix
customer_product = pd.crosstab(df["CustomerID"], df["Product"])

# Calculate similarity
similarity = cosine_similarity(customer_product)

similarity_df = pd.DataFrame(
    similarity,
    index=customer_product.index,
    columns=customer_product.index
)

customer = input("Enter Customer ID: ")

if customer in similarity_df.index:
    similar_customers = similarity_df[customer].sort_values(ascending=False)

    print("\nTop Similar Customers:")
    print(similar_customers.head())
else:
    print("Customer not found")