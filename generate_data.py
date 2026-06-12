import pandas as pd
import numpy as np

np.random.seed(42)

n = 1000

data = {
    "Price": np.random.randint(200, 10000, n),
    "Discount": np.random.randint(0, 70, n),
    "Seller_Rating": np.round(np.random.uniform(2.5, 5.0, n), 1),
    "Customer_Rating": np.round(np.random.uniform(1.0, 5.0, n), 1),
    "Delivery_Days": np.random.randint(1, 10, n)
}

df = pd.DataFrame(data)

df["Returned"] = (
    (df["Customer_Rating"] < 3.0)
    | (df["Seller_Rating"] < 3.5)
    | (df["Delivery_Days"] > 6)
).astype(int)

df.to_csv("data/ecommerce_returns.csv", index=False)

print("Dataset created successfully!")