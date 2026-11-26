import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

print("===== PANDAS DATA PRE-PROCESSING =====")

# 1. Create sample training dataset
data = {
    "Name": ["Asha", "Rahul", "Priya", "Arun", "Neha",
             "Kiran", "Sneha", "Ravi", "Anu", "Vijay"],
    "Age": [22, 25, 23, 24, 22, 26, 23, 24, 22, 100],
    "Department": ["IT", "HR", "IT", "Finance", "HR",
                   "IT", "Finance", "HR", "IT", "Finance"],
    "Salary": [30000, 35000, 32000, 40000, 28000,
               38000, 42000, 33000, 31000, 200000],
    "Experience": [1, 3, 2, 4, 1, 5, 3, 2, 1, 10]
}

df = pd.DataFrame(data)

print("\n1. Original Dataset")
print(df)

# 2. Check missing values
print("\n2. Missing Values")
print(df.isnull().sum())

# 3. Remove duplicate records
df = df.drop_duplicates()

# 4. Handle outliers using IQR method
print("\n3. Cleaning Outliers")

for column in ["Age", "Salary", "Experience"]:
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    df[column] = df[column].clip(
        lower_limit, upper_limit
    )

print(df)

# 5. Encode categorical features
print("\n4. Encoding Categorical Data")

encoder = LabelEncoder()
df["Department"] = encoder.fit_transform(df["Department"])

print(df)

# 6. Separate features and target
X = df.drop(columns=["Name", "Salary"])
y = df["Salary"]

print("\n5. Features and Target")
print("Features:")
print(X)
print("Target:")
print(y)

# 7. Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n6. Dataset Splitting")
print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)
print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)

# 8. Final result
print("\n===== PRE-PROCESSING COMPLETED SUCCESSFULLY =====")