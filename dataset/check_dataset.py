import pandas as pd  # type: ignore[import]

# Load the dataset
df = pd.read_csv("dataset/used_car_dataset_5000_records.csv", sep="\t")

# Display first 5 records
print(df.head())

# Display dataset information
print(df.info())

# Display number of rows and columns
print("Dataset Shape:", df.shape)

# Check missing values
print(df.isnull().sum())
# Check duplicate records
print("Duplicate Records:")
print(df.duplicated().sum())
# Separate input and output

X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

print("Input Data:")
print(X.head())

print("\nOutput Data:")
print(y.head())

print("\nInput Shape:", X.shape)
print("Output Shape:", y.shape)