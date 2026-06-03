import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
#loading the data
df = pd.read_csv("test.csv", sep=";")
print(f"loaded data {df.shape[0]} rows")
print (list(df.columns))

#turning yes into one, no into zero for sklearn
df["y"] = df["y"].map({"yes": 1, "no": 0})

#dropping any duplicate
before_dup = len(df)
df.drop_duplicates(inplace=True)
print(f"dropped {before_dup - len(df)} duplicate rows")

#replacing unknown values with NaN
df.replace("unknown", np.nan, inplace=True)

#imputing missing values meidan for the numbers, mode for catrgorical)
num_cols = df.select_dtypes(include='number').columns.drop('y')
cat_cols = df.select_dtypes(include='object').columns

for col in num_cols:
    df[col].fillna(df[col].median(), inplace=True)
for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

#clip extreme outliers in balance using the IQR to keep it from skewing the SVM/KNN models, they are sensitive to extremes
Q1, Q3 = df['balance'].quantile(0.25), df['balance'].quantile(0.75)
IQR = Q3 - Q1
df['balance'] = df['balance'].clip(Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)

#dropping the day column, holds no intrinsic, economic meaning, and might result in models finding noise and patterns we dont need if we keep 

df.drop(columns=["day"], inplace=True, errors="ignore")

# discretize age into buckets/categories, bank customer relationships are not linear, and models migth find noise if we keep it as a continuous variable, this way we can capture non-linear relationships better

bins = [0, 30, 50, 100]
labels = ['Young', 'Middle', 'Senior']
df['age'] = pd.cut(df['age'], bins=bins, labels=labels)

#separating features and target variable
X = df.drop(columns=['y'])
y = df['y']

#scale numerics to 0 mean/ 1 var, one-hot encode categoricals, mandatory for svm/knn

num_features = X.select_dtypes(include='number').columns
cat_features = X.select_dtypes(include='object').columns

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), num_features),
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_features)
])

X_processed = preprocessor.fit_transform(X)

final_df = pd.DataFrame(X_processed, columns=preprocessor.get_feature_names_out())
final_df['y'] = y.values
final_df.to_csv('final_gp_cleaned_data.csv', index=False)