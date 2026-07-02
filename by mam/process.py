import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler,MinMaxScaler

df = pd.read_excel("data2.csv.xlsx")

print("original Dataset")
print(df)

print("\nDataset Information")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

df.fillna(df.mean(numeric_only=True), inplace=True)

df.drop_duplicates(inplace=True)

df["Age"] = df["Age"].astype(int)
 
print("\nMean")
print(np.mean(df[["Age","Attendance","Marks"]]))

print("\nStandard Deviation")
print(np.std(df[["Age","Attendance","Marks"]]))

le = LabelEncoder()
df["Gender"] = le.fit_transform(df["Gender"])
df["Department"] = le.fit_transform(df["Department"])

df_standard = df.copy()

standard = StandardScaler()

df_standard[["Age","Attendance","Marks"]] = standard.fit_transform(
    df_standard[["Age","Attendance","Marks"]]
)

print("\nDataset after StandardScaler")
print(df_standard)


df_minmax = df.copy()

minmax = MinMaxScaler()

df_minmax[["Age","Attendance","Marks"]] = minmax.fit_transform(
    df_minmax[["Age","Attendance","Marks"]]
)

print("\nDataset after MinMaxScaler")
print(df_minmax)

# Save Processed Datasets
df_standard.to_excel("standard_scaled.xlsx", index=False)
df_minmax.to_excel("minmax_scaled.xlsx", index=False)

print("\nDatasets Saved Successfully")
