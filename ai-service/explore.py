import pandas as pd

df = pd.read_csv('data/Combined Data.csv')   # change the name if yours differs

print(df.shape)                              # rows and columns
print(df.head())                             # first 5 rows
print(df.columns.tolist())                   # column names
print(df['status'].value_counts())           # how many of each category
print(df.isna().sum())                       # missing values
print(df['statement'].duplicated().sum())    # duplicate texts

df = df.dropna(subset=['statement', 'status'])
print("Rows after dropping missing:", len(df))
print("Real duplicates:", df['statement'].duplicated().sum())

df['words'] = df['statement'].str.split().str.len()
print(df['words'].describe())
print(df.groupby('status')['words'].agg(['mean', 'median']).round(1))

print(df.sample(5, random_state=1)[['statement', 'status']])