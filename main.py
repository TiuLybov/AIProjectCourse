import pandas as pd

from preprocessor import Preprocessor

df = pd.read_csv(r'C:\Users\OMEN\Downloads\BikeData.csv')

preprocessor = Preprocessor(df)
preprocessor.add_hours_interval_feature()
preprocessor.encode_categorical_features()

print(preprocessor.means())
print(df.head())
print(preprocessor.get_df().head())
print('Hello')

