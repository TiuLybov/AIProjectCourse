import pandas as pd
import numpy as np


class Preprocessor:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.num_features = [col for col in df.columns if df[col].dtype != 'object' and col != 'Hour']
        self.cat_features = [col for col in df.columns if col not in self.num_features]

    def means(self):
        return self.df[self.num_features].mean()

    def add_hours_interval_feature(self):
        self.df['hours_interval'] = self.df['Hour'].apply(lambda x: 0 if 0 <= x <= 8 else 1)

    #Доп задание - придумать альтернативу
    def set_features(self):
        self.num_features = [col for col in self.df.columns if self.df[col].dtype != 'object' and col != 'Hour']
        self.cat_features = [col for col in self.df.columns if col not in self.num_features]

    #Переписать код, чтобы было заполнение медианой всех num_features
    def fill_nans_values(self):
        self.df['Temperature'] = self.df['Temperature'].fillna(self.df['Temperature'].median())

    #Переписать, сделать через 2 for
    def del_corr_features(self, threshold=0.8):
        corr_matrix = self.df.corr().abs()
        corr_matrix_triu = corr_matrix.where(np.triu(np.ones(corr_matrix.shape)).astype(bool))

        corr_features = []
        for col in corr_matrix_triu.columns:
            if any((corr_matrix_triu[col] > threshold) & (corr_matrix_triu[col] != 1)):
                corr_features.append(col)
        self.df.drop(columns=corr_features, inplace=True)

    def drop_low_var_features(self, threshold):
        vars = self.df[self.num_features].var()
        drop_features = vars[vars < threshold].index.tolist()
        self.df.drop(columns=drop_features, inplace=True)

    def encode_categorical_features(self):
        for col in self.cat_features:
            if len(self.df[col].unique()) <= 5:
                self.df = pd.get_dummies(self.df, columns=[col])
            else:
                encode_col = self.df.groupby(col)['Temperature'].mean()
                self.df[col] = self.df[col].apply(lambda x: encode_col.loc[x])

    def get_df(self):
        return self.df

    #Исправить вывод
    def __str__(self):
        return self.df.head(7)
    #Построить график корреляции по тепловой карте и сохранять в виде png в папку images