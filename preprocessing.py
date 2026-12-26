from sklearn.preprocessing import StandardScaler

def prepare(df, columns):
    x = df[columns].dropna(axis=1, how='all')
    x = x.loc[:, x.nunique() > 1]
    if x.empty or len(x) < 3:
        raise ValueError('ML requires three rows and a varying numerical feature.')
    return StandardScaler().fit_transform(x.fillna(x.median()))
