import pandas as pd
from scipy import stats
from scipy.stats import skew, kurtosis

def calculate_detailed_stats(df, numerical_cols):
    """Calculate detailed statistics for numerical columns"""
    if not numerical_cols:
        return pd.DataFrame()

    stats_df = df[numerical_cols].describe().T
    stats_df['variance'] = df[numerical_cols].var()
    stats_df['skewness'] = df[numerical_cols].apply(lambda x: skew(x.dropna()) if x.count() >= 3 and x.nunique() > 1 else float("nan"))
    stats_df['kurtosis'] = df[numerical_cols].apply(lambda x: kurtosis(x.dropna()) if x.count() >= 4 and x.nunique() > 1 else float("nan"))
    stats_df['missing_count'] = df[numerical_cols].isnull().sum()
    stats_df['missing_percentage'] = (stats_df['missing_count'] / len(df)) * 100
    stats_df['zeros_count'] = (df[numerical_cols] == 0).sum()

    return stats_df.round(4)


def calculate_categorical_stats(df, categorical_cols):
    """Calculate statistics for categorical columns"""
    if not categorical_cols:
        return pd.DataFrame()

    stats = []
    for col in categorical_cols:
        value_counts = df[col].value_counts()
        stats.append({
            'column': col,
            'unique_count': df[col].nunique(),
            'most_frequent': value_counts.index[0] if len(value_counts) > 0 else 'N/A',
            'most_frequent_count': value_counts.iloc[0] if len(value_counts) > 0 else 0,
            'most_frequent_percentage': (value_counts.iloc[0] / len(df)) * 100 if len(value_counts) > 0 else 0,
            'missing_count': df[col].isnull().sum(),
            'missing_percentage': (df[col].isnull().sum() / len(df)) * 100
        })

    return pd.DataFrame(stats)


def find_high_correlations(corr_matrix, threshold=0.8):
    """Find highly correlated feature pairs"""
    high_corr_pairs = []
    corr_matrix_abs = corr_matrix.abs()

    for i in range(len(corr_matrix_abs.columns)):
        for j in range(i):
            if corr_matrix_abs.iloc[i, j] > threshold:
                high_corr_pairs.append({
                    'feature1': corr_matrix_abs.columns[i],
                    'feature2': corr_matrix_abs.columns[j],
                    'correlation': corr_matrix.iloc[i, j]
                })

    return high_corr_pairs


def analyze_distributions(df, numerical_cols):
    """Analyze distributions of numerical columns"""
    distributions = {}

    for col in numerical_cols:
        col_data = df[col].dropna()
        if len(col_data) >= 20 and col_data.nunique() > 1:  # Need sufficient data for normality test
            is_normal = stats.normaltest(col_data)[1] > 0.05
        else:
            is_normal = None

        distributions[col] = {
            'is_normal': is_normal,
            'skewness': skew(col_data) if len(col_data) >= 3 and col_data.nunique() > 1 else float("nan"),
            'kurtosis': kurtosis(col_data) if len(col_data) >= 4 and col_data.nunique() > 1 else float("nan")
        }

    return distributions
