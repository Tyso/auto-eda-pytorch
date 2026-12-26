def detect_outliers(df, numerical_cols, method='iqr'):
    """Detect outliers using IQR method"""
    outliers = {}

    for col in numerical_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outlier_count = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
        outliers[col] = {
            'count': outlier_count,
            'percentage': (outlier_count / len(df)) * 100,
            'lower_bound': lower_bound,
            'upper_bound': upper_bound
        }

    return outliers


def calculate_data_quality(df):
    """Calculate data quality metrics"""
    total_cells = df.size
    missing_cells = df.isnull().sum().sum()
    duplicate_rows = df.duplicated().sum()

    return {
        'completeness_score': ((total_cells - missing_cells) / total_cells) * 100,
        'uniqueness_score': ((len(df) - duplicate_rows) / len(df)) * 100,
        'total_missing_cells': missing_cells,
        'duplicate_rows': duplicate_rows
    }


def generate_summary(eda_results, df):
    """Generate overall summary of EDA"""
    return {
        'shape': eda_results['shape'],
        'memory_usage': f"{df.memory_usage(deep=True).sum() / 1024 ** 2:.2f} MB",
        'numerical_columns': len(eda_results['numerical_columns']),
        'categorical_columns': len(eda_results['categorical_columns']),
        'high_correlation_pairs': len(eda_results.get('high_correlations', [])),
        'skewed_features': len([col for col, dist in eda_results['distributions'].items() 
                              if abs(dist['skewness']) > 1]),
        'constant_features': len([col for col in eda_results['numerical_columns'] 
                                if df[col].nunique() == 1])
    }
