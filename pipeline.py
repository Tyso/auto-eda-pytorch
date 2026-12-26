import numpy as np
from eda.statistics import calculate_detailed_stats, calculate_categorical_stats, find_high_correlations, analyze_distributions
from eda.quality import detect_outliers, calculate_data_quality, generate_summary

def perform_comprehensive_eda(df, enable_ml=False):
    """
    Perform comprehensive EDA analysis with PyTorch enhancements
    """
    results = {}


    results['shape'] = df.shape
    results['data_types'] = df.dtypes.value_counts().to_dict()
    results['missing_data'] = df.isnull().sum().sort_values(ascending=False)
    results['duplicate_rows'] = df.duplicated().sum()


    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

    results['numerical_columns'] = numerical_cols
    results['categorical_columns'] = categorical_cols


    results['numerical_stats'] = calculate_detailed_stats(df, numerical_cols)
    results['categorical_stats'] = calculate_categorical_stats(df, categorical_cols)

    if len(numerical_cols) > 1:
        results['correlation_matrix'] = df[numerical_cols].corr()
        results['high_correlations'] = find_high_correlations(results['correlation_matrix'])


    results['outliers'] = detect_outliers(df, numerical_cols)


    results['distributions'] = analyze_distributions(df, numerical_cols)


    results['data_quality'] = calculate_data_quality(df)


    results['ml_warnings'] = []
    if enable_ml and numerical_cols:
        from ml.preprocessing import prepare
        from ml.anomaly import detect
        from ml.clustering import cluster
        try:
            x = prepare(df, numerical_cols)
            if len(x) > 10000:
                raise ValueError('ML limited to 10,000 rows; basic EDA remains available.')
        except ValueError as exc:
            results['ml_warnings'].append(str(exc))
        else:
            for key, fn in [('pytorch_anomalies', detect), ('pytorch_clustering', cluster)]:
                try:
                    results[key] = fn(x)
                except ValueError as exc:
                    results['ml_warnings'].append(str(exc))
    results['summary'] = generate_summary(results, df)
    return results
