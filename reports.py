import streamlit as st
import pandas as pd

def display_statistics(eda_results):
    """Display statistical results"""
    st.subheader(" Descriptive Statistics")

    if 'numerical_stats' in eda_results and not eda_results['numerical_stats'].empty:
        st.write("**Numerical Variables Statistics:**")
        st.dataframe(eda_results['numerical_stats'], use_container_width=True)

    if 'categorical_stats' in eda_results and not eda_results['categorical_stats'].empty:
        st.write("**Categorical Variables Statistics:**")
        st.dataframe(eda_results['categorical_stats'], use_container_width=True)

    if 'correlation_matrix' in eda_results:
        st.write("**Correlation Matrix:**")
        st.dataframe(eda_results['correlation_matrix'].round(3), use_container_width=True)


        if 'high_correlations' in eda_results and eda_results['high_correlations']:
            st.write("**Highly Correlated Features (|r| > 0.8):**")
            high_corr_df = pd.DataFrame(eda_results['high_correlations'])
            st.dataframe(high_corr_df, use_container_width=True)


def display_data_quality(df, eda_results):
    """Display data quality assessment"""
    st.subheader(" Data Quality Report")

    col1, col2 = st.columns(2)

    with col1:
        st.write("**Data Quality Metrics:**")
        data_quality = eda_results['data_quality']
        st.metric("Completeness Score", f"{data_quality['completeness_score']:.1f}%")
        st.metric("Uniqueness Score", f"{data_quality['uniqueness_score']:.1f}%")
        st.metric("Total Missing Cells", data_quality['total_missing_cells'])
        st.metric("Duplicate Rows", data_quality['duplicate_rows'])

    with col2:
        st.write("**Data Types Summary:**")
        dtype_info = pd.DataFrame({
            'Column': df.columns,
            'Data Type': df.dtypes,
            'Unique Values': [df[col].nunique() for col in df.columns],
            'Missing Values': df.isnull().sum().values
        })
        st.dataframe(dtype_info, use_container_width=True)


    if 'outliers' in eda_results:
        st.write("**Outlier Analysis:**")
        outlier_data = []
        for col, info in eda_results['outliers'].items():
            outlier_data.append({
                'Column': col,
                'Outliers': info['count'],
                'Percentage': f"{info['percentage']:.1f}%"
            })
        outlier_df = pd.DataFrame(outlier_data)
        st.dataframe(outlier_df, use_container_width=True)


def display_ml_analysis(df, eda_results):
    """Display machine learning analysis results"""
    st.subheader(" PyTorch Machine Learning Analysis")

    # Anomaly Detection Results
    if 'pytorch_anomalies' in eda_results and eda_results['pytorch_anomalies']:
        st.write("###  Anomaly Detection")
        anomalies_data = eda_results['pytorch_anomalies']

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Anomalies", anomalies_data['num_anomalies'])
        with col2:
            st.metric("Anomaly Rate", f"{anomalies_data['anomaly_percentage']:.1f}%")
        with col3:
            st.metric("Detection Threshold", f"{anomalies_data['threshold']:.4f}")


        with st.expander("View Detailed Anomaly Results"):
            if len(anomalies_data['anomaly_indices']) > 0:
                st.write(f"**First 10 Anomalous Records:**")
                anomalous_df = df.iloc[anomalies_data['anomaly_indices']].head(10)
                st.dataframe(anomalous_df, use_container_width=True)
            else:
                st.info("No anomalies detected in the dataset")


    if 'pytorch_clustering' in eda_results and eda_results['pytorch_clustering']:
        st.write("### 🧮 Clustering Analysis")
        clustering_data = eda_results['pytorch_clustering']

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Number of Clusters", clustering_data['n_clusters'])
        with col2:
            st.metric("K-means inertia", f"{clustering_data['inertia']:.2f}")


        st.write("**Cluster Statistics:**")
        cluster_stats = []
        for cluster_id, stats in clustering_data['cluster_stats'].items():
            cluster_stats.append({
                'Cluster': cluster_id,
                'Size': stats['size'],
                'Percentage': f"{stats['percentage']:.1f}%"
            })
        cluster_df = pd.DataFrame(cluster_stats)
        st.dataframe(cluster_df, use_container_width=True)


def display_summary(eda_results):
    """Display EDA summary"""
    st.subheader(" EDA Summary")

    if 'summary' in eda_results:
        summary = eda_results['summary']

        col1, col2 = st.columns(2)

        with col1:
            st.write("**Dataset Overview:**")
            st.write(f"- **Shape:** {summary.get('shape', 'N/A')}")
            st.write(f"- **Memory Usage:** {summary.get('memory_usage', 'N/A')}")
            st.write(f"- **Numerical Columns:** {summary.get('numerical_columns', 0)}")
            st.write(f"- **Categorical Columns:** {summary.get('categorical_columns', 0)}")
            st.write(f"- **High Correlation Pairs:** {summary.get('high_correlation_pairs', 0)}")

        with col2:
            st.write("**Data Quality Indicators:**")
            st.write(f"- **Skewed Features:** {summary.get('skewed_features', 0)}")
            st.write(f"- **Constant Features:** {summary.get('constant_features', 0)}")
            if 'data_quality' in eda_results:
                dq = eda_results['data_quality']
                st.write(f"- **Completeness:** {dq.get('completeness_score', 0):.1f}%")
                st.write(f"- **Uniqueness:** {dq.get('uniqueness_score', 0):.1f}%")


def display_data_info(df):
    """Display detailed column information"""
    st.subheader(" Detailed Column Information")

    for column in df.columns:
        with st.expander(f" {column} ({df[column].dtype})"):
            col1, col2 = st.columns(2)

            with col1:
                st.write("**Basic Info:**")
                st.write(f"- **Non-null count:** {df[column].count()}")
                st.write(f"- **Null count:** {df[column].isnull().sum()}")
                st.write(f"- **Unique values:** {df[column].nunique()}")

                if not pd.api.types.is_numeric_dtype(df[column]):
                    st.write(f"- **Most frequent:** {df[column].mode().iloc[0] if not df[column].mode().empty else 'N/A'}")
                    st.write(f"- **Frequency of most common:** {df[column].value_counts().iloc[0] if len(df[column].value_counts()) > 0 else 0}")
                else:
                    st.write(f"- **Mean:** {df[column].mean():.2f}")
                    st.write(f"- **Std:** {df[column].std():.2f}")
                    st.write(f"- **Min:** {df[column].min():.2f}")
                    st.write(f"- **Max:** {df[column].max():.2f}")

            with col2:
                st.write("**Sample Values:**")
                unique_vals = df[column].dropna().unique()
                sample_vals = unique_vals[:5] if len(unique_vals) > 5 else unique_vals
                for val in sample_vals:
                    st.write(f"- {val}")
