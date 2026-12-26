import streamlit as st
import pandas as pd
import plotly.express as px

def create_visualizations(df, eda_results):
    """Create comprehensive visualizations"""
    numerical_cols = eda_results['numerical_columns']
    categorical_cols = eda_results['categorical_columns']


    if numerical_cols:
        st.subheader(" Numerical Variables Distribution")
        create_distribution_plots(df, numerical_cols)


    if categorical_cols:
        st.subheader("Categorical Variables Analysis")
        create_categorical_plots(df, categorical_cols)

    if len(numerical_cols) > 1:
        st.subheader("Correlation Heatmap")
        create_correlation_heatmap(eda_results['correlation_matrix'])


    if df.isnull().sum().sum() > 0:
        st.subheader(" Missing Values Pattern")
        create_missing_values_plot(df)


    if 'pytorch_anomalies' in eda_results and eda_results['pytorch_anomalies']:
        create_anomaly_visualizations(df, eda_results)

    if 'pytorch_clustering' in eda_results and eda_results['pytorch_clustering']:
        create_clustering_visualizations(df, eda_results)


def create_distribution_plots(df, numerical_cols):
    """Create distribution plots for numerical variables"""

    display_cols = numerical_cols[:6]

    for col in display_cols:
        col1, col2 = st.columns(2)

        with col1:

            fig = px.histogram(df, x=col, title=f"Distribution of {col}", 
                             marginal="box", nbins=50)
            st.plotly_chart(fig, use_container_width=True)

        with col2:

            fig = px.box(df, y=col, title=f"Box Plot of {col}")
            st.plotly_chart(fig, use_container_width=True)


def create_categorical_plots(df, categorical_cols):
    """Create plots for categorical variables"""
    for col in categorical_cols[:4]: 
        value_counts = df[col].value_counts().head(10)  

        col1, col2 = st.columns(2)

        with col1:

            fig = px.bar(
                x=value_counts.index, 
                y=value_counts.values,
                title=f"Top Categories in {col}",
                labels={'x': col, 'y': 'Count'}
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:

            if len(value_counts) > 1:
                fig_pie = px.pie(
                    names=value_counts.index, 
                    values=value_counts.values,
                    title=f"Distribution of {col} (Top Categories)"
                )
                st.plotly_chart(fig_pie, use_container_width=True)


def create_correlation_heatmap(corr_matrix):
    """Create correlation heatmap"""
    fig = px.imshow(
        corr_matrix,
        text_auto=True,
        aspect="auto",
        color_continuous_scale='RdBu_r',
        title="Correlation Matrix Heatmap"
    )
    st.plotly_chart(fig, use_container_width=True)


def create_missing_values_plot(df):
    """Create missing values visualization"""

    missing_by_col = df.isnull().sum().sort_values(ascending=False)
    missing_by_col = missing_by_col[missing_by_col > 0]

    if len(missing_by_col) > 0:
        fig_bar = px.bar(
            x=missing_by_col.index,
            y=missing_by_col.values,
            title="Missing Values by Column",
            labels={'x': 'Columns', 'y': 'Missing Count'}
        )
        st.plotly_chart(fig_bar, use_container_width=True)


def create_anomaly_visualizations(df, eda_results):
    """Create visualizations for PyTorch anomaly detection"""
    st.subheader("🤖 PyTorch Anomaly Detection Results")

    anomalies_data = eda_results['pytorch_anomalies']

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Anomalies Detected", anomalies_data['num_anomalies'])
    with col2:
        st.metric("Anomaly Percentage", f"{anomalies_data['anomaly_percentage']:.1f}%")
    with col3:
        st.metric("Detection Threshold", f"{anomalies_data['threshold']:.4f}")


    fig_scores = px.histogram(
        x=anomalies_data['anomaly_scores'],
        title="Anomaly Scores Distribution",
        labels={'x': 'Reconstruction Error', 'y': 'Count'}
    )
    fig_scores.add_vline(
        x=anomalies_data['threshold'],
        line_dash="dash", 
        line_color="red",
        annotation_text="Threshold"
    )
    st.plotly_chart(fig_scores, use_container_width=True)

    if 'training_loss' in anomalies_data:
        fig_loss = px.line(
            y=anomalies_data['training_loss'],
            title="Autoencoder Training Loss",
            labels={'x': 'Epoch', 'y': 'Loss'}
        )
        st.plotly_chart(fig_loss, use_container_width=True)

    with st.expander("🔍 View Anomalous Records"):
        anomaly_indices = anomalies_data['anomaly_indices']
        if len(anomaly_indices) > 0:
            st.dataframe(df.iloc[anomaly_indices].head(10), use_container_width=True)
        else:
            st.info("No anomalies detected in the dataset")


def create_clustering_visualizations(df, eda_results):
    """Create visualizations for clustering results"""
    clustering_data = eda_results['pytorch_clustering']
    numerical_cols = eda_results['numerical_columns']

    st.subheader("🧮 K-means Clustering Results")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Number of Clusters", clustering_data['n_clusters'])
    with col2:
        st.metric("K-means inertia", f"{clustering_data['inertia']:.2f}")
    with col3:
        total_points = len(clustering_data['cluster_labels'])
        st.metric("Total Data Points", total_points)


    cluster_counts = pd.Series(clustering_data['cluster_labels']).value_counts().sort_index()
    fig_cluster_dist = px.bar(
        x=cluster_counts.index.astype(str), 
        y=cluster_counts.values,
        title="Cluster Distribution",
        labels={'x': 'Cluster', 'y': 'Count'}
    )
    st.plotly_chart(fig_cluster_dist, use_container_width=True)


    if len(numerical_cols) >= 2:
        df_cluster = df.copy()
        df_cluster['Cluster'] = clustering_data['cluster_labels'].astype(str)

        fig_clusters = px.scatter(
            df_cluster, 
            x=numerical_cols[0],
            y=numerical_cols[1],
            color='Cluster',
            title="Clustering Visualization",
            hover_data=[numerical_cols[0], numerical_cols[1]]
        )
        st.plotly_chart(fig_clusters, use_container_width=True)
