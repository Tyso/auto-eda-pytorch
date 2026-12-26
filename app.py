import hashlib
import logging
from pathlib import Path
import streamlit as st
from services.ingestion import load_dataset
from eda.pipeline import perform_comprehensive_eda
from services.insights import generate_insights
from ui.charts import create_visualizations
from ui.reports import (display_statistics, display_data_quality, display_ml_analysis,
                        display_summary, display_data_info)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    st.set_page_config(page_title='Auto EDA Studio', layout='wide', page_icon='📊')
    st.title('Auto EDA Studio')
    st.caption('Explore data quality, statistical patterns and machine learning insights.')
    uploaded = st.sidebar.file_uploader('Upload CSV or Excel', type=['csv','xlsx','xls'])
    demo = st.sidebar.checkbox('Use sample dataset', value=uploaded is None)
    ml = st.sidebar.checkbox('Enable machine learning', value=False)
    if uploaded is None and not demo:
        st.info('Upload a dataset or select the sample dataset.')
        return
    path = Path(__file__).parent / 'data' / 'sample.csv'
    raw, name = (path.read_bytes(), path.name) if demo else (uploaded.getvalue(), uploaded.name)
    key = (hashlib.sha256(raw).hexdigest(), name, ml)
    if st.session_state.get('analysis_key') != key:
        st.session_state.pop('analysis', None)
        st.session_state.pop('insights', None)
    try:
        df = load_dataset(raw, name)
        if st.sidebar.button('Run analysis', type='primary'):
            with st.spinner('Analyzing dataset…'):
                st.session_state['analysis'] = perform_comprehensive_eda(df, ml)
                st.session_state['analysis_key'] = key
                st.session_state.pop('insights', None)
    except Exception:
        logger.exception('Dataset processing failed')
        st.error('Unable to process dataset. Check file format, size and values.')
        return
    for col, label, value in zip(st.columns(4), ['Rows','Columns','Missing cells','Duplicate rows'],
                                 [len(df), len(df.columns), int(df.isna().sum().sum()), int(df.duplicated().sum())]):
        col.metric(label, value)
    with st.expander('Dataset preview', expanded=True):
        st.dataframe(df.head(10))
    results = st.session_state.get('analysis')
    if results is None:
        st.info('Select Run analysis to generate the report.')
        return
    for warning in results['ml_warnings']:
        st.warning(warning)
    tabs = st.tabs(['Summary','Visualizations','Statistics','Data quality','ML analysis','AI insights','Column info'])
    with tabs[0]: display_summary(results)
    with tabs[1]: create_visualizations(df, results)
    with tabs[2]: display_statistics(results)
    with tabs[3]: display_data_quality(df, results)
    with tabs[4]:
        if ml: display_ml_analysis(df, results)
        else: st.info('Enable machine learning and rerun analysis.')
    with tabs[5]:
        consent = st.checkbox('Allow aggregate dataset metrics to be sent to OpenAI')
        if st.button('Generate AI insights', disabled=not consent):
            try:
                with st.spinner('Generating insights…'):
                    st.session_state['insights'] = generate_insights(results)
            except ValueError as exc: st.warning(str(exc))
            except Exception:
                logger.exception('AI request failed')
                st.error('AI request failed. Check API configuration and quota.')
        for section, items in st.session_state.get('insights', {}).items():
            st.subheader(section.replace('_',' ').title())
            for item in items: st.text(item)
    with tabs[6]: display_data_info(df)
    st.download_button('Download numerical statistics', results['numerical_stats'].to_csv().encode(), 'statistics.csv')

if __name__ == '__main__':
    main()
