import pytest
from services.ingestion import load_dataset
from eda.pipeline import perform_comprehensive_eda
from ml.preprocessing import prepare
from ml.clustering import cluster
from ml.anomaly import detect

def test_quality():
    df = load_dataset(b'a,b\n1,x\n2,y\n2,y\n3,\n', 'test.csv')
    result = perform_comprehensive_eda(df)
    assert result['data_quality']['duplicate_rows'] == 1
    assert result['data_quality']['total_missing_cells'] == 1
    assert 'pytorch_anomalies' not in result

def test_empty():
    with pytest.raises(ValueError): load_dataset(b'a,b\n', 'test.csv')

def test_ml():
    df = load_dataset(b'a,b\n1,2\n2,3\n10,11\n11,12\n', 'test.csv')
    x = prepare(df, ['a','b'])
    assert len(cluster(x,2)['cluster_labels']) == 4
    assert len(detect(x, epochs=2)['anomaly_scores']) == 4

def test_missing_numeric():
    df = load_dataset(b'a,b\n,1\n,1\n,1\n', 'test.csv')
    assert perform_comprehensive_eda(df, True)['ml_warnings']
