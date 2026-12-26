import numpy as np
from sklearn.cluster import KMeans

def cluster(x, n_clusters=3):
    k = min(n_clusters, len(np.unique(x, axis=0)))
    if k < 2:
        raise ValueError('At least two distinct records required.')
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(x)
    return dict(cluster_labels=labels, cluster_centers=model.cluster_centers_,
                inertia=model.inertia_, n_clusters=k,
                cluster_stats={i: dict(size=int((labels==i).sum()),
                percentage=100*float((labels==i).mean())) for i in range(k)})
