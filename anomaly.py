import numpy as np
import torch
from torch import nn
from ml.models import Autoencoder

def detect(x, contamination=0.1, epochs=30):
    if not 0 < contamination < 1 or not 1 <= epochs <= 100:
        raise ValueError('Invalid training parameters.')
    model = Autoencoder(x.shape[1], min(8, x.shape[1]))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    tensor = torch.as_tensor(x, dtype=torch.float32)
    losses = []
    model.train()
    for _ in range(epochs):
        total = 0.0
        for batch in tensor.split(512):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(batch), batch)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        losses.append(total / len(tensor))
    model.eval()
    with torch.no_grad():
        errors = ((model(tensor) - tensor)**2).mean(dim=1).numpy()
    threshold = float(np.quantile(errors, 1-contamination))
    indices = np.flatnonzero(errors > threshold)
    return dict(anomaly_indices=indices, anomaly_scores=errors, threshold=threshold,
                training_loss=losses, num_anomalies=len(indices),
                anomaly_percentage=100*len(indices)/len(x))
