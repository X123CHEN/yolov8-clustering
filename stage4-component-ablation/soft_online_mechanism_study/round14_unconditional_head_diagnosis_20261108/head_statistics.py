"""Image-weighted source head statistics."""
import numpy as np
import torch

def mean_image(values,owners,counts,image_ids):
    return np.bincount(owners,weights=values/counts[owners],minlength=len(counts))[image_ids]


def interval(values,bootstrap):
    means=values[bootstrap].mean(1)
    return [float(x) for x in np.quantile(means,[.025,.975])]


def predict(head,features,classes):
    pieces=[]
    with torch.inference_mode():
        for start in range(0,len(classes),4096):
            pieces.append(head(torch.from_numpy(np.asarray(features[start:start+4096]).copy()),
                torch.from_numpy(classes[start:start+4096]),0.).softmax(1).numpy())
    return np.concatenate(pieces).astype(np.float64)


def ce(q,p):
    return -(q*np.log(np.maximum(p,1e-30))).sum(1)

