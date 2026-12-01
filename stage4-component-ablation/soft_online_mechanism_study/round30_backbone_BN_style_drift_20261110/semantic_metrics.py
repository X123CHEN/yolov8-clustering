"""Source-only semantic associations of the saved C08 and C10 target trajectories."""
import csv,json
from pathlib import Path
import numpy as np
from common import ROOT,read,write,csv_write


def entropy(counts):
    p=counts/counts.sum();p=p[p>0];return float(-(p*np.log(p)).sum())


def mi(counts):
    n=counts.sum()
    if n==0:return 0.
    p=counts/n;den=p.sum(1,keepdims=True)*p.sum(0,keepdims=True);mask=p>0
    return float((p[mask]*np.log(p[mask]/den[mask])).sum())


def metrics(counts):
    country=counts.sum(1);pattern=counts.sum(0);n=counts.sum()
    return dict(country_NMI=2*mi(country)/max(entropy(country.sum(0))+entropy(country.sum(1)),1e-30),class_pattern_NMI=2*mi(pattern)/max(entropy(pattern.sum(0))+entropy(pattern.sum(1)),1e-30),class_CMI_given_country=sum(c.sum()/n*mi(c) for c in counts),country_CMI_given_class=sum(counts[:,i].sum()/n*mi(counts[:,i]) for i in range(16)))


def js(a,b):
    m=(a+b)/2
    return .5*((a*np.log(np.maximum(a,1e-30)/np.maximum(m,1e-30))).sum(1)+(b*np.log(np.maximum(b,1e-30)/np.maximum(m,1e-30))).sum(1))


