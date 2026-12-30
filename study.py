"""Shared imports for the sample preparation scripts."""
from pathlib import Path
import os,json,sys,re,gc,time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from allocation import allocate_rows
R=Path(__file__).resolve().parent
A=R.parent/'cic17'
def log(n,*a):print(n,*a,flush=True)
