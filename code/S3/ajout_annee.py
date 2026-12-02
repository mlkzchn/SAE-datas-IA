import pandas as pd
import numpy as np

df = pd.read_csv("./gpu_clusters_filtre.csv")

df["First Operational Month"] = pd.to_datetime(df["First Operational Date"]).dt.month.to_numpy()

df.to_csv("./gpu_clusters_filtre.csv", index=False)
