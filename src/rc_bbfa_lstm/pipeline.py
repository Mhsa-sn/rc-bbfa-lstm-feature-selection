
import numpy as np
#from rc_bbfa_lstm.data.data_loader import DataLoader
from data.data_loader import DataLoader
from visualization.plots import DataVisualizer
loader = DataLoader()
file_path=""
df, backup = loader.load_data()
print(df.head())
print(backup.head())
print(df.isna().sum())


'''visualizer= DataVisualizer()
visualizer.show_data(df, 'cnt')
visualizer.show_features(df)
visualizer.show_all_features_once(df)'''