import os
import pandas as pd

class Olist:
    def get_data(self):
        """CSV verilerini bir sözlük (dict) olarak yükler."""
        # Veri yolunu belirleyelim (Kendi sistemine göre ayarlı)
        root_path = os.path.join(os.path.expanduser('~'), ".workintech/olist/data/csv")
        
        file_names = [f for f in os.listdir(root_path) if f.endswith('.csv')]
        key_names = [f.replace('olist_', '').replace('_dataset.csv', '').replace('.csv', '') for f in file_names]
        
        data = {}
        for k, f in zip(key_names, file_names):
            data[k] = pd.read_csv(os.path.join(root_path, f))
        return data
