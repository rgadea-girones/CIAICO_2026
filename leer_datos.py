import pandas as pd

HDF_FILE = "DATA_ML.h5"
HDF_KEY = "data"

store = pd.HDFStore(HDF_FILE, mode="r")
print(f"Fichero leído: {HDF_FILE}")
print(f"Claves disponibles en el H5: {store.keys()}")
store.close()

df = pd.read_hdf(HDF_FILE, key=HDF_KEY)
print(f"Clave utilizada: {HDF_KEY}")
print(f"Forma del dataframe: {df.shape}")
print("Columnas del dataframe:")
for column in df.columns:
	print(f"- {column}")

