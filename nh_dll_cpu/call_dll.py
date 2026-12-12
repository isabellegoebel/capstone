import ctypes
import numpy as np
import os
from model.read_data import *
import matplotlib.pyplot as plt
#import time

# Load DLL
dll_path = r"build\Release"
os.add_dll_directory(dll_path)

dll = ctypes.CDLL(os.path.join(dll_path, "nh_lstm.dll"))

# Define function signatures
dll.load_model.restype = ctypes.c_void_p
dll.load_model.argtypes = [ctypes.c_char_p]

dll.run_inference.argtypes = [
    ctypes.c_void_p,
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=3, flags="C_CONTIGUOUS"),
    ctypes.c_int,  # B
    ctypes.c_int,  # T
    ctypes.c_int,  # F
    np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS")
]

dll.run_inference.restype = None

dll.free_model.argtypes = [ctypes.c_void_p]
dll.free_model.restype = None

# Load the model
model_path = b"model/lstm_model_ts.pt"
model = dll.load_model(model_path)

# Input the data
df_final = read_camels_data(
    r"..\neuralhydrology\data\CAMELS_US\basin_mean_forcing\daymet\18\11176400_lump_cida_forcing_leap.txt"
)

windows = create_windows(df_final, seq_length=365)
input_data = np.ascontiguousarray(windows.astype(np.float32))
output_data = np.ascontiguousarray(np.zeros(len(windows) * 365, dtype=np.float32)) 

aligned_dates = df_final.index[365:]

# Validation data
df_streamflow = read_usgs_streamflow(
    r"..\neuralhydrology\data\CAMELS_US\usgs_streamflow\18\11176400_streamflow_qc.txt"
)

# Call DLL
#start = time.time()
dll.run_inference(model, input_data, len(windows), 365, 5, output_data)

output_data = output_data.reshape(len(windows), 365) 
continuous_preds = output_data[1:, -1] 

# Cleanup
dll.free_model(model)

# Calculate metrics
obs = df_streamflow['Streamflow'].values
pred = continuous_preds
mse = np.mean((obs - pred)**2)
nse = 1 - np.sum((obs - pred)**2) / np.sum((obs - np.mean(obs))**2)
print("MSE:", mse)
print("NSE:", nse)

# Plot
fig, ax = plt.subplots(figsize=(16,10))
ax.plot(aligned_dates, df_streamflow['Streamflow'], label='Observed Streamflow')
ax.plot(aligned_dates, continuous_preds, label='Predicted Streamflow')
ax.set_ylabel("Discharge (mm/d)")
ax.set_title(f"Basin: 11176400 Test period - MSE {mse:.3f}, NSE {nse:.3f}")
ax.legend()
plt.show()

#end = time.time()
#print(f"Execution time: {end - start:.4f} seconds")
