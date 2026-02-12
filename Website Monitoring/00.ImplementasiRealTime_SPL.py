#!/usr/bin/env python
# coding: utf-8

# In[22]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import hilbert, savgol_filter
from PyEMD import EMD
from influxdb_client import InfluxDBClient, Point, WritePrecision
from datetime import datetime, timedelta

# ====== Fungsi Smoothing ======
def smooth_signal(signal, window_size=15, polyorder=3):
    if len(signal) < window_size:
        return signal
    return savgol_filter(signal, window_length=window_size, polyorder=polyorder)

# ====== Fungsi Hitung MHS ======
def calculate_MHS(imf, fs, time):
    analytic_signal = hilbert(imf)
    amplitude_envelope = np.abs(analytic_signal)
    instantaneous_phase = np.unwrap(np.angle(analytic_signal))
    d_phase = np.diff(instantaneous_phase)
    d_t = np.diff(time) / fs
    freq = d_phase / (2 * np.pi * d_t)
    freq = np.concatenate(([freq[0]], freq))

    f_bins = np.linspace(0, fs/2, 512)
    MHS = np.zeros_like(f_bins)
    for f, a in zip(freq, amplitude_envelope):
        if 0 <= f <= fs/2:
            idx = np.argmin(np.abs(f_bins - f))
            MHS[idx] += a**2
    return f_bins, MHS

# ====== Load data dari InfluxDB dan hitung Resultant ======
INFLUX_URL = "http://192.168.43.143:8086"
INFLUX_ORG = "dd75ec9f38cd9d1d"
BUCKET_READ = "rawVibration"
TOKEN_READ = "iIPLb1fqrxowBpOR9WxfWa9SYt9mbZyViwZXL2j-xkp_uIYTlzi-HL-1XWfN3r_ws-8yuzCUzHvk5fkX4f2s3A=="

# Bucket untuk upload hasil DEI
BUCKET_WRITE = "DegradationEnergyIndicator"
TOKEN_WRITE = "wtqaUbJu9O2bU-BzVY7OTBb2ajvS1IfuSWtf9enkI-Im-ylz9cJ3DkEkzaEFOn5pOBcbZ-Q9yZEaNX18YTTvlQ=="

def get_resultant_acceleration():
    query = f'''
    from(bucket: "{BUCKET_READ}")
      |> range(start: -1m)
      |> filter(fn: (r) => r._measurement == "imu_data" and
                           (r._field == "acc_x" or r._field == "acc_y" or r._field == "acc_z"))
      |> pivot(rowKey:["_time"], columnKey: ["_field"], valueColumn: "_value")
      |> keep(columns: ["_time", "acc_x", "acc_y", "acc_z"])
      |> sort(columns: ["_time"])
    '''
    with InfluxDBClient(url=INFLUX_URL, token=TOKEN_READ, org=INFLUX_ORG) as client:
        df = client.query_api().query_data_frame(org=INFLUX_ORG, query=query)
        if df.empty:
            raise ValueError("❌ Data kosong.")
        acc = df[["acc_x", "acc_y", "acc_z"]].to_numpy(dtype=np.float32)
        resultant = np.linalg.norm(acc, axis=1)
        timestamps = pd.to_datetime(df["_time"])
        return resultant, timestamps

def write_dei_to_influx(dei_values, timestamps):
    with InfluxDBClient(url=INFLUX_URL, token=TOKEN_WRITE, org=INFLUX_ORG) as client:
        write_api = client.write_api()
        points = []
        for val, ts in zip(dei_values, timestamps):
            point = Point("DEI") \
                .field("value", float(val)) \
                .time(ts.to_pydatetime(), WritePrecision.NS)
            points.append(point)
        write_api.write(bucket=BUCKET_WRITE, org=INFLUX_ORG, record=points)
        print(f"✅ {len(points)} nilai DEI berhasil diunggah ke bucket '{BUCKET_WRITE}'.")

# ====== MAIN ======
try:
    vibration_signal, timestamps = get_resultant_acceleration()

    fs = 1000  # sesuaikan dengan frekuensi sampling aktual
    time = np.arange(len(vibration_signal))

    # Parameter Bearing
    rpm = 1500
    fr = rpm / 60.0
    n, d, D, beta = 8, 7.0, 28.0, 0

    BPFI = (n / 2) * fr * (1 + (d / D))
    BPFO = (n / 2) * fr * (1 - (d / D))
    BSF  = fr * (D / d) * (1 - ((d / D)**2))
    frekuensi_karakteristik = {"BPFI": BPFI, "BPFO": BPFO, "BSF": BSF}

    toleransi_hz = 10
    threshold = 0.5

    emd = EMD()
    IMFs = emd.emd(vibration_signal)
    n_IMFs = IMFs.shape[0]

    DEI_dict = {label: np.zeros_like(vibration_signal, dtype=np.float64) for label in frekuensi_karakteristik}

    for i in range(n_IMFs):
        analytic = hilbert(IMFs[i])
        amplitude = np.abs(analytic)
        amp_min, amp_max = np.min(amplitude), np.max(amplitude)
        amp_norm = (amplitude - amp_min) / (amp_max - amp_min + 1e-10)
        amp_smooth = smooth_signal(amp_norm, window_size=15)

        if len(amp_smooth) < len(vibration_signal):
            amp_smooth = np.pad(amp_smooth, (0, len(vibration_signal) - len(amp_smooth)), mode='edge')

        f_bins, MHS = calculate_MHS(IMFs[i], fs, time)

        for label, f_c in frekuensi_karakteristik.items():
            mask = (f_bins >= f_c - toleransi_hz) & (f_bins <= f_c + toleransi_hz)
            nilai = np.sum(MHS[mask])
            if nilai > threshold * np.max(MHS):
                DEI_dict[label] += amp_smooth**2

    DEI_total = sum(DEI_dict.values())
    DEI_min, DEI_max = np.min(DEI_total), np.max(DEI_total)
    DEI_norm = (DEI_total - DEI_min) / (DEI_max - DEI_min + 1e-10)

    # ====== Upload ke InfluxDB ======
    write_dei_to_influx(DEI_norm, timestamps)

    # ====== Visualisasi ======
    plt.figure(figsize=(12, 5))
    plt.plot(timestamps, DEI_norm, label='Normalized DEI', color='green')
    plt.xlabel('Timestamp')
    plt.ylabel('DEI Index')
    plt.title('DEI dari Resultant Acceleration - MPU6050')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

except Exception as e:
    print("❌ Error:", e)


# In[23]:


from scipy.stats import skew
from numpy.linalg import inv

# ========== 1. Hitung fitur RMS dan Skewness ==========
RMS = np.sqrt(np.mean(vibration_signal**2))
Skew = skew(vibration_signal)
L_norm = np.mean(DEI_norm)  # atau gunakan np.median jika ingin lebih robust

# Mean Magnitude sebagai pengganti 'Magnitude_m/s2'
mag_mean = np.mean(vibration_signal)

# ========== 2. Susun vektor fitur sesuai model Mahalanobis (4 fitur) ==========
fitur_now = np.array([L_norm, mag_mean, RMS, Skew])

# ========== 3. Load model Mahalanobis yang sudah kamu latih sebelumnya ==========
# Misal kamu sudah simpan mu_h, mu_f, inv_cov_h, inv_cov_f di file npz:
data_model = np.load("model/model_mah_HI.npz")
mu_h = data_model['mu_h']
mu_f = data_model['mu_f']
inv_cov_h = data_model['inv_cov_h']
inv_cov_f = data_model['inv_cov_f']

# ========== 4. Fungsi Mahalanobis ==========
def mahalanobis_distance(x, mu, inv_cov):
    diff = x - mu
    return np.sqrt(diff.T @ inv_cov @ diff)

# ========== 5. Hitung Mahalanobis Distance & HI ==========
d_h = mahalanobis_distance(fitur_now, mu_h, inv_cov_h)
d_f = mahalanobis_distance(fitur_now, mu_f, inv_cov_f)
HI_now = d_f / (d_h + d_f + 1e-8)

print(f"🔍 Fitur Saat Ini:")
print(f" - L_norm    : {L_norm:.4f}")
print(f" - Magnitude : {mag_mean:.4f}")
print(f" - RMS       : {RMS:.4f}")
print(f" - Skewness  : {Skew:.4f}")
print()
print(f"✅ Mahalanobis Healthy: {d_h:.4f}")
print(f"✅ Mahalanobis Faulty : {d_f:.4f}")
print(f"📈 Health Index (HI)  : {HI_now:.4f}")


# In[24]:


# ====== Konfigurasi untuk Bucket HI ======
BUCKET_HI = "HealthIndex"
TOKEN_HI = "tOZqNKAo8hQZ6n-bFw8VkF3nGYeftbJy3uutqcm4M4eVOrPTNoVOFKgznHR4-z0JBi6JEQp3IOtc2bkERrma0A=="

def write_hi_to_influx(hi_value, timestamp):
    with InfluxDBClient(url=INFLUX_URL, token=TOKEN_HI, org=INFLUX_ORG) as client:
        write_api = client.write_api()
        point = Point("HI") \
            .field("value", float(hi_value)) \
            .time(timestamp.to_pydatetime(), WritePrecision.NS)
        write_api.write(bucket=BUCKET_HI, org=INFLUX_ORG, record=point)
        print(f"📤 Nilai HI = {hi_value:.4f} berhasil diunggah ke bucket '{BUCKET_HI}'.")


# In[25]:


from scipy.stats import skew
from numpy.linalg import inv

# === Fitur dari data terakhir (terbaru) ===
L_norm = np.mean(DEI_norm)
RMS = np.sqrt(np.mean(vibration_signal**2))
Skew = skew(vibration_signal)
mag_mean = np.mean(vibration_signal)  # Optional, sesuai model

# === Load model Mahalanobis ===
data_model = np.load("model/model_mah_HI.npz")
mu_h = data_model['mu_h']
mu_f = data_model['mu_f']
inv_cov_h = data_model['inv_cov_h']
inv_cov_f = data_model['inv_cov_f']

def mahalanobis_distance(x, mu, inv_cov):
    diff = x - mu
    return np.sqrt(diff.T @ inv_cov @ diff)

# === Susun vektor fitur sesuai model training ===
fitur_now = np.array([L_norm, mag_mean, RMS, Skew])

# === Hitung Mahalanobis Distance & Health Index ===
d_h = mahalanobis_distance(fitur_now, mu_h, inv_cov_h)
d_f = mahalanobis_distance(fitur_now, mu_f, inv_cov_f)
HI_now = d_f / (d_h + d_f + 1e-8)

# === Upload HI ke InfluxDB (pakai timestamp terbaru) ===
write_hi_to_influx(HI_now, timestamps.iloc[-1])

