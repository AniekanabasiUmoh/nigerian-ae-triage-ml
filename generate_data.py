import numpy as np
import pandas as pd

np.random.seed(42)
N = 800

# --- Demographic features ---
age = np.random.randint(1, 85, N)
sex = np.random.choice(['M', 'F'], N)
weight_kg = np.round(np.random.normal(62, 14, N).clip(5, 130), 1)

# --- Triage category (presenting team) ---
triage_category = np.random.choice(
    ['SOTC', 'MTOC', 'OBS_GYN', 'PAEDIATRIC'],
    N,
    p=[0.30, 0.40, 0.18, 0.12]
)

# --- Arrival mode ---
arrival_mode = np.random.choice(['walk-in', 'ambulance', 'brought-in'], N, p=[0.45, 0.25, 0.30])

# --- Time of presentation (hour of day) ---
hour_of_presentation = np.random.randint(0, 24, N)
is_night_shift = ((hour_of_presentation >= 22) | (hour_of_presentation < 8)).astype(int)

# --- Vitals (with clinical correlation to severity) ---
# Base vitals - will be adjusted by outcome severity below
hr = np.random.normal(95, 22, N).clip(40, 180).round(0)
sbp = np.random.normal(118, 24, N).clip(60, 200).round(0)
dbp = np.random.normal(76, 16, N).clip(40, 130).round(0)
rr = np.random.normal(20, 6, N).clip(8, 50).round(0)
spo2 = np.random.normal(95, 5, N).clip(60, 100).round(1)
temp = np.random.normal(37.4, 1.2, N).clip(34.0, 41.5).round(1)
gcs = np.random.randint(8, 16, N)  # not all are fully alert in A&E

# --- Point of care labs ---
blood_glucose = np.random.normal(6.8, 3.5, N).clip(1.5, 28.0).round(1)  # mmol/L
malaria_rdt = np.random.choice([0, 1], N, p=[0.55, 0.45])  # 45% positive (Nigeria)

# --- Assign outcome based on clinical logic ---
# Compute a severity score to drive outcome assignment
severity_score = np.zeros(N)

severity_score += (hr > 120) * 1.5
severity_score += (hr < 50) * 2.0
severity_score += (sbp < 90) * 2.5
severity_score += (sbp < 70) * 1.5  # stacks
severity_score += (rr > 28) * 1.5
severity_score += (rr < 10) * 2.0
severity_score += (spo2 < 90) * 2.0
severity_score += (spo2 < 80) * 1.5  # stacks
severity_score += (gcs < 10) * 2.5
severity_score += (gcs < 13) * 1.0  # stacks
severity_score += (temp > 39.5) * 1.0
severity_score += (temp < 35.5) * 1.5
severity_score += (blood_glucose < 3.0) * 2.0
severity_score += (blood_glucose > 18.0) * 1.5
severity_score += (arrival_mode == 'ambulance') * 1.0
severity_score += (is_night_shift) * 0.5
severity_score += np.random.normal(0, 0.8, N)  # noise

# Map severity score to outcome
outcome = np.zeros(N, dtype=int)
outcome[severity_score >= 5.0] = 2   # Escalate
outcome[(severity_score >= 2.5) & (severity_score < 5.0)] = 1  # Intervene
# 0 = Monitor (default)

# --- Introduce realistic missing data ---
def random_missing(arr, pct):
    arr = arr.astype(float)
    mask = np.random.random(N) < pct
    arr[mask] = np.nan
    return arr

spo2 = random_missing(spo2, 0.08)       # pulse ox not always working
weight_kg = random_missing(weight_kg, 0.12)
blood_glucose = random_missing(blood_glucose, 0.15)  # glucometer availability
dbp = random_missing(dbp, 0.05)
gcs = random_missing(gcs, 0.06)

# --- Build DataFrame ---
df = pd.DataFrame({
    'age': age,
    'sex': sex,
    'weight_kg': weight_kg,
    'triage_category': triage_category,
    'arrival_mode': arrival_mode,
    'hour_of_presentation': hour_of_presentation,
    'is_night_shift': is_night_shift,
    'hr_bpm': hr,
    'sbp_mmhg': sbp,
    'dbp_mmhg': dbp,
    'rr_per_min': rr,
    'spo2_pct': spo2,
    'temp_celsius': temp,
    'gcs': gcs,
    'blood_glucose_mmol': blood_glucose,
    'malaria_rdt_positive': malaria_rdt,
    'outcome': outcome  # 0=Monitor, 1=Intervene, 2=Escalate
})

# --- Sanity check ---
print("Shape:", df.shape)
print("\nOutcome distribution:")
print(df['outcome'].value_counts().sort_index())
print("\nMissing values:")
print(df.isnull().sum()[df.isnull().sum() > 0])
print("\nSample rows:")
print(df.head(5).to_string())

# --- Save ---
output_path = r"C:\Dev\Machine Learning\Course Files\01B. Machine Learning with Python\Nigerian_AE_Project\nigerian_ae_patients.csv"
df.to_csv(output_path, index=False)
print(f"\nSaved to: {output_path}")
