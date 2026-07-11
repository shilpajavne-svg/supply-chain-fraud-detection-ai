# =====================================================================
# PROJECT: GLOBAL SUPPLY CHAIN LOGISTICS & FRAUD DETECTION ENGINE
# CATEGORY: OPERATIONS INFRASTRUCTURE / ANOMALY DETECTION
# =====================================================================

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

def build_supply_chain_data(records=4000):
    np.random.seed(88)
    shipment_ids = [f"SHP-{i:05d}" for i in range(1, records + 1)]
    routes = np.random.choice(['Asia-Europe', 'NA-Asia', 'Europe-NA', 'Asia-NA'], records)
    modes = np.random.choice(['Air', 'Ocean', 'Rail', 'Road'], records, p=[0.2, 0.5, 0.1, 0.2])
    
    shipment_value = np.random.uniform(2000, 250000, records)
    transit_days = np.random.randint(2, 45, records)
    reported_damage_claims = np.random.poisson(lam=0.3, size=records)
    
    df = pd.DataFrame({
        'ShipmentID': shipment_ids,
        'GlobalRoute': routes,
        'ShippingMode': modes,
        'ShipmentValueUSD': np.round(shipment_value, 2),
        'TransitDays': transit_days,
        'DamageClaims': reported_damage_claims
    })
    
    # Inject deliberate corporate anomalies / fraud risk vectors
    df.loc[150:180, 'ShipmentValueUSD'] = df.loc[150:180, 'ShipmentValueUSD'] * 4.5
    df.loc[500:520, 'TransitDays'] = df.loc[500:520, 'TransitDays'] + 60
    
    return df

print("📦 Ingesting supply chain ledger data...")
df_supply = build_supply_chain_data()

features = ['ShipmentValueUSD', 'TransitDays', 'DamageClaims']
X = df_supply[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Model configuration to catch the top 3% weird/fraud shipments
print("🏋️ Training Isolation Forest Anomaly Detection Engine...")
iso_model = IsolationForest(contamination=0.03, random_state=42)
df_supply['Anomaly_Score'] = iso_model.fit_predict(X_scaled)
df_supply['Risk_Status'] = np.where(df_supply['Anomaly_Score'] == -1, 'High Risk / Flagged', 'Normal Operation')

high_risk_shipments = df_supply[df_supply['Risk_Status'] == 'High Risk / Flagged']
print(f"\n🚨 AI SECURITY ALERT: Flagged {len(high_risk_shipments)} suspicious accounts for internal audit.")
print(high_risk_shipments[['ShipmentID', 'GlobalRoute', 'ShipmentValueUSD', 'TransitDays']].head(5).to_string(index=False))
