import streamlit as st
import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model

# 1. Configuração da Página
st.set_page_config(page_title="Classificador de Feijões", layout="centered")
st.title("Classificador de Feijões")
st.write("Insira as medidas do grão ao lado para descobrir a qual variedade ele pertence.")

# Carregando a rede
@st.cache_resource # cache
def load_assets():
    modelo = load_model('melhor_modelo.keras')
    scaler = joblib.load('scaler_final.pkl')
    le = joblib.load('label_encoder.pkl')
    return modelo, scaler, le

modelo, scaler, le = load_assets()

# Sidebar
st.sidebar.header("Insira as Features:")
area = st.sidebar.number_input('Area (Pixels)', min_value=0.0, format="%.6f")
eccentricity = st.sidebar.number_input('Eccentricity', min_value=0.0, max_value=1.0, format="%.6f")
roundness = st.sidebar.number_input('Roundness', min_value=0.0, max_value=1.0, format="%.6f")
shapefactor1 = st.sidebar.number_input('ShapeFactor1', min_value=0.0, format="%.6f")

# Botão de Ação
if st.sidebar.button("Classificar Feijão"):
    
    # Pré-processamento da entrada do usuário
    X_novo = np.array([[area, eccentricity, roundness, shapefactor1]])
    X_novo_scaled = scaler.transform(X_novo)
    
    # Prediz
    pred_probs = modelo.predict(X_novo_scaled)
    pred_class_idx = np.argmax(pred_probs, axis=1)[0]
    
    # Converte Label
    nome_previsto = le.inverse_transform([pred_class_idx])[0]
    st.subheader(f"Classe Prevista: **{nome_previsto}**")
    
    # Grafico
    st.write("### Probabilidades por Classe:")
    df_probs = pd.DataFrame(
        pred_probs[0], 
        index=le.classes_, 
        columns=['Probabilidade']
    )
    st.bar_chart(df_probs)