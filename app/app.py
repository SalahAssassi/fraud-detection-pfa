import os
import time
import joblib
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# ---------------------------
# Page config
# ---------------------------
st.set_page_config(page_title="Fraud Detection", layout="wide")
st.title("Détection de fraude bancaire (ML)")

# ---------------------------
# Load model (robust path)
# ---------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, "models", "best_model.pkl")

if not os.path.exists(model_path):
    st.error(f"❌ Modèle introuvable: {model_path}")
    st.stop()

model = joblib.load(model_path)

# ---------------------------
# Session state init
# ---------------------------
cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

if "inputs" not in st.session_state:
    st.session_state.inputs = {c: 0.0 for c in cols}

if "history" not in st.session_state:
    st.session_state.history = []  # list of dicts

# ---------------------------
# Example presets
# ---------------------------
EXAMPLE_NORMAL = {
    "Time": 406.00,
    "Amount": 149.62,
    **{f"V{i}": v for i, v in enumerate([
        -1.3598, -0.0728, 2.5363, 1.3782, -0.3383, 0.4624, 0.2396, 0.0987, 0.3638,
        0.0908, -0.5516, -0.6178, -0.9914, -0.3112, 1.4682, -0.4704, 0.2079, 0.0258,
        0.4039, 0.2514, -0.0183, 0.2778, -0.1105, 0.0669, 0.1285, -0.1891, 0.1336, -0.0211
    ], start=1)}
}

EXAMPLE_FRAUD = {
    "Time": 9380.00,
    "Amount": 2125.50,
    **{f"V{i}": v for i, v in enumerate([
        -5.4013, 4.2894, -6.1942, 4.0088, -3.1510, -1.2787, -5.2963, 2.0166, -3.5944,
        -4.7891, 3.2456, -2.1234, -1.1123, -4.5321, 0.7894, -3.6542, -5.4321, -2.8765,
        1.3456, 2.9876, 1.5678, 0.8765, 1.2345, -0.9876, 0.5432, 0.7654, 1.4321, 0.9876
    ], start=1)}
}

def fill_example(example: dict):
    for c in cols:
        st.session_state.inputs[c] = float(example.get(c, 0.0))

def predict_proba_from_inputs(inputs: dict) -> float:
    X = pd.DataFrame([inputs], columns=cols)
    proba = float(model.predict_proba(X)[0, 1])
    return proba

def risk_label(proba: float):
    if proba < 0.2:
        return ("✅ Risque faible", "success")
    elif proba < 0.5:
        return ("⚠️ Risque modéré", "warning")
    elif proba < 0.8:
        return ("⚠️ Risque élevé", "warning")
    else:
        return ("🚨 Risque critique", "error")

def speedometer(proba: float, threshold: float):
    risk_pct = float(proba * 100)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_pct,
        number={"suffix": "%"},
        title={"text": "Risque de fraude"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "white"},
            "steps": [
                {"range": [0, 20], "color": "#2ecc71"},
                {"range": [20, 50], "color": "#f1c40f"},
                {"range": [50, 80], "color": "#e67e22"},
                {"range": [80, 100], "color": "#e74c3c"},
            ],
            "threshold": {
                "line": {"color": "red", "width": 4},
                "thickness": 0.75,
                "value": float(threshold * 100)
            },
        }
    ))
    fig.update_layout(height=320, margin=dict(l=20, r=20, t=60, b=20))
    return fig

# ---------------------------
# Layout: 2 columns
# ---------------------------
left, right = st.columns([1.15, 1])

with left:
    st.subheader("Entrée transaction")

    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("Remplir exemple NORMAL ✅", use_container_width=True):
            fill_example(EXAMPLE_NORMAL)
            st.rerun()
    with c2:
        if st.button("Remplir exemple FRAUDE ⚠️", use_container_width=True):
            fill_example(EXAMPLE_FRAUD)
            st.rerun()
    with c3:
        if st.button("Reset", use_container_width=True):
            st.session_state.inputs = {c: 0.0 for c in cols}
            st.rerun()

    st.caption("Astuce : clique sur NORMAL/FRAUDE pour tester rapidement ton modèle.")

    # Inputs (groupés: Time/Amount puis V1..V28)
    st.session_state.inputs["Time"] = st.number_input("Time", value=float(st.session_state.inputs["Time"]))
    st.session_state.inputs["Amount"] = st.number_input("Amount", value=float(st.session_state.inputs["Amount"]))

    st.markdown("---")
    st.write("Variables V1..V28")

    # Affichage en 2 colonnes pour V1..V28
    v_left, v_right = st.columns(2)
    for i in range(1, 29):
        key = f"V{i}"
        target_col = v_left if i <= 14 else v_right
        with target_col:
            st.session_state.inputs[key] = st.number_input(key, value=float(st.session_state.inputs[key]))

with right:
    st.subheader("Résultat & Visualisation")

    threshold = st.slider("Seuil (threshold)", 0.0, 1.0, 0.5, 0.01)

    # Calcul proba (live)
    proba = predict_proba_from_inputs(st.session_state.inputs)

    st.metric("Probabilité de fraude", f"{proba:.4f}", f"{proba*100:.2f}%")
    st.progress(proba)

    # Jauge speedometer
    st.plotly_chart(speedometer(proba, threshold), use_container_width=True)

    label, level = risk_label(proba)
    getattr(st, level)(label)

    # affichage des coefficients si le pipeline est décomposable
    st.subheader("🔍 Explication du modèle (Top features)")
    try:
        lr = model.named_steps["model"]
        coef = lr.coef_[0]
        importance = pd.DataFrame({"feature": cols, "weight": coef})
        importance["abs"] = importance["weight"].abs()
        st.dataframe(
            importance
            .sort_values("abs", ascending=False)
            .head(10)[["feature", "weight"]]
        )
    except Exception:
        st.info("Explication non disponible pour ce modèle.")

    if st.button("Predict", type="primary", use_container_width=True):
        decision = "FRAUDE" if proba >= threshold else "NORMAL"
        msg = "⚠️ Transaction suspecte (FRAUDE)" if decision == "FRAUDE" else "✅ Transaction normale"

        # Historique
        st.session_state.history.append({
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "proba": proba,
            "threshold": threshold,
            "decision": decision,
            "amount": st.session_state.inputs["Amount"],
        })

        if decision == "FRAUDE":
            st.error(msg)
        else:
            st.success(msg)

    st.markdown("---")
    st.subheader("Historique des tests")

    if len(st.session_state.history) == 0:
        st.info("Aucun test pour l’instant. Clique sur Predict pour enregistrer un test.")
    else:
        hist_df = pd.DataFrame(st.session_state.history)
        hist_df["proba"] = hist_df["proba"].map(lambda x: f"{x:.4f}")
        hist_df["threshold"] = hist_df["threshold"].map(lambda x: f"{x:.2f}")
        st.dataframe(hist_df, use_container_width=True)

        # Boutons utiles
        b1, b2 = st.columns(2)
        with b1:
            if st.button("🧹 Vider l'historique", use_container_width=True):
                st.session_state.history = []
                st.rerun()
        with b2:
            # Export CSV
            raw_df = pd.DataFrame(st.session_state.history)
            st.download_button(
                "⬇️ Télécharger l'historique (CSV)",
                data=raw_df.to_csv(index=False).encode("utf-8"),
                file_name="history_fraud_tests.csv",
                mime="text/csv",
                use_container_width=True
            )