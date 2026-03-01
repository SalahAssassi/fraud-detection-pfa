# 💳 Fraud Detection (Machine Learning) — Credit Card Fraud

## 🎯 Objectif
Construire un système de détection de fraude bancaire (classification supervisée) capable d’identifier les transactions frauduleuses dans un contexte fortement déséquilibré.

## 📌 Dataset
- Kaggle: Credit Card Fraud Detection (ULB)
- ~284k transactions, ~0.17% fraudes

> Le dataset n’est pas inclus dans le repo (taille/licence).  
> Placez `creditcard.csv` dans `data/raw/`.

## ✅ Métriques (adaptées au déséquilibre)
- Precision / Recall / F1
- ROC-AUC
- **PR-AUC (prioritaire)**

## 🧠 Modèles testés
- Logistic Regression (class_weight + threshold tuning)
- Random Forest
- Pipeline **SMOTE + Logistic Regression**

## 🚀 Lancer l’app Streamlit
```bash
pip install -r requirements.txt
streamlit run app/app.py