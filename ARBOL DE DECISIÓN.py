import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score

# Cargar datos
df = pd.read_csv("Correos_clasificados.csv")

df["texto"] = df["asunto"].fillna("") + " " + df["cuerpo"].fillna("")
df = df[df['etiqueta'].notna()]
# Suponemos que las columnas son "texto" y "etiqueta" (spam/ham)
X = df["texto"]
y = df["etiqueta"]

y.unique()

# Vectorizador
vectorizador = TfidfVectorizer(max_features=5000)

# Guardar métricas
accuracies, f1_scores = [], []

# 2. Repetir 50 veces
for i in range(50):
    # División train/test (diferente cada vez por random_state=None)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=None
    )

    # Transformar texto
    X_train_vec = vectorizador.fit_transform(X_train)
    X_test_vec = vectorizador.transform(X_test)

    # Crear modelo
    modelo = DecisionTreeClassifier(random_state=None)

    # Entrenar
    modelo.fit(X_train_vec, y_train)

    # Predecir
    y_pred = modelo.predict(X_test_vec)

    # Métricas
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, pos_label="spam")

    accuracies.append(acc)
    f1_scores.append(f1)

# Cálculo de Z-score sobre exactitud
accuracies = np.array(accuracies)
f1_scores = np.array(f1_scores)
z_scores = (accuracies - np.mean(accuracies)) / np.std(accuracies)

# Graficar resultados
plt.figure(figsize=(14, 5))

plt.subplot(1, 3, 1)
plt.plot(accuracies, marker="o")
plt.title("Precisión en 50 ejecuciones")
plt.xlabel("Ejecución")
plt.ylabel("Precisión (Accuracy)")

plt.subplot(1, 3, 2)
plt.plot(f1_scores, marker="o", color="orange")
plt.title("F1 Score en 50 ejecuciones")
plt.xlabel("Ejecución")
plt.ylabel("F1 Score")

plt.subplot(1, 3, 3)
plt.plot(z_scores, marker="o", color="green")
plt.title("Z-Score de la precisión ")
plt.xlabel("Ejecución")
plt.ylabel("Z-Score")

plt.tight_layout()
plt.show()

# Conclusiones automáticas
print("RESULTADOS GENERALES:")
print(f"Precisión promedio: {np.mean(accuracies):.3f} mas o menos {np.std(accuracies):.3f}")
print(f"F1 Score promedio: {np.mean(f1_scores):.3f} mas o menos {np.std(f1_scores):.3f}")
