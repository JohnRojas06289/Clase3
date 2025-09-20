# --- Imports ---
import os
import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt
import seaborn as sns
import subprocess
import platform

from sklearn.datasets import load_iris, load_diabetes, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score

# --- Configuración ---
sns.set_theme(style="whitegrid")
main_output_dir = 'graficos_analisis' # Directorio para guardar gráficos

def open_image(filepath):
    """Abre una imagen con el visor por defecto del sistema."""
    try:
        if platform.system() == 'Windows':
            os.startfile(filepath)
        elif platform.system() == 'Darwin':  # macOS
            subprocess.run(['open', filepath])
        else:  # Linux
            subprocess.run(['xdg-open', filepath])
    except Exception as e:
        print(f"Error al abrir imagen {filepath}: {e}")

# TAREA 1: Carga de Datos
def load_datasets():
    """Carga y prepara los datasets (Iris, Diabetes, Cáncer)."""
    # Iris dataset
    iris = load_iris()
    
    # Diabetes dataset (convertido a clasificación binaria)
    diabetes = load_diabetes(as_frame=True)
    X_diabetes = diabetes.data.values
    y_diabetes = (diabetes.target > 140).astype(int)
    
    # Breast Cancer dataset
    cancer = load_breast_cancer()
    
    datasets = [
        {'name': "Iris", 'data': iris.data, 'target': iris.target, 'precision_mode': 'weighted'},
        {'name': "Diabetes", 'data': X_diabetes, 'target': y_diabetes, 'precision_mode': None},
        {'name': "Breast_Cancer", 'data': cancer.data, 'target': cancer.target, 'precision_mode': None}
    ]
    return datasets

# TAREA 2: División y Escalado de Datos
def prepare_data(dataset):
    """Divide los datos en conjuntos de entrenamiento/prueba y los escala."""
    X_train, X_test, y_train, y_test = train_test_split(
        dataset['data'], dataset['target'], test_size=0.3, random_state=42, stratify=dataset['target']
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return {
        'X_train': X_train, 'X_test': X_test, 'y_train': y_train, 'y_test': y_test,
        'X_train_scaled': X_train_scaled, 'X_test_scaled': X_test_scaled
    }

# TAREA 3: Entrenamiento y Comparación de Modelos
def train_and_compare_models(data, dataset_info):
    """Entrena modelos base, compara su rendimiento y lo grafica."""
    
    def train_evaluate(model, X_train, y_train, X_test, y_test, avg_precision):
        """Entrena y evalúa un único modelo."""
        start_time = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start_time
        preds = model.predict(X_test)
        accuracy = accuracy_score(y_test, preds)
        precision = precision_score(y_test, preds, average=avg_precision, zero_division=0) if avg_precision else precision_score(y_test, preds, zero_division=0)
        return {'accuracy': accuracy, 'precision': precision, 'train_time': train_time}

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "kNN": KNeighborsClassifier(),
        "SVM": SVC(random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    results = [
        {'model': name, **train_evaluate(model, data['X_train_scaled'], data['y_train'], data['X_test_scaled'], data['y_test'], dataset_info['precision_mode'])}
        for name, model in models.items()
    ]
    results_df = pd.DataFrame(results)

    # Graficar y guardar resultados
    output_dir = os.path.join(main_output_dir, dataset_info['name'])
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(f'Comparación de Modelos - {dataset_info["name"]}', fontsize=16)
    sns.barplot(x='accuracy', y='model', data=results_df.sort_values('accuracy', ascending=False), ax=axes[0], palette='viridis', hue='model', legend=False)
    axes[0].set_title('Accuracy')
    sns.barplot(x='train_time', y='model', data=results_df.sort_values('accuracy', ascending=False), ax=axes[1], palette='plasma', hue='model', legend=False)
    axes[1].set_title('Tiempo de Entrenamiento (s)')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    filepath = os.path.join(output_dir, "Comparacion_Modelos.png")
    plt.savefig(filepath)
    plt.close(fig)
    open_image(filepath)
    
    return results_df

# TAREA 4: Análisis del Efecto del Escalado
def analyze_scaling_effect(data, results_df, dataset_info):
    """Compara el rendimiento de kNN y SVM con y sin datos escalados."""
    # Re-entrenar modelos sin escalar datos
    knn_unscaled = accuracy_score(data['y_test'], KNeighborsClassifier().fit(data['X_train'], data['y_train']).predict(data['X_test']))
    svm_unscaled = accuracy_score(data['y_test'], SVC(random_state=42).fit(data['X_train'], data['y_train']).predict(data['X_test']))

    scaling_data = pd.DataFrame([
        {'model': 'kNN', 'accuracy': results_df.query("model == 'kNN'")['accuracy'].iloc[0], 'scaling': 'Con Escalado'},
        {'model': 'kNN', 'accuracy': knn_unscaled, 'scaling': 'Sin Escalado'},
        {'model': 'SVM', 'accuracy': results_df.query("model == 'SVM'")['accuracy'].iloc[0], 'scaling': 'Con Escalado'},
        {'model': 'SVM', 'accuracy': svm_unscaled, 'scaling': 'Sin Escalado'},
    ])
    
    # Graficar y guardar resultados
    output_dir = os.path.join(main_output_dir, dataset_info['name'])
    plt.figure(figsize=(10, 6))
    sns.barplot(x='model', y='accuracy', hue='scaling', data=scaling_data, palette='muted')
    plt.title(f'Efecto del Escalado en {dataset_info["name"]}')
    plt.ylabel('Accuracy')
    plt.xlabel('Modelo')
    plt.ylim(min(scaling_data['accuracy']) - 0.05, 1.02)
    
    filepath = os.path.join(output_dir, "Efecto_Escalado.png")
    plt.savefig(filepath)
    plt.close()
    open_image(filepath)

# TAREA 5: Pipeline de Análisis por Dataset
def analysis_pipeline(dataset_info):
    """Ejecuta el pipeline completo de análisis para un dataset."""
    print(f"\n--- INICIANDO ANÁLISIS PARA {dataset_info['name'].upper()} ---")
    
    # 1. Preparar datos
    prepared_data = prepare_data(dataset_info)
    
    # 2. Entrenar y comparar modelos
    results_df = train_and_compare_models(prepared_data, dataset_info)
    
    # 3. Analizar efecto del escalado
    analyze_scaling_effect(prepared_data, results_df, dataset_info)
    
    # TODO: Añadir ajuste de hiperparámetros y matrices de confusión.
    
    print(f"--- ANÁLISIS PARA {dataset_info['name'].upper()} FINALIZADO ---\n")

# FLUJO PRINCIPAL: Orquestador
def main_flow():
    """Carga datasets y ejecuta el pipeline de análisis para cada uno."""
    all_datasets = load_datasets()
    for dataset in all_datasets:
        analysis_pipeline(dataset)

# --- Punto de Entrada ---
if __name__ == "__main__":
    main_flow()