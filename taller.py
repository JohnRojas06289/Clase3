import os
import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt
import seaborn as sns
import subprocess
import platform

from sklearn.datasets import load_iris, load_diabetes, load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, confusion_matrix, ConfusionMatrixDisplay

# --- Configuración General ---
sns.set_theme(style="whitegrid")
main_output_dir = 'graficos_prefect'

def open_image(filepath):
    """Abre una imagen usando el visualizador por defecto del sistema."""
    try:
        if platform.system() == 'Windows':
            os.startfile(filepath)
        elif platform.system() == 'Darwin':  # macOS
            subprocess.run(['open', filepath])
        else:  # Linux
            subprocess.run(['xdg-open', filepath])
        print(f"-> Imagen abierta: {filepath}")
    except Exception as e:
        print(f"-> Error al abrir imagen {filepath}: {e}")

# ==============================================================================
# TAREA 1: Cargar y preparar los datos de entrada para los flujos
# ==============================================================================
def load_datasets():
    """Carga todos los datasets y los prepara en una lista para ser procesados."""
    print("Cargando datasets iniciales...")
    
    # Dataset 1: Iris
    iris = load_iris()
    
    # Dataset 2: Diabetes (Convertido a problema de clasificación)
    diabetes = load_diabetes(as_frame=True)
    X_diabetes = diabetes.data.values
    y_diabetes = (diabetes.target > 140).astype(int)
    
    # Dataset 3: Breast Cancer
    cancer = load_breast_cancer()
    
    datasets = [
        {'name': "Iris", 'data': iris.data, 'target': iris.target, 'target_names': iris.target_names, 'precision_mode': 'weighted'},
        {'name': "Diabetes", 'data': X_diabetes, 'target': y_diabetes, 'target_names': ['Bajo/Medio', 'Alto'], 'precision_mode': None},
        {'name': "Breast_Cancer", 'data': cancer.data, 'target': cancer.target, 'target_names': cancer.target_names, 'precision_mode': None}
    ]
    return datasets

# ==============================================================================
# TAREA 2: Dividir y escalar los datos de un dataset específico
# ==============================================================================
def prepare_data(dataset):
    """Divide los datos en entrenamiento/prueba y los escala."""
    print(f"Preparando datos para: {dataset['name']}...")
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

# ==============================================================================
# TAREA 3: Entrenar y comparar los modelos base
# ==============================================================================
def train_and_compare_models(data_dict, dataset_info):
    """Entrena todos los modelos base y genera el gráfico comparativo."""
    print(f"Entrenando y comparando modelos para: {dataset_info['name']}...")
    
    def train_evaluate(model, X_train, y_train, X_test, y_test, average_precision):
        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions, average=average_precision, zero_division=0) if average_precision else precision_score(y_test, predictions, pos_label=1, zero_division=0)
        return {'accuracy': accuracy, 'precision': precision, 'train_time': training_time, 'model_instance': model}

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "kNN": KNeighborsClassifier(),
        "SVM": SVC(random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    results = [
        {'model': name, **train_evaluate(model, data_dict['X_train_scaled'], data_dict['y_train'], data_dict['X_test_scaled'], data_dict['y_test'], dataset_info['precision_mode'])}
        for name, model in models.items()
    ]
    results_df = pd.DataFrame(results)

    # Crear y guardar el gráfico
    output_dir = os.path.join(main_output_dir, dataset_info['name'])
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle(f'Comparación de Modelos - Dataset {dataset_info["name"]}', fontsize=16)
    sns.barplot(x='accuracy', y='model', data=results_df.sort_values('accuracy', ascending=False), ax=axes[0], palette='viridis', hue='model', dodge=False, legend=False)
    axes[0].set_title('Accuracy de los Modelos')
    sns.barplot(x='train_time', y='model', data=results_df.sort_values('accuracy', ascending=False), ax=axes[1], palette='plasma', hue='model', dodge=False, legend=False)
    axes[1].set_title('Tiempo de Entrenamiento (segundos)')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    filepath = os.path.join(output_dir, "Comparacion_Modelos.png")
    plt.savefig(filepath)
    plt.close(fig)
    print(f"-> Gráfico comparativo guardado en: {filepath}")
    open_image(filepath)  # Abrir la imagen
    
    return results_df

# ==============================================================================
# TAREA 4: Analizar el efecto del escalado
# ==============================================================================
def analyze_scaling_effect(data_dict, results_df, dataset_info):
    """Compara el rendimiento de kNN y SVM con y sin escalado de datos."""
    print(f"Analizando efecto del escalado para: {dataset_info['name']}...")
    
    # Re-entrenar sin escalar
    knn_unscaled_acc = accuracy_score(data_dict['y_test'], KNeighborsClassifier().fit(data_dict['X_train'], data_dict['y_train']).predict(data_dict['X_test']))
    svm_unscaled_acc = accuracy_score(data_dict['y_test'], SVC(random_state=42).fit(data_dict['X_train'], data_dict['y_train']).predict(data_dict['X_test']))

    scaling_data = pd.DataFrame([
        {'model': 'kNN', 'accuracy': results_df.query("model == 'kNN'")['accuracy'].iloc[0], 'scaling': 'Con Escalado'},
        {'model': 'kNN', 'accuracy': knn_unscaled_acc, 'scaling': 'Sin Escalado'},
        {'model': 'SVM', 'accuracy': results_df.query("model == 'SVM'")['accuracy'].iloc[0], 'scaling': 'Con Escalado'},
        {'model': 'SVM', 'accuracy': svm_unscaled_acc, 'scaling': 'Sin Escalado'},
    ])
    
    # Crear y guardar el gráfico
    output_dir = os.path.join(main_output_dir, dataset_info['name'])
    fig = plt.figure(figsize=(10, 6))
    sns.barplot(x='model', y='accuracy', hue='scaling', data=scaling_data, palette='muted')
    plt.title(f'Efecto del Escalado de Características en {dataset_info["name"]}')
    plt.ylabel('Accuracy')
    plt.xlabel('Modelo')
    plt.ylim(min(scaling_data['accuracy']) - 0.05, 1.02)
    
    filepath = os.path.join(output_dir, "Efecto_Escalado.png")
    plt.savefig(filepath)
    plt.close(fig)
    print(f"-> Gráfico de escalado guardado en: {filepath}")
    open_image(filepath)  # Abrir la imagen

# ==============================================================================
# TAREA 5: Flujo principal para un solo dataset
# ==============================================================================
def analysis_pipeline_flow(dataset_info):
    """Ejecuta el pipeline de análisis completo para un único dataset."""
    print(f"\n--- INICIANDO FLUJO PARA {dataset_info['name'].upper()} ---")
    
    # Paso 1: Preparar datos
    data_dict = prepare_data(dataset_info)
    
    # Paso 2: Entrenar y comparar modelos base
    results_df = train_and_compare_models(data_dict, dataset_info)
    
    # Paso 3: Analizar efecto del escalado (se ejecuta en paralelo si es posible)
    analyze_scaling_effect(data_dict, results_df, dataset_info)

    # Aquí se podrían añadir las tareas de ajuste de hiperparámetros y la matriz de confusión
    # como tareas adicionales si se desea expandir el flujo.
    
    print(f"--- FLUJO PARA {dataset_info['name'].upper()} FINALIZADO ---\n")

# ==============================================================================
# FLUJO PRINCIPAL: Orquesta el análisis para todos los datasets
# ==============================================================================
def main_supervisor_flow():
    """Flujo principal que carga los datasets y lanza un sub-flujo de análisis para cada uno."""
    datasets_to_analyze = load_datasets()
    for dataset in datasets_to_analyze:
        analysis_pipeline_flow(dataset)

# --- Punto de entrada para ejecutar el flujo ---
if __name__ == "__main__":
    main_supervisor_flow()