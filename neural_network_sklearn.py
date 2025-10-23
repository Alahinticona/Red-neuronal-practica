import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
import warnings
import pickle
import os

warnings.filterwarnings('ignore')

# Configuración
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")
np.random.seed(42)

print("=" * 60)
print("IMPLEMENTACIÓN DE RED NEURONAL - SARATOGA HOUSES")
print("=" * 60)

# Paso 1: Definir el problema y recopilar datos
def cargar_y_preparar_datos():
    """Paso 1: Cargar y preparar los datos"""
    print("\n🔍 PASO 1: CARGANDO Y PREPARANDO DATOS...")
    
    try:
        df = pd.read_csv('SaratogaHouses.csv', delimiter=';')
        print(f"✓ Dataset cargado: {df.shape[0]} filas, {df.shape[1]} columnas")
    except FileNotFoundError:
        print("✗ Archivo no encontrado. Creando datos de ejemplo...")
        df = crear_datos_ejemplo()
    
    # Mostrar información básica
    print(f"\n📊 Información del dataset:")
    print(f"• Rango de precios: ${df['price'].min():,} - ${df['price'].max():,}")
    print(f"• Precio promedio: ${df['price'].mean():,.2f}")
    print(f"• Propiedades con vista al agua: {len(df[df['waterfront'] == 'Yes'])}")
    
    return df

def crear_datos_ejemplo():
    """Crear datos de ejemplo si no existe el archivo"""
    np.random.seed(42)
    n = 1000
    data = {
        'price': np.random.normal(200000, 80000, n),
        'lotSize': np.random.exponential(0.5, n),
        'age': np.random.randint(0, 100, n),
        'landValue': np.random.normal(30000, 15000, n),
        'livingArea': np.random.normal(1500, 500, n),
        'pctCollege': np.random.uniform(20, 80, n),
        'bedrooms': np.random.randint(1, 6, n),
        'fireplaces': np.random.randint(0, 3, n),
        'bathrooms': np.random.uniform(1, 4, n),
        'rooms': np.random.randint(3, 12, n),
        'heating': np.random.choice(['hot air', 'hot water/steam', 'electric'], n),
        'fuel': np.random.choice(['gas', 'oil', 'electric'], n),
        'sewer': np.random.choice(['septic', 'public/commercial', 'none'], n),
        'waterfront': np.random.choice(['Yes', 'No'], n, p=[0.1, 0.9]),
        'newConstruction': np.random.choice(['Yes', 'No'], n, p=[0.2, 0.8]),
        'centralAir': np.random.choice(['Yes', 'No'], n, p=[0.6, 0.4])
    }
    return pd.DataFrame(data)

def preprocesar_datos(df):
    """Preprocesamiento completo de datos"""
    print("\n🔄 PREPROCESANDO DATOS...")
    
    df_processed = df.copy()
    
    # 1. Crear variable objetivo binaria (clasificación)
    precio_umbral = df_processed['price'].quantile(0.75)
    df_processed['es_premium'] = (df_processed['price'] > precio_umbral).astype(int)
    print(f"✓ Variable objetivo creada: {len(df_processed[df_processed['es_premium']==1])} propiedades premium")
    
    # 2. Codificar variables categóricas
    categorical_cols = ['heating', 'fuel', 'sewer', 'waterfront', 'newConstruction', 'centralAir']
    label_encoders = {}
    
    for col in categorical_cols:
        le = LabelEncoder()
        df_processed[col] = le.fit_transform(df_processed[col].astype(str))
        label_encoders[col] = le
        print(f"✓ Codificada variable: {col}")
    
    # 3. Seleccionar características
    features = ['lotSize', 'age', 'landValue', 'livingArea', 'pctCollege', 
                'bedrooms', 'fireplaces', 'bathrooms', 'rooms', 'heating', 
                'fuel', 'sewer', 'waterfront', 'newConstruction', 'centralAir']
    
    X = df_processed[features]
    y = df_processed['es_premium']
    
    print(f"✓ Características seleccionadas: {len(features)}")
    print(f"✓ Distribución de clases: {np.unique(y, return_counts=True)}")
    
    return X, y, label_encoders, precio_umbral, features

def preparar_datos_entrenamiento(X, y):
    """Paso 2: Preparar datos para entrenamiento"""
    print("\n📚 PASO 2: PREPARANDO DATOS PARA ENTRENAMIENTO...")
    
    # 1. Dividir datos
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp
    )
    
    print("✓ Datos divididos:")
    print(f"  - Entrenamiento: {X_train.shape[0]} muestras ({X_train.shape[0]/len(X)*100:.1f}%)")
    print(f"  - Validación: {X_val.shape[0]} muestras ({X_val.shape[0]/len(X)*100:.1f}%)")
    print(f"  - Prueba: {X_test.shape[0]} muestras ({X_test.shape[0]/len(X)*100:.1f}%)")
    
    # 2. Normalizar datos
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    print("✓ Datos normalizados usando StandardScaler")
    
    return X_train_scaled, X_val_scaled, X_test_scaled, y_train, y_val, y_test, scaler

def crear_red_neuronal(input_dim):
    """Paso 3: Crear red neuronal con MLPClassifier"""
    print("\n🏗️ PASO 3: CREANDO ARQUITECTURA DE LA RED NEURONAL...")
    
    # MLPClassifier es una red neuronal multicapa
    model = MLPClassifier(
        hidden_layer_sizes=(64, 32, 16),  # 3 capas ocultas: 64, 32, 16 neuronas
        activation='relu',                # Función de activación ReLU
        solver='adam',                    # Optimizador Adam
        alpha=0.001,                      # Regularización L2
        batch_size=32,                    # Tamaño del batch
        learning_rate='adaptive',         # Tasa de aprendizaje adaptativa
        learning_rate_init=0.001,
        max_iter=1000,                    # Máximo número de iteraciones
        random_state=42,
        early_stopping=True,              # Parada temprana
        validation_fraction=0.15,         # Fracción para validación
        n_iter_no_change=10,              # Iteraciones sin mejora para parar
        verbose=False
    )
    
    print("✓ Arquitectura de red neuronal creada:")
    print("  - Capa de entrada:", input_dim, "características")
    print("  - Capa oculta 1: 64 neuronas (ReLU)")
    print("  - Capa oculta 2: 32 neuronas (ReLU)")
    print("  - Capa oculta 3: 16 neuronas (ReLU)")
    print("  - Capa de salida: 1 neurona (Sigmoid)")
    print("  - Optimizador: Adam con early stopping")
    
    return model

def entrenar_modelo(model, X_train, y_train, X_val, y_val):
    """Paso 7: Entrenar la red neuronal"""
    print("\n🎯 PASO 7: ENTRENANDO LA RED NEURONAL...")
    
    # Entrenar modelo
    print("⏳ Entrenando modelo...")
    model.fit(X_train, y_train)
    
    print("✓ Entrenamiento completado")
    print(f"  - Iteraciones realizadas: {model.n_iter_}")
    print(f"  - Pérdida final: {model.loss_:.4f}")
    
    return model

def evaluar_modelo(model, X_test, y_test, feature_names):
    """Paso 8: Evaluar el modelo"""
    print("\n📈 PASO 8: EVALUANDO EL MODELO...")
    
    # Predicciones
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Métricas
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc_roc = roc_auc_score(y_test, y_pred_proba)
    
    print("📊 MÉTRICAS DE EVALUACIÓN:")
    print(f"  - Precisión (Accuracy): {accuracy:.4f}")
    print(f"  - Precision: {precision:.4f}")
    print(f"  - Recall: {recall:.4f}")
    print(f"  - F1-Score: {f1:.4f}")
    print(f"  - AUC-ROC: {auc_roc:.4f}")
    
    # Reporte de clasificación
    print("\n📋 REPORTE DE CLASIFICACIÓN:")
    print(classification_report(y_test, y_pred, target_names=['No Premium', 'Premium']))
    
    # Matriz de confusión
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Premium', 'Premium'],
                yticklabels=['No Premium', 'Premium'])
    plt.title('Matriz de Confusión')
    plt.ylabel('Valor Real')
    plt.xlabel('Predicción')
    plt.tight_layout()
    plt.show()
    
    return accuracy, precision, recall, f1, auc_roc

def analizar_importancia_caracteristicas(model, feature_names):
    """Analizar importancia de características"""
    print("\n🔍 ANALIZANDO IMPORTANCIA DE CARACTERÍSTICAS...")
    
    # Para MLPClassifier, podemos usar los pesos de la primera capa como proxy de importancia
    if hasattr(model, 'coefs_') and len(model.coefs_) > 0:
        weights = model.coefs_[0]
        importance = np.mean(np.abs(weights), axis=1)
        
        feature_importance = pd.DataFrame({
            'Característica': feature_names,
            'Importancia': importance
        }).sort_values('Importancia', ascending=False)
        
        plt.figure(figsize=(10, 6))
        sns.barplot(data=feature_importance, x='Importancia', y='Característica')
        plt.title('Importancia de Características (Primera Capa)')
        plt.tight_layout()
        plt.show()
        
        print("📊 TOP 10 CARACTERÍSTICAS MÁS IMPORTANTES:")
        print(feature_importance.head(10).round(4))
        
        return feature_importance
    else:
        print("⚠️ No se pudieron extraer importancias del modelo")
        return None

def guardar_modelo(model, scaler, label_encoders, precio_umbral, feature_importance):
    """Guardar modelo y preprocesadores"""
    print("\n💾 GUARDANDO MODELO...")
    
    modelo_dict = {
        'model': model,
        'scaler': scaler,
        'label_encoders': label_encoders,
        'precio_umbral': precio_umbral,
        'feature_importance': feature_importance,
        'fecha_entrenamiento': pd.Timestamp.now()
    }
    
    with open('modelo_propiedades_premium.pkl', 'wb') as f:
        pickle.dump(modelo_dict, f)
    
    print("✓ Modelo guardado como 'modelo_propiedades_premium.pkl'")

# Función principal
def main():
    """Función principal que ejecuta todo el pipeline"""
    try:
        # Paso 1: Cargar y preparar datos
        df = cargar_y_preparar_datos()
        X, y, label_encoders, precio_umbral, features = preprocesar_datos(df)
        
        # Paso 2: Preparar datos para entrenamiento
        X_train, X_val, X_test, y_train, y_val, y_test, scaler = preparar_datos_entrenamiento(X, y)
        
        # Paso 3: Crear red neuronal
        model = crear_red_neuronal(X_train.shape[1])
        
        # Paso 7: Entrenar modelo
        trained_model = entrenar_modelo(model, X_train, y_train, X_val, y_val)
        
        # Paso 8: Evaluar modelo
        accuracy, precision, recall, f1, auc_roc = evaluar_modelo(trained_model, X_test, y_test, features)
        
        # Análisis adicional
        feature_importance = analizar_importancia_caracteristicas(trained_model, features)
        
        # Guardar modelo
        guardar_modelo(trained_model, scaler, label_encoders, precio_umbral, feature_importance)
        
        # Resumen final
        print("\n" + "="*60)
        print("🎉 RESUMEN FINAL DEL MODELO")
        print("="*60)
        print(f"✓ Problema: Clasificación de propiedades premium")
        print(f"✓ Umbral de precio premium: ${precio_umbral:,.2f}")
        print(f"✓ Precisión final: {accuracy:.4f}")
        print(f"✓ AUC-ROC: {auc_roc:.4f}")
        if feature_importance is not None:
            print(f"✓ Característica más importante: {feature_importance.iloc[0]['Característica']}")
        print(f"✓ Arquitectura: 3 capas ocultas (64-32-16 neuronas)")
        print(f"✓ Tamaño del dataset: {len(X)} propiedades")
        print(f"✓ Modelo guardado: modelo_propiedades_premium.pkl")
        
        return trained_model, scaler, label_encoders, precio_umbral, feature_importance
        
    except Exception as e:
        print(f"❌ Error durante la ejecución: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None, None, None

# Ejecutar el pipeline completo
if __name__ == "__main__":
    model, scaler, label_encoders, precio_umbral, feature_importance = main()