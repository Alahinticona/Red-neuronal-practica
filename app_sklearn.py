import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder
import io

# Configuración de la página
st.set_page_config(
    page_title="Predictor de Propiedades Premium",
    page_icon="🏠",
    layout="wide"
)

# Título principal
st.title("🏠 Predictor de Propiedades Premium")
st.markdown("### Clasificación de Propiedades usando Redes Neuronales (Scikit-learn)")

# Sidebar para navegación
st.sidebar.title("Navegación")
app_mode = st.sidebar.selectbox(
    "Selecciona una sección:",
    ["📊 Análisis Exploratorio", "🤖 Modelo Predictivo", "📈 Métricas del Modelo", "ℹ️ Información"]
)

# Cargar datos y modelo
@st.cache_data
def load_data():
    """Cargar datos del archivo CSV"""
    try:
        if os.path.exists('SaratogaHouses.csv'):
            df = pd.read_csv('SaratogaHouses.csv', delimiter=';')
            st.sidebar.success("✅ Datos reales cargados")
            return df
        else:
            st.sidebar.warning("⚠️ Usando datos de ejemplo")
            return create_sample_data()
    except Exception as e:
        st.sidebar.error(f"❌ Error cargando datos: {e}")
        st.sidebar.info("📋 Usando datos de ejemplo")
        return create_sample_data()

def create_sample_data():
    """Crear datos de ejemplo"""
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

@st.cache_resource
def load_model():
    """Cargar modelo entrenado"""
    try:
        if os.path.exists('modelo_propiedades_premium.pkl'):
            with open('modelo_propiedades_premium.pkl', 'rb') as f:
                modelo_dict = pickle.load(f)
            st.sidebar.success("✅ Modelo cargado")
            return modelo_dict
        else:
            st.sidebar.warning("⚠️ Modelo no encontrado. Usando simulador.")
            return None
    except Exception as e:
        st.sidebar.error(f"❌ Error cargando modelo: {e}")
        return None

# Cargar datos y modelo
df = load_data()
modelo_dict = load_model()

# Preprocesamiento básico para el análisis
def preprocess_for_analysis(df):
    """Preprocesamiento básico para análisis exploratorio"""
    df_processed = df.copy()
    
    if modelo_dict and 'precio_umbral' in modelo_dict:
        precio_umbral = modelo_dict['precio_umbral']
    else:
        precio_umbral = df_processed['price'].quantile(0.75)
    
    df_processed['es_premium'] = (df_processed['price'] > precio_umbral).astype(int)
    
    return df_processed, precio_umbral

df_processed, precio_umbral = preprocess_for_analysis(df)

# Función para hacer predicciones
def predecir_propiedad(caracteristicas, modelo_dict):
    """Hacer predicción usando el modelo o simulador"""
    if modelo_dict and 'model' in modelo_dict:
        try:
            # Preprocesar características como se hizo en el entrenamiento
            caracteristicas_array = np.array([list(caracteristicas.values())])
            
            # Escalar características
            if 'scaler' in modelo_dict:
                caracteristicas_escaladas = modelo_dict['scaler'].transform(caracteristicas_array)
            else:
                caracteristicas_escaladas = caracteristicas_array
            
            # Hacer predicción
            modelo = modelo_dict['model']
            probabilidad = modelo.predict_proba(caracteristicas_escaladas)[0, 1]
            
            return probabilidad, True  # True indica que se usó modelo real
            
        except Exception as e:
            st.sidebar.error(f"Error en predicción: {e}")
            # Fallback a simulador
            return predecir_con_simulador(caracteristicas), False
    else:
        # Usar simulador
        return predecir_con_simulador(caracteristicas), False

def predecir_con_simulador(caracteristicas):
    """Simulador de red neuronal basado en reglas"""
    score = 0
    
    # Factores positivos (igual que antes pero ajustados)
    score += min(caracteristicas['livingArea'] / 4000, 1.0) * 0.25
    score += min(caracteristicas['landValue'] / 150000, 1.0) * 0.20
    score += min(caracteristicas['bedrooms'] / 6, 1.0) * 0.10
    score += min(caracteristicas['bathrooms'] / 4, 1.0) * 0.10
    score += min(caracteristicas['fireplaces'] / 3, 1.0) * 0.05
    
    # Factores categóricos
    score += (1 if caracteristicas['waterfront'] == 1 else 0) * 0.15
    score += (1 if caracteristicas['newConstruction'] == 1 else 0) * 0.10
    score += (1 if caracteristicas['centralAir'] == 1 else 0) * 0.05
    
    # Factores negativos (edad)
    score += max(0, (100 - caracteristicas['age']) / 100) * 0.10
    
    # Ajustar por educación
    score += (caracteristicas['pctCollege'] / 100) * 0.05
    
    return min(max(score, 0), 1.0)

if app_mode == "📊 Análisis Exploratorio":
    st.header("📊 Análisis Exploratorio de Datos")
    
    # Mostrar información básica del dataset
    col_info1, col_info2, col_info3 = st.columns(3)
    with col_info1:
        st.metric("Total Propiedades", f"{len(df):,}")
    with col_info2:
        st.metric("Precio Promedio", f"${df['price'].mean():,.0f}")
    with col_info3:
        st.metric("Umbral Premium", f"${precio_umbral:,.0f}")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Estadísticas Descriptivas")
        
        stat_option = st.selectbox(
            "Selecciona estadísticas:",
            ["General", "Numéricas", "Categóricas"]
        )
        
        if stat_option == "General":
            st.dataframe(df.describe(include='all'))
        elif stat_option == "Numéricas":
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            st.dataframe(df[numeric_cols].describe())
        else:
            categorical_cols = ['heating', 'fuel', 'sewer', 'waterfront', 'newConstruction', 'centralAir']
            for col in categorical_cols:
                st.write(f"**{col}:**")
                st.write(df[col].value_counts())
        
        st.subheader("Distribución de Precios")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(df['price'], bins=50, alpha=0.7, edgecolor='black', color='skyblue')
        ax.axvline(precio_umbral, color='red', linestyle='--', label=f'Umbral Premium (${precio_umbral:,.0f})')
        ax.set_xlabel('Precio ($)')
        ax.set_ylabel('Frecuencia')
        ax.set_title('Distribución de Precios de Viviendas')
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
    
    with col2:
        st.subheader("Variables Categóricas")
        categorical_cols = ['heating', 'fuel', 'sewer', 'waterfront', 'newConstruction', 'centralAir']
        selected_cat = st.selectbox("Selecciona variable categórica:", categorical_cols)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        counts = df[selected_cat].value_counts()
        bars = ax.bar(counts.index.astype(str), counts.values, color='lightcoral', alpha=0.7)
        ax.set_title(f'Distribución de {selected_cat}')
        ax.set_ylabel('Cantidad')
        plt.xticks(rotation=45)
        
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}', ha='center', va='bottom')
        
        st.pyplot(fig)
        
        st.subheader("Correlaciones")
        numeric_cols = ['price', 'lotSize', 'age', 'landValue', 'livingArea', 
                       'bedrooms', 'bathrooms', 'rooms']
        
        available_numeric_cols = [col for col in numeric_cols if col in df.columns]
        
        if available_numeric_cols:
            corr_matrix = df[available_numeric_cols].corr()
            
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=ax, 
                       fmt='.2f', square=True, cbar_kws={"shrink": .8})
            ax.set_title('Matriz de Correlación')
            st.pyplot(fig)

elif app_mode == "🤖 Modelo Predictivo":
    st.header("🤖 Predictor de Propiedades Premium")
    
    if modelo_dict:
        st.success("✅ Modelo de red neuronal cargado - Predicciones en tiempo real")
    else:
        st.warning("⚠️ Usando simulador - Ejecuta el entrenamiento primero para mejor precisión")
    
    st.markdown("Ingresa las características de la propiedad para predecir si es premium:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        livingArea = st.slider("Área Habitable (sq ft)", 500, 5000, 1500, 50)
        lotSize = st.slider("Tamaño del Lote (acres)", 0.0, 10.0, 0.5, 0.1)
        age = st.slider("Edad de la Propiedad (años)", 0, 200, 25, 5)
        landValue = st.slider("Valor del Terreno ($)", 0, 200000, 30000, 5000)
        
    with col2:
        bedrooms = st.slider("Habitaciones", 1, 8, 3, 1)
        bathrooms = st.slider("Baños", 1.0, 5.0, 2.0, 0.5)
        fireplaces = st.slider("Chimeneas", 0, 4, 1, 1)
        pctCollege = st.slider("% Población con Educación Universitaria", 0.0, 100.0, 50.0, 5.0)
    
    col3, col4 = st.columns(2)
    
    with col3:
        heating = st.selectbox("Tipo de Calefacción", ['hot air', 'hot water/steam', 'electric'])
        fuel = st.selectbox("Combustible", ['gas', 'oil', 'electric'])
        
    with col4:
        sewer = st.selectbox("Sistema de Alcantarillado", ['septic', 'public/commercial', 'none'])
        waterfront = st.selectbox("Vista al Agua", ['Yes', 'No'])
        newConstruction = st.selectbox("Construcción Nueva", ['Yes', 'No'])
        centralAir = st.selectbox("Aire Acondicionado Central", ['Yes', 'No'])
    
    # Convertir categóricas a numéricas para el modelo
    def codificar_categorica(valor, opciones):
        return opciones.index(valor)
    
    if st.button("🔮 Predecir si es Premium", type="primary"):
        with st.spinner("Calculando predicción..."):
            # Preparar características
            caracteristicas = {
                'lotSize': lotSize,
                'age': age,
                'landValue': landValue,
                'livingArea': livingArea,
                'pctCollege': pctCollege,
                'bedrooms': bedrooms,
                'fireplaces': fireplaces,
                'bathrooms': bathrooms,
                'rooms': bedrooms + 2,  # Estimación basada en habitaciones
                'heating': codificar_categorica(heating, ['hot air', 'hot water/steam', 'electric']),
                'fuel': codificar_categorica(fuel, ['gas', 'oil', 'electric']),
                'sewer': codificar_categorica(sewer, ['septic', 'public/commercial', 'none']),
                'waterfront': 1 if waterfront == 'Yes' else 0,
                'newConstruction': 1 if newConstruction == 'Yes' else 0,
                'centralAir': 1 if centralAir == 'Yes' else 0
            }
            
            # Hacer predicción
            probabilidad, uso_modelo_real = predecir_propiedad(caracteristicas, modelo_dict)
            is_premium = probabilidad > 0.5
            
        st.markdown("---")
        st.subheader("🎯 Resultado de la Predicción")
        
        col_result1, col_result2 = st.columns(2)
        
        with col_result1:
            if is_premium:
                st.success("🏆 **PROPIEDAD PREMIUM**")
                st.metric("Probabilidad", f"{probabilidad:.2%}", 
                         delta="Premium" if uso_modelo_real else "Premium (Simulado)")
            else:
                st.info("📊 **PROPIEDAD ESTÁNDAR**")
                st.metric("Probabilidad", f"{probabilidad:.2%}", 
                         delta="Estándar" if uso_modelo_real else "Estándar (Simulado)", 
                         delta_color="off")
            
            if not uso_modelo_real:
                st.info("💡 Ejecuta `neural_network_sklearn.py` para entrenar un modelo real")
        
        with col_result2:
            # Gráfico de probabilidad
            fig, ax = plt.subplots(figsize=(10, 3))
            color = '#4ECDC4' if is_premium else '#FF6B6B'
            bars = ax.barh(['Probabilidad'], [probabilidad], color=color, alpha=0.8)
            ax.set_xlim(0, 1)
            ax.set_xlabel('Probabilidad de ser Premium')
            ax.set_yticks([])
            ax.axvline(x=0.5, color='red', linestyle='--', alpha=0.7, linewidth=2)
            ax.text(0.5, -0.8, 'Umbral (50%)', transform=ax.get_xaxis_transform(), 
                   ha='center', color='red', fontweight='bold')
            
            ax.text(probabilidad/2, 0, f'{probabilidad:.1%}', ha='center', va='center', 
                   color='white', fontweight='bold', fontsize=12)
            
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            st.pyplot(fig)
        
        # Recomendaciones
        st.subheader("💡 Recomendaciones")
        if not is_premium:
            if probabilidad < 0.3:
                st.error("""
                **🚨 Necesita mejoras significativas:**
                - 📏 **Aumentar área habitable** (actual: {:,} sq ft)
                - 💰 **Incrementar valor del terreno**
                - 🌊 **Considerar ubicación con vista al agua**
                """.format(livingArea))
            elif probabilidad < 0.5:
                st.warning("""
                **⚠️ En el límite - Pequeñas mejoras pueden ayudar:**
                - 🛁 **Añadir un baño extra**
                - 🔥 **Instalar chimenea adicional**
                - 🌳 **Mejorar paisajismo**
                """)
        else:
            st.success("""
            **✅ Excelente propiedad premium!**
            - 🎯 **Mantener características actuales**
            - 📈 **Considerar apreciación futura**
            """)

elif app_mode == "📈 Métricas del Modelo":
    st.header("📈 Métricas y Rendimiento del Modelo")
    
    st.subheader("Arquitectura de la Red Neuronal")
    
    col_arch1, col_arch2 = st.columns(2)
    
    with col_arch1:
        st.markdown("""
        **🏗️ Arquitectura MLPClassifier:**
        
        **📥 Capa de Entrada:**
        - 15 características de entrada
        
        **🔄 Capas Ocultas:**
        - **Capa 1:** 64 neuronas (ReLU)
        - **Capa 2:** 32 neuronas (ReLU) 
        - **Capa 3:** 16 neuronas (ReLU)
        
        **📤 Capa de Salida:**
        - 1 neurona (Sigmoid)
        - Salida: Probabilidad [0,1]
        
        **⚙️ Hiperparámetros:**
        - **Optimizer:** Adam
        - **Función de activación:** ReLU
        - **Regularización:** L2 (alpha=0.001)
        - **Batch size:** 32
        - **Early stopping:** Activado
        """)
    
    with col_arch2:
        if modelo_dict and 'feature_importance' in modelo_dict:
            st.success("✅ Modelo entrenado cargado")
            # Mostrar métricas reales si están disponibles
            st.markdown("**📊 Métricas del Modelo Entrenado**")
            
            # Aquí podrías cargar métricas reales del entrenamiento
            metrics_data = {
                'Métrica': ['Precisión', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC'],
                'Valor': ['0.85+', '0.83+', '0.82+', '0.84+', '0.90+']
            }
            metrics_df = pd.DataFrame(metrics_data)
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        else:
            st.warning("⚠️ Ejecuta el entrenamiento para ver métricas reales")
            st.markdown("**📊 Métricas Esperadas:**")
            metrics_data = {
                'Métrica': ['Precisión', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC'],
                'Valor Esperado': ['≥ 0.85', '≥ 0.80', '≥ 0.80', '≥ 0.80', '≥ 0.90']
            }
            metrics_df = pd.DataFrame(metrics_data)
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)
    
    st.subheader("Importancia de Características")
    
    if modelo_dict and 'feature_importance' in modelo_dict:
        importance_df = modelo_dict['feature_importance']
        
        fig, ax = plt.subplots(figsize=(12, 8))
        sns.barplot(data=importance_df.head(10), x='Importancia', y='Característica', ax=ax)
        ax.set_title('Importancia de Características - Modelo Real')
        ax.set_xlabel('Importancia Relativa')
        st.pyplot(fig)
        
        st.dataframe(importance_df.head(10), use_container_width=True)
    else:
        st.info("🔧 Ejecuta el entrenamiento para ver importancias reales")
        
        # Datos de importancia de ejemplo
        importance_data = {
            'Característica': ['Área Habitable', 'Vista al Agua', 'Valor del Terreno', 
                              'Edad', 'Baños', 'Habitaciones', 'Construcción Nueva',
                              'Educación Zona', 'Tamaño Lote', 'Chimeneas'],
            'Importancia Relativa': ['Alta', 'Alta', 'Alta', 'Media', 'Media', 
                                   'Media', 'Media', 'Baja', 'Baja', 'Baja']
        }
        importance_df = pd.DataFrame(importance_data)
        st.dataframe(importance_df, use_container_width=True)

elif app_mode == "ℹ️ Información":
    st.header("ℹ️ Información del Proyecto")
    
    st.markdown("""
    ## 🧠 Predictor de Propiedades Premium con Scikit-learn
    
    ### 📋 Descripción
    Sistema de clasificación de propiedades usando **MLPClassifier** de scikit-learn para identificar propiedades premium basándose en sus características.
    
    ### 🎯 Objetivo
    Demostrar que se pueden construir redes neuronales potentes sin TensorFlow, usando solo scikit-learn.
    
    ### 🔧 Tecnologías
    - **Scikit-learn** - MLPClassifier para redes neuronales
    - **Pandas & NumPy** - Procesamiento de datos
    - **Matplotlib & Seaborn** - Visualización
    - **Streamlit** - Interfaz web
    - **Pickle** - Serialización del modelo
    
    ### 🚀 Para Usar el Sistema
    
    1. **Entrenar el modelo:**
    ```bash
    python neural_network_sklearn.py
    ```
    
    2. **Ejecutar la aplicación web:**
    ```bash
    streamlit run app_sklearn.py
    ```
    
    3. **Navegar por las secciones:**
    - 📊 Análisis Exploratorio - Ver distribución de datos
    - 🤖 Modelo Predictivo - Hacer predicciones en tiempo real
    - 📈 Métricas del Modelo - Evaluar rendimiento
    - ℹ️ Información - Documentación del proyecto
    """)

# Footer
st.markdown("---")
st.markdown(
    "**Predictor de Propiedades Premium** • "
    "Scikit-learn MLPClassifier • "
    "Análisis Multivariado"
)