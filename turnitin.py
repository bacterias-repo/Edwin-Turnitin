# **************************************** Dependencias Interfaz
from st_aggrid import AgGrid, GridOptionsBuilder
from streamlit_pdf_viewer import pdf_viewer
from io import BytesIO
import streamlit as st

# **************************************** Dependencias Extracción de texto
import pdfplumber
import re

# **************************************** Dependencias Análisis de datos
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import pandas as pd
import spacy
import nltk

# **************************************** Dependencias ML
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.linear_model import SGDClassifier
import joblib

# **************************************** Dependencias MongoDB
from dotenv import load_dotenv
import pymongo
import os

# **************************************** Carga de Info
nlp = spacy.load('es_core_news_md')
load_dotenv()

# **************************************** Variables globales
clases_tipo = ["Copia directa", "Parafraseo incorrecto", "Citación incorrecta", "Otro tipo"]
clases_severidad = ["Alta", "Media", "Baja"]
mongodb_uri = os.getenv('MONGODB_URI')
cliente = pymongo.MongoClient(mongodb_uri)
base_de_datos = cliente['Edwin-Turnitin']
coleccion_responses = base_de_datos['responses']

CARPETA_MODELOS = 'modelos'
modelo_severidad_path = os.path.join(CARPETA_MODELOS, 'modelo_severidad.pkl')
vectorizador_severidad_path = os.path.join(CARPETA_MODELOS, 'vectorizador_severidad.pkl')
modelo_tipo_path = os.path.join(CARPETA_MODELOS, 'modelo_tipo.pkl')
vectorizador_tipo_path = os.path.join(CARPETA_MODELOS, 'vectorizador_tipo.pkl')
use_models = False



# **************************************** Funciones
def guardar_data(reporte_turnitin, data_corregida):
    # Convertir el DataFrame a un formato adecuado para MongoDB (listas de diccionarios)
    data_dict = data_corregida.to_dict(orient='records')
    
    # Insertar los datos en MongoDB
    try:
        # Agregar un campo adicional al diccionario para identificar el reporte
        for item in data_dict:
            item['reporte_turnitin'] = reporte_turnitin.name
        
        # Insertar los datos en la colección
        coleccion_responses.insert_many(data_dict)
        print("Datos guardados correctamente en MongoDB.")
    except Exception as e:
        print(f"Error al guardar en MongoDB: {e}")


    # Definir la ruta donde se guardará el archivo
    carpeta_destino = "reportes_analizados"
    archivo_nombre = reporte_turnitin.name
    ruta_guardado = os.path.join(carpeta_destino, archivo_nombre)
    
    # Guardar el archivo en la carpeta
    with open(ruta_guardado, "wb") as f:
        f.write(reporte_turnitin.getbuffer())



def reentrenar_modelos():
    retrain = False
    reportes_unicos = len(coleccion_responses.distinct("reporte_turnitin"))
    if reportes_unicos > 100:
        #coleccion_responses.delete_many({})
        retrain = True
        
    return retrain

def actualizar_modelos():
    # Obtener todos los documentos de la colección
    documentos = coleccion_responses.find()
        
    # Crear una lista con los campos específicos de cada documento
    data = []
    for doc in documentos:
        data.append({'texto_plagiado': doc.get('texto_plagiado', ''),
                     'severidad': doc.get('severidad', ''),
                     'tipo': doc.get('tipo', ''),
                     'recomendación': doc.get('recomendación', '')})
        
    # Crear un DataFrame con la lista de datos
    df = pd.DataFrame(data)

    entrenar_y_guardar_modelos(df)

def cargar_modelos():
    # Intentar cargar los modelos y vectorizadores
    try:
        modelo_severidad = joblib.load(modelo_severidad_path)
        vectorizador_severidad = joblib.load(vectorizador_severidad_path)
        modelo_tipo = joblib.load(modelo_tipo_path)
        vectorizador_tipo = joblib.load(vectorizador_tipo_path)
        print("Modelos y vectorizadores cargados correctamente.")
        return modelo_severidad, vectorizador_severidad, modelo_tipo, vectorizador_tipo
    except FileNotFoundError:
        print("No se encontraron los modelos o los vectorizadores. Asegúrate de haber entrenado y guardado los modelos previamente.")
        return None, None, None, None


def entrenar_y_guardar_modelos(df):
    # Asegurarse de que las columnas necesarias están presentes
    if 'texto_plagiado' not in df.columns or 'severidad' not in df.columns or 'tipo' not in df.columns:
        raise ValueError("El DataFrame debe contener las columnas 'texto_plagiado', 'severidad' y 'tipo'.")

    # Cargar los modelos y vectorizadores (o crearlos desde cero si no existen)
    if os.path.exists(modelo_severidad_path) and os.path.exists(vectorizador_severidad_path) and os.path.exists(modelo_tipo_path) and os.path.exists(vectorizador_tipo_path):
        modelo_severidad = joblib.load(modelo_severidad_path)
        vectorizador_severidad = joblib.load(vectorizador_severidad_path)
        modelo_tipo = joblib.load(modelo_tipo_path)
        vectorizador_tipo = joblib.load(vectorizador_tipo_path)
        print("Modelos y vectorizadores cargados correctamente.")
    else:
        # Si no existen, se crea y entrena desde cero
        print("No se encontraron los modelos o los vectorizadores. Entrenando desde cero...")
        modelo_severidad = SGDClassifier(max_iter=1000, tol=1e-3)
        modelo_tipo = SGDClassifier(max_iter=1000, tol=1e-3)
        
        # Usamos la lista de stopwords en español de NLTK
        stop_words_espanol = stopwords.words('spanish')
        vectorizador_severidad = TfidfVectorizer(stop_words=stop_words_espanol)
        vectorizador_tipo = TfidfVectorizer(stop_words=stop_words_espanol)

    # Extraer los textos, severidades y tipos del DataFrame
    textos = df['texto_plagiado'].astype(str)  # Convertir en cadena de texto
    severidades = df['severidad']
    tipos = df['tipo']

    # Si no existían los modelos, se entrenan desde cero
    if not os.path.exists(modelo_severidad_path):
        # Vectorizamos los textos
        textos_vectorizados_severidad = vectorizador_severidad.fit_transform(textos)
        textos_vectorizados_tipo = vectorizador_tipo.fit_transform(textos)

        # Entrenamos los modelos desde cero
        modelo_severidad.fit(textos_vectorizados_severidad, severidades)
        modelo_tipo.fit(textos_vectorizados_tipo, tipos)
    else:
        # Si ya existen los modelos, realizamos el reentrenamiento (aprendizaje incremental)
        textos_vectorizados_severidad = vectorizador_severidad.transform(textos)
        textos_vectorizados_tipo = vectorizador_tipo.transform(textos)

        modelo_severidad.partial_fit(textos_vectorizados_severidad, severidades, classes=clases_severidad)
        modelo_tipo.partial_fit(textos_vectorizados_tipo, tipos, classes=clases_tipo)

    # Guardar los modelos y los vectorizadores actualizados en la carpeta 'modelos'
    joblib.dump(modelo_severidad, modelo_severidad_path)
    joblib.dump(vectorizador_severidad, vectorizador_severidad_path)
    joblib.dump(modelo_tipo, modelo_tipo_path)
    joblib.dump(vectorizador_tipo, vectorizador_tipo_path)   


@st.cache_data
def download_model_and_stopword():
    # Cargar el modelo de spaCy en español    
    nltk.download('stopwords')
    nltk.download('punkt_tab')

def remover_stopwords(texto):
    stop_words = set(stopwords.words('spanish'))  # Stopwords en español
    return ' '.join([word for word in word_tokenize(texto) if word.lower() not in stop_words])

def determinar_severidad(texto):
    texto = remover_stopwords(texto)  # Remover stopwords

    texto_stop_words = len([word for word in word_tokenize(texto) if word in stopwords.words('spanish')])
    texto_sin_stopwords = len(word_tokenize(texto))

    if texto_sin_stopwords == 0:
        return "Baja"  # Si el texto queda vacío sin stopwords, se considera baja severidad

    razon_stopwords = texto_stop_words / texto_sin_stopwords

    if razon_stopwords > 0.7:
        return "Alta"  # Razon > 0.7 alta severidad
    elif razon_stopwords > 0.3:
        return "Media"  # Razon > 0.3 y <= 0.7 media severidad
    else:
        return "Baja"  # Razon <= 0.3 baja severidad


# Función para detectar el tipo de plagio utilizando spaCy
def determinar_tipo(texto):    
    if use_models:
        # Cargar el modelo y el vectorizador
        try:
            modelo_tipo = joblib.load(modelo_tipo_path)
            vectorizador_tipo = joblib.load(vectorizador_tipo_path)
        except FileNotFoundError:
            return "Error: Modelos no encontrados. Asegúrate de haber entrenado y guardado los modelos."

        # Vectorizar el texto y realizar la predicción
        texto_vectorizado = vectorizador_tipo.transform([texto])
        prediccion_tipo = modelo_tipo.predict(texto_vectorizado)[0]
        return prediccion_tipo
    
    # Analizar el texto con spaCy
    doc = nlp(texto)

    # Verificar si las similitudes son altas o si hay dependencia directa en términos clave
    coincidencias = []
    for token in doc:
        if token.dep_ in ['nsubj', 'dobj', 'iobj'] and token.lemma_ not in clases_tipo:
            coincidencias.append(token.lemma_)

    # Basándonos en coincidencias detectadas, asignar un tipo de plagio
    if len(coincidencias) > 0:
        return "Copia directa" if len(coincidencias) > 0 else "Parafraseo incorrecto"
    elif "cita" in texto.lower():
        return "Citación incorrecta"
    else:
        return "Otro tipo"

def determinar_recomendacion(severidad, tipo, texto):
    if severidad == "Alta":
        if tipo == "Copia directa":
            return "Revisar el texto y citar adecuadamente las fuentes."
        elif tipo == "Parafraseo incorrecto":
            return "Reescribir el texto con ideas propias y evitando copiar de fuentes directas."
        elif tipo == "Citación incorrecta":
            return "Asegurarse de seguir el formato de citación correcto."
        else:
            return "Revise el texto para evitar cualquier forma de plagio."
    elif severidad == "Media":
        if tipo == "Copia directa":
            return "Considerar parafrasear o agregar citas adecuadas para evitar el plagio."
        elif tipo == "Parafraseo incorrecto":
            return "Verificar que la parafraseo sea correcto y genuino."
        elif tipo == "Citación incorrecta":
            return "Corregir las citas siguiendo el formato apropiado."
        else:
            return "Revisar el texto para reducir las coincidencias y mejorar la originalidad."
    elif severidad == "Baja":
        return "El texto tiene una baja probabilidad de plagio. Sin embargo, verificar fuentes podría ayudar."

# Función principal para analizar el diccionario
def analizar_datos(data):
    resultado = {}

    if reentrenar_modelos():
        actualizar_modelos()

    for key, textos in data.items():
        resultado[key] = []
        for texto in textos:
            text_ = " ".join(texto)
            texto = [x for x in texto if x is not None]
            severidad = determinar_severidad(text_)
            tipo = determinar_tipo(text_)
            recomendacion = determinar_recomendacion(severidad, tipo, text_)

            resultado[key].append({
                'texto_plagiado': text_,
                'severidad': severidad,
                'tipo': tipo,
                'recomendación': recomendacion
            })

    return resultado

def extraer_encabezado(contenido):
    encabezado = {}
    if len(contenido) >= 3:
        encabezado['nombre'] = contenido[1]
        encabezado['archivo'] = contenido[2]
    return encabezado

def extraer_detalles_documento(contenido):
    return contenido

def extraer_fuentes_principales(contenido):
    fuentes = ['Internet', 'Trabajos del', 'Publicaciones']
    fuentes_completas = {}

    contador_iteraciones_sin_fuentes = 0
    ultima_linea_con_fuente = None

    for i, linea in enumerate(contenido):
        fuente_encontrada = False
        for fuente in fuentes:
            if fuente in linea:
                fuente_encontrada = True
                # Extraer el número asociado a la fuente
                partes = linea.split(' ')
                if partes[0].isdigit():
                    numero = partes[0]  # El número aparece antes de la fuente
                else:
                    numero = None  # En caso de que no haya número

                if numero:
                    # Determinar cuántas líneas adicionales guardar para el contenido
                    lineas_a_saltar = 2 if fuente == 'Trabajos del' else 1
                    contenido_asociado = []

                    for j in range(1, lineas_a_saltar + 1):
                        if i + j < len(contenido):  # Asegurarse de que haya suficientes líneas siguientes
                            contenido_asociado.append(contenido[i + j])

                    # Agregar al diccionario con el número como clave
                    fuentes_completas[numero] = {
                        'type': fuente,
                        'contenido': contenido_asociado
                    }
                break

        if fuente_encontrada:
            contador_iteraciones_sin_fuentes = 0  # Resetear el contador si se encuentra una fuente
        else:
            contador_iteraciones_sin_fuentes += 1

        if contador_iteraciones_sin_fuentes == 4:
            ultima_linea_con_fuente = i  # Guardar el índice de la última línea donde se encontró una fuente

    return fuentes_completas, ultima_linea_con_fuente

def analizar_contenido(contenido):
    # Diccionario para almacenar el resultado
    result_dict = {}

    # Dividir el texto en líneas
    lines = contenido.split("\n")

    # Iterar sobre las líneas y verificar las condiciones
    for i in range(len(lines)):
        line = lines[i]
        parts = line.split(maxsplit=1)  # Partir la línea en número y el resto
        if len(parts) < 2:
            continue  # Salta las líneas que no tienen número o texto
        number, text = parts
        if number.isdigit() and len(text.split()) >= 5:
            key = number
            value = lines[i-1] if i > 0 else None, line, lines[i+1] if i < len(lines) - 1 else None
            if key in result_dict:
                result_dict[key].append(value)
            else:
              result_dict[key] = [value]

    return result_dict

def extract_data(pdf_path):
    try:
        contenido = ""
        with pdfplumber.open(pdf_path) as pdf:
            for pagina in pdf.pages:
                contenido += pagina.extract_text() + "\n"
    except Exception as e:
        print(f"Error al leer el PDF: {e}")

    content = contenido.strip()

    fuentes_principales, idx = extraer_fuentes_principales(content.splitlines()[39:])

    # Inicializar el diccionario con las claves y valores vacíos
    datos = {
        "encabezado": extraer_encabezado(content.splitlines()[:6]),
        "detalles_documento": extraer_detalles_documento(content.splitlines()[6:39]),
        "fuentes_principales": fuentes_principales,
        "contenido": analizar_contenido("\n".join(content.splitlines()[idx+43:]))
    }

    return datos

@st.cache_data
def extract_text_from_pdf(file):
    data = extract_data(file)
    resultados = analizar_datos(data['contenido'])
    return resultados

def save_dataframe_to_excel(df):
    output = BytesIO()
    with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
        df.to_excel(writer, index=False, sheet_name='Sheet1')
    output.seek(0)
    return output


def main():
    st.title("Sistema De Recomendaciones para Evitar el plagio")
    st.header("Versión Beta 1.0")
    st.text("El sistema actualmente analiza reportes de Turnitin y devuelve el numero de fuente asignado por Turnitin"
            ", así como la severidad del plagio, el tipo de plagio y la recomendación al alumno.")

    st.text("Docente: Ayúdanos a entrenar el sistema. Revisa los resulados arrojados por el sistema y corrije lo que"
            " sea necesario. Así el sistema irá mejorando gradualmente los resultados."
            "\n\nNota: El sistema se actualiza cada 100 entradas.")
    
    uploaded_file = st.file_uploader("Sube tu archivo PDF - Reporte de Turnitin", type="pdf")

    download_model_and_stopword()
    
    if uploaded_file is not None:
        with st.spinner('Analizando el PDF...'):
            results = extract_text_from_pdf(uploaded_file)
            # Convertir el diccionario a un DataFrame
            rows = []
            for key, value in results.items():
                for item in value:
                    item['fuente'] = key
                    rows.append(item)

            df = pd.DataFrame(rows)
            df = df[['fuente', 'texto_plagiado', 'severidad', 'tipo', 'recomendación']]
            file_exists = True

        st.subheader("Por favor, revisa y selecciona la categoría correcta")
        st.text("Cada celda tiene opciones predefinidas para facilitar el etiquetado.")
        st.text("Si considera que falta una opción, comunicarse con Edwin.")
        st.text("\n\n")
        st.text("La columna fuente indica el número natural de la fuente de plagio identificada por Turnitin"
                "\nDebajo encontrará el PDF para buscar la fuente de plagio"
                "\nSe debe modificar cuando el sistema no haya identificado correctamente el plagio y la sugerencia")

        # Configurar Ag-Grid
        gb = GridOptionsBuilder.from_dataframe(df)
        gb.configure_column("severidad", editable=True, cellEditor="agSelectCellEditor",
                            cellEditorParams={"values": clases_severidad})
        gb.configure_column("tipo", editable=True, cellEditor="agSelectCellEditor",
                            cellEditorParams={"values": clases_tipo})
        gb.configure_column("recomendación", editable=True, cellEditor="agSelectCellEditor",
                            cellEditorParams={"values": ["Rehacer", "Revisar", "Aceptar"]})
        gb.configure_default_column(editable=True)
        grid_options = gb.build()

        # Renderizar Ag-Grid
        grid_response = AgGrid(
            df,
            gridOptions=grid_options,
            enable_enterprise_modules=False,
            update_mode="MODEL_CHANGED",
            editable=True,
            height=400,
            theme="streamlit",
        )

        # Obtener el DataFrame editado
        edited_df = pd.DataFrame(grid_response["data"])

       # Crear un botón para guardar los datos
        if st.button("Guardar Data"):
            # Llamar a la función guardar_data cuando el botón sea presionado
            guardar_data(uploaded_file, edited_df)
            st.success("Datos guardados exitosamente.\n¡Muchas gracias por tu apoyo!")

        pdf_viewer(uploaded_file.getvalue())
            

if __name__ == "__main__":
    main()
