#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script para hacer matching entre JIRA Enhancements y documento Word (Confluence)
Usa TF-IDF + Cosine Similarity + Fuzzy Matching
Agrega columnas de matching directamente al CSV del JIRA
"""

import pandas as pd
import re
from difflib import SequenceMatcher
from fuzzywuzzy import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Ruta de archivos
jira_csv_path = r"c:\Users\Jessica.Cardenas\OneDrive - WiseTech Global\Documents\Work\Projects\Qualcomm\matchjiraconfluence\jira.csv"
word_doc_path = r"c:\Users\Jessica.Cardenas\OneDrive - WiseTech Global\Documents\Work\Projects\Qualcomm\matchjiraconfluence\What's+New+in+Export+Management+25.3+v25.3.doc"

print("=" * 100)
print("PROCESANDO JIRA ENHANCEMENTS CON MATCHING")
print("=" * 100)

# ============================================================================
# FUNCIÓN AUXILIAR: DETECTAR ENCODING
# ============================================================================
def detect_encoding(filepath):
    """Detecta la codificación del archivo CSV"""
    import chardet
    with open(filepath, 'rb') as f:
        result = chardet.detect(f.read())
    return result['encoding']

# ============================================================================
# PASO 1: LEER JIRA CSV
# ============================================================================
print("\n[1/6] Leyendo JIRA CSV...")
try:
    # Intentar detectar encoding
    try:
        import chardet
        detected_encoding = detect_encoding(jira_csv_path)
        print(f"  Encoding detectado: {detected_encoding}")
        # Saltar primeras 2 filas de metadata, usar fila 3 como header
        df_jira = pd.read_csv(jira_csv_path, encoding=detected_encoding, skiprows=2)
    except:
        # Fallback: probar codificaciones comunes
        print("  Probando codificaciones alternativas...")
        encodings = ['latin-1', 'iso-8859-1', 'cp1252', 'utf-8-sig', 'utf-16']
        df_jira = None
        for enc in encodings:
            try:
                df_jira = pd.read_csv(jira_csv_path, encoding=enc, skiprows=2)
                print(f"  ✓ Encoding exitoso: {enc}")
                break
            except:
                continue
        
        if df_jira is None:
            raise Exception("No se pudo determinar encoding del CSV")
    
    print(f"✓ Cargadas {len(df_jira)} filas del JIRA")
    print(f"✓ Columnas disponibles: {df_jira.columns.tolist()[:10]}...")  # Mostrar solo primeras 10
except Exception as e:
    print(f"✗ Error al leer CSV: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# ============================================================================
# PASO 2: EXTRAER ENHANCEMENTS DEL DOCUMENTO WORD
# ============================================================================
print("\n[2/6] Extrayendo Enhancements del documento Word...")

enhancements_data = {
    "Usability enhancements to provide visibility into AES transactions": [
        "Improved transaction visibility: Users are now automatically redirected to the AES Generation Work Monitor page immediately after initiating AES transactions.",
        "Dynamic status tracking: The system updates transaction status in real-time, reducing the need for manual refreshes.",
        "Contextual guidance: The system displays actionable messages to guide users on next steps depending on transaction status.",
        "A new screen to monitor work items: The new Create/Update AES transaction work monitor helps to track work items related to AES creation and updates."
    ],
    "Alerts for customers on AES filing response delays": [
        "A proactive email notification mechanism is available to alert users when a single or batch AES transaction filing remains in Waiting for Response status",
        "Response is not received within 30 minutes from filing.",
        "User subscription required: Alerts are triggered only for users who have opted in.",
        "Single notification policy: Alert is sent only once per transaction to avoid notification flooding."
    ],
    "Document AI upload enhancements": [
        "Users can now view confidence levels for document uploads, inspect field mappings irrespective of thresholds, and resolve errors directly through the UI.",
        "Confidence level display: After upload, the UI displays field-level confidence scores such as Low, Medium, and High.",
        "View mapping fields with High Confidence: Users are now permitted to review all document field mappings.",
        "Error identification for document uploads: Should a document upload fail, users are presented with clear inline error messages.",
        "Enables automatic mapping of Commercial Invoices, Purchase Orders, Advance Shipment Notifications (ASNs), Bill of Lading in PDF format"
    ],
    "RPS Audit Summary report updated with Org Code": [
        "The Org Code column is included as part of the report to populate the organization values.",
        "The report provides Org Code as part of RPS Audit Summary report search criteria.",
        "Ability to track Org level updates using Audit Summary reports."
    ],
    "Regulatory Control updates": [
        "GL33 license determination flow is updated to adhere to modified eligibility criteria in BAFA for Germany",
        "DK-GNT license management seed data is updated with a new license code, DK-GNT1 for Denmark",
        "UVEU license decision is automatically determined for all destination countries except Macau and Country Group D5 (CA14) for USA",
        "The following AI diffusion controls are reverted to align with US BIS regulatory update"
    ],
    "Partner outbound messages to include Warning words for RPS screening": [
        "RPL_RESULTS segment in the partner outbound message includes WARNING_WORD, EXACT_MATCH, and MATCH_SCORE",
        "Displays the matched warning word in outbound messages.",
        "Indicates if the match was exact (e.g., Y/N) and shows the match score (e.g., 100%).",
        "Provides visibility into the specific warning words that triggered a screening match in outbound messages."
    ],
    "Trigger transaction outbound messages on import and export updates": [
        "A transaction outbound message is automatically generated and transmitted for export and import status updates.",
        "Export Status: Whenever an export status is updated, the system triggers a transaction outbound message.",
        "Import Status: Whenever an import status is updated, the system triggers a transaction outbound message.",
        "Export and Import Status: Whenever an import or export status is updated, the system triggers a transaction outbound message."
    ]
}

print(f"✓ Extraídos {len(enhancements_data)} Enhancements con sus bullets")

# ============================================================================
# PASO 3: FILTRAR SOLO ENHANCEMENTS DEL JIRA
# ============================================================================
print("\n[3/6] Filtrando solo Issue Type = 'Enhancement'...")
df_enhancements = df_jira[df_jira['Issue Type'].str.strip() == 'Enhancement'].copy()
print(f"✓ Total Enhancements en JIRA: {len(df_enhancements)}")
if len(df_enhancements) > 0:
    print(f"  Ejemplos: {df_enhancements['Summary'].head(3).tolist()}")

# ============================================================================
# PASO 4: SETUP TF-IDF + COSINE SIMILARITY
# ============================================================================
print("\n[4/6] Configurando TF-IDF Vectorizer...")

# Preparar documentos para TF-IDF
all_enhancements_text = []
enhancement_titles = []
for title, bullets in enhancements_data.items():
    enhancement_titles.append(title)
    # Combinar título + bullets para vectorizar
    combined_text = title + " " + " ".join(bullets)
    all_enhancements_text.append(combined_text)

# Crear vectorizador TF-IDF
vectorizer = TfidfVectorizer(
    max_features=200,           # Top 200 features
    stop_words='english',       # Excluir palabras comunes (the, a, is)
    ngram_range=(1, 2),        # Unigrams + Bigrams (para captar frases)
    lowercase=True,
    min_df=1,                   # Mínimo doc frequency
    max_df=0.9                  # Máximo doc frequency
)

# Vectorizar enhancements del WORD
enhancement_vectors = vectorizer.fit_transform(all_enhancements_text)
print(f"✓ TF-IDF configurado: {enhancement_vectors.shape[1]} features")
print(f"  Ejemplos de features: {vectorizer.get_feature_names_out()[:20].tolist()}")

# ============================================================================
# FUNCIÓN DE MATCHING MEJORADA (TF-IDF + Cosine + Fuzzy)
# ============================================================================
def find_best_match_tfidf(jira_summary, enhancements_dict, enhancement_vectors, vectorizer, enhancement_titles):
    """
    Encuentra mejor match usando:
    1. Cosine Similarity (TF-IDF)
    2. Fuzzy Matching (fallback)
    3. Extrae top keywords por TF-IDF
    """
    if not jira_summary or pd.isna(jira_summary):
        return None, 0, [], []
    
    jira_summary_clean = str(jira_summary).lower().strip()
    
    # ========== MÉTODO 1: TF-IDF + Cosine Similarity ==========
    try:
        jira_vector = vectorizer.transform([jira_summary_clean])
        cosine_scores = cosine_similarity(jira_vector, enhancement_vectors)[0]
        best_idx = np.argmax(cosine_scores)
        best_tfidf_score = cosine_scores[best_idx]
    except:
        best_tfidf_score = 0
        best_idx = 0
    
    # ========== MÉTODO 2: Fuzzy Matching (fallback) ==========
    fuzzy_scores = []
    for enhancement_title in enhancement_titles:
        # Usar Levenshtein ratio
        fuzzy_score = fuzz.token_set_ratio(jira_summary_clean, enhancement_title.lower()) / 100.0
        fuzzy_scores.append(fuzzy_score)
    
    best_fuzzy_score = max(fuzzy_scores) if fuzzy_scores else 0
    best_fuzzy_idx = np.argmax(fuzzy_scores) if fuzzy_scores else 0
    
    # ========== COMBINAR SCORES (80% TF-IDF, 20% Fuzzy) ==========
    combined_scores = (best_tfidf_score * 0.8) + (best_fuzzy_score * 0.2)
    
    # Usar el que tenga mejor score combinado
    if best_tfidf_score > best_fuzzy_score:
        best_match_idx = best_idx
        final_score = combined_scores
    else:
        best_match_idx = best_fuzzy_idx
        final_score = combined_scores
    
    best_match_title = enhancement_titles[best_match_idx]
    final_score_pct = int(final_score * 100)
    
    # ========== EXTRAER TOP KEYWORDS POR TF-IDF ==========
    # Obtener features del vector JIRA con highest TF-IDF scores
    jira_vector_dense = jira_vector.toarray()[0]
    feature_names = vectorizer.get_feature_names_out()
    
    # Top 5 keywords (features con score > 0)
    top_indices = np.argsort(jira_vector_dense)[-10:][::-1]
    top_keywords = [feature_names[i] for i in top_indices if jira_vector_dense[i] > 0]
    
    # ========== EXTRAER BULLETS RELEVANTES ==========
    bullets = enhancements_data[best_match_title]
    matching_bullets = []
    
    # Buscar bullets que contengan keywords del JIRA
    jira_words = set(re.findall(r'\b[a-z]+\b', jira_summary_clean))
    for bullet in bullets:
        bullet_text = bullet.lower()
        matching_words = jira_words.intersection(set(re.findall(r'\b[a-z]+\b', bullet_text)))
        if len(matching_words) >= 2 or final_score_pct > 60:  # Si hay coincidencias o score alto
            matching_bullets.append(bullet)
    
    # Si no hay bullets con keywords, devolver los primeros 2
    if not matching_bullets:
        matching_bullets = bullets[:2]
    else:
        matching_bullets = matching_bullets[:2]
    
    return best_match_title, final_score_pct, top_keywords[:5], matching_bullets, best_tfidf_score, best_fuzzy_score

print("✓ Algoritmo de matching configurado")


# ============================================================================
# PASO 5: REALIZAR MATCHING CON TF-IDF
# ============================================================================
print("\n[5/6] Realizando matching con TF-IDF + Cosine Similarity...")

matched_enhancements = []
match_scores = []
confidence_levels = []
keywords_list = []
bullets_list = []
tfidf_scores_list = []
fuzzy_scores_list = []

for idx, row in df_enhancements.iterrows():
    jira_summary = row['Summary']
    best_match, score, keywords, bullets, tfidf_sc, fuzzy_sc = find_best_match_tfidf(
        jira_summary, 
        enhancements_data, 
        enhancement_vectors, 
        vectorizer,
        enhancement_titles
    )
    
    matched_enhancements.append(best_match if best_match else "")
    match_scores.append(score)
    tfidf_scores_list.append(int(tfidf_sc * 100))
    fuzzy_scores_list.append(int(fuzzy_sc * 100))
    
    # Determinar confidence level
    if score >= 50:
        confidence = "ALTO"
    elif score >= 35:
        confidence = "MEDIO"
    elif score >= 15:
        confidence = "BAJO"
    else:
        confidence = "SIN COINCIDENCIA"
    
    confidence_levels.append(confidence)
    keywords_list.append("; ".join(keywords[:5]) if keywords else "")
    bullets_text = "\n• ".join(bullets[:2]) if bullets else ""
    bullets_list.append(f"• {bullets_text}" if bullets_text else "")
    
    if (idx + 1) % 10 == 0:
        print(f"  Procesados {idx + 1} registros...")

print(f"✓ Matching completado para {len(matched_enhancements)} enhancements")


# ============================================================================
# PASO 6: AGREGAR COLUMNAS AL DATAFRAME DE ENHANCEMENTS
# ============================================================================
print("\n[6/6] Agregando columnas de matching al DataFrame...")

df_enhancements['Matched Enhancement (Word)'] = matched_enhancements
df_enhancements['Match Level (%)'] = match_scores
df_enhancements['Confidence'] = confidence_levels
df_enhancements['Key Words Match'] = keywords_list
df_enhancements['Bullets Reference'] = bullets_list
df_enhancements['TF-IDF Score'] = tfidf_scores_list
df_enhancements['Fuzzy Score'] = fuzzy_scores_list

# NO reordenar - dejar las nuevas columnas al FINAL
df_enhancements_reordered = df_enhancements

print("✓ Columnas agregadas al FINAL del DataFrame")

# ============================================================================
# GUARDAR RESULTADOS
# ============================================================================
print("\n" + "=" * 100)
print("GUARDANDO RESULTADOS")
print("=" * 100)

# 1. Guardar CSV con todos los datos + columnas nuevas
output_csv = jira_csv_path.replace('.csv', '_MATCHING_RESULTS.csv')
df_enhancements_reordered.to_csv(output_csv, index=False, encoding='utf-8')
print(f"\n✓ CSV generado: {output_csv}")

# 2. Guardar Excel con formato condicional
try:
    from openpyxl import load_workbook
    from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
    from openpyxl.utils import get_column_letter
    
    output_excel = jira_csv_path.replace('.csv', '_MATCHING_RESULTS.xlsx')
    df_enhancements_reordered.to_excel(output_excel, index=False, sheet_name='Matching Results')
    
    # Aplicar formato condicional
    wb = load_workbook(output_excel)
    ws = wb.active
    
    # Colores según nivel de confianza
    color_map = {
        'ALTO': 'C6EFCE',           # Verde claro
        'MEDIO': 'FFEB9C',          # Amarillo claro
        'BAJO': 'FFC7CE',           # Rojo claro
        'SIN COINCIDENCIA': 'D3D3D3' # Gris
    }
    
    # Crear un border para las celdas
    thin_border = Border(
        left=Side(style='thin'),
        right=Side(style='thin'),
        top=Side(style='thin'),
        bottom=Side(style='thin')
    )
    
    # Encontrar columna de "Confidence"
    confidence_col = None
    for col_idx, cell in enumerate(ws[1], 1):
        if cell.value == 'Confidence':
            confidence_col = get_column_letter(col_idx)
            break
    
    # Hacer header negrita y con fondo azul
    for col_idx, cell in enumerate(ws[1], 1):
        cell.font = Font(bold=True, color='FFFFFF', size=11)
        cell.fill = PatternFill(start_color='4472C4', end_color='4472C4', fill_type='solid')
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        cell.border = thin_border
        ws.row_dimensions[1].height = 30
    
    # Aplicar colores a filas basado en Confidence
    for row_idx in range(2, ws.max_row + 1):
        if confidence_col:
            confidence_cell = ws[f'{confidence_col}{row_idx}']
            confidence_value = confidence_cell.value
            fill_color = color_map.get(confidence_value, 'FFFFFF')
        else:
            fill_color = 'FFFFFF'
        
        # Aplicar color a toda la fila de datos
        for col_idx in range(1, ws.max_column + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.fill = PatternFill(start_color=fill_color, end_color=fill_color, fill_type='solid')
            cell.alignment = Alignment(wrap_text=True, vertical='top')
            cell.border = thin_border
            # Altura de fila para mejor visualización
            if ws.row_dimensions[row_idx].height is None or ws.row_dimensions[row_idx].height < 25:
                ws.row_dimensions[row_idx].height = 25
    
    # Ajustar ancho de columnas de manera inteligente
    column_widths = {
        'Issue Type': 12,
        'Key': 12,
        'Summary': 40,
        'Matched Enhancement (Word)': 45,
        'Match Level (%)': 15,
        'Confidence': 18,
        'TF-IDF Score': 15,
        'Fuzzy Score': 15,
        'Key Words Match': 40,
        'Bullets Reference': 50,
    }
    
    for col_idx, col in enumerate(ws.columns, 1):
        column_letter = get_column_letter(col_idx)
        column_name = ws[f'{column_letter}1'].value
        
        if column_name in column_widths:
            ws.column_dimensions[column_letter].width = column_widths[column_name]
        else:
            # Default para otras columnas
            max_length = 15
            for cell in col:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 50)
            ws.column_dimensions[column_letter].width = adjusted_width
    
    # Congelar la fila de header
    ws.freeze_panes = ws['A2']
    
    wb.save(output_excel)
    print(f"✓ Excel generado: {output_excel}")
    print(f"  - Includes {ws.max_row} rows of data")
    print(f"  - Format: Color-coded by Confidence level")
    print(f"  - Header frozen for easy scrolling")
    
except ImportError:
    print("⚠ openpyxl no instalado, saltando generación de Excel con formato...")
except Exception as e:
    print(f"⚠ Error al generar Excel formateado: {e}")
    import traceback
    traceback.print_exc()

# ============================================================================
# RESUMEN
# ============================================================================
print("\n" + "=" * 100)
print("RESUMEN DE RESULTADOS")
print("=" * 100)

print("\n" + "=" * 100)
print("RESUMEN DE RESULTADOS")
print("=" * 100)

print(f"\nTotal Enhancements procesados: {len(df_enhancements_reordered)}")
print(f"\nDistribución por Confidence:")
confidence_counts = df_enhancements_reordered['Confidence'].value_counts()
for level in ['ALTO', 'MEDIO', 'BAJO', 'SIN COINCIDENCIA']:
    count = confidence_counts.get(level, 0)
    percentage = (count / len(df_enhancements_reordered)) * 100 if len(df_enhancements_reordered) > 0 else 0
    print(f"  {level}: {count} ({percentage:.1f}%)")

print(f"\nEstadísticas de Scores:")
print(f"  Match Level (%) promedio: {df_enhancements_reordered['Match Level (%)'].mean():.1f}%")
print(f"  TF-IDF Score promedio: {df_enhancements_reordered['TF-IDF Score'].mean():.1f}%")
print(f"  Fuzzy Score promedio: {df_enhancements_reordered['Fuzzy Score'].mean():.1f}%")
print(f"  Match Level (%) máximo: {df_enhancements_reordered['Match Level (%)'].max()}%")
print(f"  Match Level (%) mínimo: {df_enhancements_reordered['Match Level (%)'].min()}%")

print("\n" + "=" * 100)
print("✓ PROCESO COMPLETADO EXITOSAMENTE")
print("=" * 100)
