# Gemini PDF RAG Assistant

Aplicación web para consultar documentos PDF en lenguaje natural y abrir la página exacta que respalda cada respuesta. Usa FastAPI, LangChain, la API de Gemini y ChromaDB local. La interfaz combina HTML, Jinja, Tailwind CSS vía CDN y HTMX.

## Ejecutable para Windows

La versión para Windows de 64 bits incluye Python y las dependencias de la aplicación. [Descargar la última versión](https://github.com/kai8024/gemini-pdf-rag-assistant/releases/latest)

1. Descarga y extrae el archivo ZIP completo.
2. Abre `GeminiPDF.exe` en la carpeta extraída.
3. La primera vez, introduce tu clave de Google AI Studio en la consola. Después se abrirá el chat en tu navegador.
4. Para detener el servidor, presiona Ctrl+C en la consola.

La configuración y los PDF indexados se guardan en `%LOCALAPPDATA%\GeminiPDF`. Puedes usar `RAG_DATA_DIR` para elegir otro directorio. El ejecutable selecciona un puerto local libre y requiere acceso a Internet para comunicarse con Gemini y cargar los CDN de la interfaz.

## Características

- Carga y validación de PDF con indicador de progreso y una biblioteca de documentos indexados.
- Extracción de texto y división en fragmentos por página. La indexación detecta duplicados por el contenido del archivo.
- Búsqueda en toda la biblioteca o en el PDF seleccionado.
- Respuestas con citas verificadas contra los fragmentos recuperados y enlaces al PDF original. La aplicación indica cuando la evidencia es insuficiente.
- Persistencia local, API JSON documentada en OpenAPI y un contenedor de Python 3.11 para Render.

## Flujo RAG

```mermaid
flowchart LR
    A["PDF"] --> B["FastAPI · POST /upload"]
    B --> C["pypdf · extracción por página"]
    C --> D["LangChain · fragmentos con archivo y página"]
    D --> E["Gemini Embedding 2"]
    E --> F[("ChromaDB local")]
    B --> G[("PDF original")]
    H["Pregunta"] --> I["FastAPI · POST /chat"]
    I --> J["Embedding de la pregunta"]
    J --> F
    F --> K["Fragmentos relevantes"]
    K --> L["Gemini · respuesta con evidencia"]
    L --> M["Validación de evidencia y páginas"]
    M --> N["Respuesta y citas navegables"]
    G --> N
```

Cada fragmento conserva el identificador, el nombre del archivo y la posición de la página. Gemini recibe la pregunta y los fragmentos seleccionados por similitud. Las consultas de resumen incluyen los fragmentos de todo el documento cuando caben en el contexto y una muestra de distintas secciones cuando es más extenso. Para cada afirmación Gemini aporta una cita textual con su identificador. El servidor comprueba cada afirmación por separado, conserva las citas verificadas y toma el número de página de los metadatos almacenados. La página se numera desde 1 según el orden físico del PDF.

## Instalación local

Desde la raíz del repositorio, usa Python 3.11 o posterior.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

**Linux o macOS**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
test -f .env || cp .env.example .env
```

### Clave de Google AI Studio

1. Inicia sesión y abre **API Keys** en el panel. [Google AI Studio](https://aistudio.google.com/apikey)
2. Selecciona o crea un proyecto y genera una clave desde **Create API key**. Usa un proyecto elegible para el nivel gratuito. Si AI Studio solicita verificar el proyecto, completa ese paso en el panel. [Guía de claves de Gemini](https://ai.google.dev/gemini-api/docs/api-key)
3. Copia la clave en `GOOGLE_API_KEY` dentro de tu archivo `.env`. La cuota gratuita depende del modelo y del proyecto. [Precios](https://ai.google.dev/gemini-api/docs/pricing) · [Límites de uso](https://ai.google.dev/gemini-api/docs/rate-limits)

| Variable | Uso |
| --- | --- |
| `GOOGLE_API_KEY` | Clave que utiliza el servidor para indexar y responder con Gemini. |
| `GEMINI_MODEL` | Modelo de generación. El valor predeterminado es `gemini-3.5-flash-lite`. |
| `GEMINI_EMBEDDING_MODEL` | Modelo de embeddings. El valor predeterminado es `models/gemini-embedding-2`. |
| `RAG_DATA_DIR` | Directorio que contiene `uploads/` y `chroma_db/`. Por defecto se usa la raíz del proyecto. |

Google retiró `text-embedding-004` y recomienda `gemini-embedding-2`, que ofrece cuota gratuita para texto. La aplicación utiliza `gemini-3.5-flash-lite` porque las cuentas nuevas pueden recibir un error con el identificador anterior `gemini-2.5-flash`. Cada modelo de embeddings usa su propia colección. Si lo cambias, vuelve a subir los PDF para indexarlos con el nuevo modelo. [Ciclo de vida de modelos](https://ai.google.dev/gemini-api/docs/deprecations) · [Precios de Gemini Embedding 2](https://ai.google.dev/gemini-api/docs/pricing#gemini-embedding-2)

### Inicio

```text
# Windows PowerShell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload

# Linux o macOS
.venv/bin/python -m uvicorn app.main:app --reload
```

Abre la interfaz, selecciona un PDF y pulsa **Indexar PDF**. Elige el alcance en la biblioteca, escribe una pregunta y abre una cita para ver su página. [Interfaz local](http://127.0.0.1:8000) · [Documentación OpenAPI](http://127.0.0.1:8000/docs)

Se admiten PDF de hasta 20 MiB, 300 páginas y 800 fragmentos por archivo. Para PDF escaneados sin una capa de texto, aplica OCR antes de subirlos. El chat conserva los turnos mientras la página está abierta y procesa cada pregunta por separado. La biblioteca es compartida en cada instancia. El servidor almacena los PDF localmente y envía a Gemini el texto para generar embeddings y los fragmentos recuperados para responder.

## API

| Método | Ruta | Entrada o resultado |
| --- | --- | --- |
| `POST` | `/upload` | Archivo multipart `file`. Devuelve `201` si se indexó y `200` si ya existía. |
| `GET` | `/documents` | Lista de documentos con identificador, nombre y conteos. |
| `POST` | `/chat` | JSON con `question` y `document_id` opcional. Devuelve `answer` y `citations`. |
| `GET` | `/documents/{document_id}/pdf` | PDF original. Añade `#page=N` a la URL para abrirlo en una página. |
| `GET` | `/health` | Estado del servicio apto para comprobaciones de Render. |

```bash
curl -F "file=@informe.pdf" http://127.0.0.1:8000/upload
curl -H "Content-Type: application/json" \
  -d '{"question":"¿Qué fecha de entrega indica el documento?"}' \
  http://127.0.0.1:8000/chat
```

## Pruebas

```text
# Windows PowerShell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest

# Linux o macOS
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest
```

Las pruebas generan PDF pequeños, usan un índice Chroma temporal y simulan Gemini sin consumir cuota.

## Construir el ejecutable

Desde Windows de 64 bits, con el entorno virtual del proyecto:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-build.txt
.\.venv\Scripts\python.exe -m PyInstaller --noconfirm windows.spec
.\.venv\Scripts\python.exe -m zipfile -c dist/GeminiPDF-v1.0.0-windows-x64.zip dist/GeminiPDF
```

La distribución queda en `dist/GeminiPDF/`. Conserva la carpeta `_internal/` junto al ejecutable. Para generar el archivo de descarga, empaqueta la carpeta completa. Los datos de usuario se crean al ejecutar la aplicación.

## Docker y Render

Construye y ejecuta el contenedor desde la raíz del repositorio. El comando monta `.env` en modo de solo lectura y conserva el índice y los PDF en el volumen `gemini-pdf-data`.

```bash
docker build -t gemini-pdf-rag-assistant .
docker run --rm --mount "type=bind,source=$PWD/.env,target=/app/.env,readonly" -e RAG_DATA_DIR=/data -v gemini-pdf-data:/data -p 8000:8000 gemini-pdf-rag-assistant
```

1. Publica el repositorio en tu proveedor Git y crea un **Web Service** en Render con la rama `main`. Selecciona **Docker** y usa el `Dockerfile` de la raíz. [Docker en Render](https://render.com/docs/docker)
2. Añade `GOOGLE_API_KEY` en **Environment**. Configura `GEMINI_MODEL` y `GEMINI_EMBEDDING_MODEL` si quieres cambiar los valores predeterminados. Uvicorn escucha en `0.0.0.0` y toma el puerto de `PORT`.
3. Configura **Health Check Path** con `/health`, despliega y abre la URL del servicio. Sube un PDF de prueba y verifica que una cita abra la página indicada. [Servicios web en Render](https://render.com/docs/web-services)
4. En el plan gratuito, volverás a cargar los PDF después de un reinicio, una suspensión o un nuevo despliegue, porque el almacenamiento local es efímero. Para conservar los datos, usa una instancia de pago con un disco persistente montado en `/var/data` y configura `RAG_DATA_DIR=/var/data`. [Plan gratuito](https://render.com/docs/free) · [Discos persistentes](https://render.com/docs/disks)
