# 🚀 Ejecutar LLMs Localmente con GPU (GGUF + llama-cpp-python)

> Guía práctica para configurar un entorno de IA local en Windows utilizando **Python**, **llama-cpp-python**, **CUDA** y modelos **GGUF**, validando que la inferencia realmente se ejecute en la GPU.

---

# ¿Qué lograrás?

Al finalizar podrás:

- Ejecutar modelos LLM como Llama, Qwen, Gemma o Mistral completamente en tu computador.
- Aprovechar la GPU NVIDIA mediante CUDA.
- Validar que el modelo realmente usa la GPU.
- Medir el rendimiento de inferencia.
- Usar distintos modelos GGUF desde un único chat interactivo.
- Tener una base sólida para construir RAG, agentes, APIs y aplicaciones.

---

# Arquitectura

```text
Python
   │
   ▼
llama-cpp-python
   │
   ▼
llama.cpp
   │
   ▼
CUDA
   │
   ▼
GPU NVIDIA
   │
   ▼
Modelo GGUF
```

---

# Requisitos

- Windows 11
- Python 3.12 recomendado
- GPU NVIDIA compatible con CUDA
- 16 GB RAM mínimo
- 8 GB VRAM recomendados

---

# 1. Crear el entorno virtual

## CMD

```cmd
py -3.12 -m venv C:\Users\TU_USUARIO\AMBIENTES_PYTHON\llm_local
call C:\Users\TU_USUARIO\AMBIENTES_PYTHON\llm_local\Scripts\activate.bat
python --version
```

## PowerShell

```powershell
py -3.12 -m venv C:\Users\TU_USUARIO\AMBIENTES_PYTHON\llm_local
& "C:\Users\TU_USUARIO\AMBIENTES_PYTHON\llm_local\Scripts\Activate.ps1"
python --version
```

---

# 2. Instalar llama-cpp-python con CUDA

> **No uses simplemente `pip install llama-cpp-python`** si buscas aceleración por GPU. Esa instalación puede terminar usando CPU.

La configuración validada en este tutorial utiliza Python 3.12, `llama-cpp-python==0.3.23` y la wheel CUDA 12.4.

## CMD

```cmd
python -m pip install --upgrade pip

python -m pip install --no-cache-dir --force-reinstall ^
  llama-cpp-python==0.3.23 ^
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
```

## PowerShell

```powershell
python -m pip install --upgrade pip

python -m pip install --no-cache-dir --force-reinstall `
  llama-cpp-python==0.3.23 `
  --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124
```

> **¿Por qué `--extra-index-url`?**
>
> Permite descargar la wheel CUDA desde el repositorio de `llama-cpp-python` y mantener PyPI disponible para dependencias como `typing-extensions`. Usar únicamente `--index-url` puede impedir que `pip` encuentre esas dependencias.

---

# 3. Verificar que llama-cpp tiene soporte GPU

```python
import sys
import llama_cpp
from llama_cpp import llama_cpp as backend

print("Python:", sys.version)
print("Ejecutable:", sys.executable)
print("llama-cpp-python:", llama_cpp.__version__)
print("GPU offload:", backend.llama_supports_gpu_offload())
```

La salida debe incluir:

```text
llama-cpp-python: 0.3.23
GPU offload: True
```

`torch.cuda.is_available()` no demuestra que `llama-cpp-python` esté usando GPU. La comprobación relevante es `llama_supports_gpu_offload()`.

---

# 4. Descargar y organizar modelos GGUF

Modelos recomendados para una GPU de 8 GB de VRAM:

- `Meta-Llama-3-8B-Instruct.Q4_K_M.gguf`
- `Qwen_Qwen3-8B-Q4_K_M.gguf`

Puedes encontrar modelos GGUF en:

- https://huggingface.co/bartowski
- https://huggingface.co/unsloth

Organización recomendada:

```text
MODELOS_DESCARGADOS/
├── llama/
│   └── Meta-Llama-3-8B-Instruct.Q4_K_M.gguf
├── qwen/
│   └── Qwen_Qwen3-8B-Q4_K_M.gguf
├── gemma/
└── mistral/
```

---

# 5. Cargar un modelo

```python
from llama_cpp import Llama

llm = Llama(
    model_path=r"C:\MODELOS_DESCARGADOS\llama\Meta-Llama-3-8B-Instruct.Q4_K_M.gguf",
    n_ctx=4096,
    n_batch=512,
    n_gpu_layers=-1,
    use_mmap=True,
    use_mlock=False,
    verbose=True,
)
```

En la consola deberían aparecer líneas similares a:

```text
using device CUDA0
offloaded 33/33 layers to GPU
CUDA0 model buffer size ...
```

El número de capas puede variar según el modelo. Lo importante es que las capas se descarguen a `CUDA0`.

---

# 6. Primera consulta

```python
output = llm.create_chat_completion(
    messages=[
        {
            "role": "system",
            "content": "Responde en español de forma breve y precisa.",
        },
        {
            "role": "user",
            "content": "¿Cuál es la capital de Chile?",
        },
    ],
    temperature=0,
    max_tokens=100,
)

print(output["choices"][0]["message"]["content"])
```

---

# 7. Usar los modelos como chat

El repositorio incluye `chat_agente.py`, que detecta automáticamente archivos `.gguf` dentro de las subcarpetas de `MODELOS_DESCARGADOS`.

Para abrir un menú interactivo:

```powershell
python chat_agente.py
```

Para cargar directamente un modelo:

```powershell
python chat_agente.py llama
```

```powershell
python chat_agente.py qwen
```

Dentro del chat:

- `limpiar`: elimina el historial de la conversación.
- `salir`: finaliza el programa.

Antes de ejecutarlo, modifica `RAIZ_MODELOS` en `chat_agente.py` para que apunte a tu carpeta local de modelos.

---

# 8. Benchmark

```python
import time

inicio = time.perf_counter()

out = llm.create_chat_completion(
    messages=[
        {
            "role": "user",
            "content": "Explica qué es un sistema RAG.",
        }
    ],
    max_tokens=300,
    temperature=0,
)

fin = time.perf_counter()

usage = out["usage"]
tokens_salida = usage["completion_tokens"]
tiempo = fin - inicio

print(f"Tokens generados: {tokens_salida}")
print(f"Tiempo total: {tiempo:.3f} s")
print(f"Velocidad aproximada: {tokens_salida / tiempo:.2f} tokens/s")
```

Como referencia, en una RTX 4070 Laptop con un modelo 8B Q4_K_M se obtuvo aproximadamente:

| Modo | Velocidad |
|---|---:|
| CPU | ≈10 tokens/s |
| GPU CUDA | ≈40 tokens/s |

La velocidad depende del modelo, la cuantización, la longitud del prompt, el contexto y la configuración utilizada.

---

# Problemas comunes

## `torch.cuda.is_available()` devuelve True, pero el modelo usa CPU

Eso solo verifica PyTorch. Comprueba:

```python
from llama_cpp import llama_cpp

print(llama_cpp.llama_supports_gpu_offload())
```

También revisa que el log indique que las capas fueron enviadas a `CUDA0`.

## `Building wheel` durante la instalación

Normalmente significa que `pip` no encontró una wheel compatible y está intentando compilar el paquete localmente. Verifica:

- la versión de Python;
- la versión solicitada de `llama-cpp-python`;
- la URL de la wheel CUDA;
- que estés usando `--extra-index-url`.

## `Failed to load model from file`

Si la ruta existe, las causas frecuentes son:

- versión antigua de `llama-cpp-python` que no soporta la arquitectura del modelo;
- archivo `.gguf` incompleto o corrupto;
- modelo demasiado grande para los recursos disponibles.

Activa temporalmente:

```python
verbose=True
```

para obtener más información.

## PyCharm usa otro Python

Comprueba:

```python
import sys

print(sys.executable)
```

La ruta debe coincidir con el entorno en el que instalaste `llama-cpp-python`.

## PowerShell no reconoce `chat_agente.py`

Ejecuta el script mediante Python:

```powershell
python chat_agente.py
```

No copies las marcas Markdown como ```` ```python ```` dentro del archivo `.py`.

---

# ¿Qué sigue?

Una vez funcionando localmente puedes construir:

- Chatbots
- APIs
- Sistemas RAG
- Agentes
- Automatizaciones
- Aplicaciones web
- Sistemas multiagente

---

# Recursos

- https://huggingface.co/
- https://huggingface.co/bartowski
- https://huggingface.co/unsloth
- https://github.com/ggerganov/llama.cpp
- https://github.com/abetlen/llama-cpp-python

---

# Licencia

Este tutorial está pensado como una guía práctica para facilitar el despliegue de modelos LLM locales con aceleración por GPU.