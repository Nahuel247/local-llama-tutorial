# 🚀 Ejecutar LLMs Localmente con GPU (GGUF + llama-cpp-python)

> Guía práctica para configurar un entorno de IA local en Windows
> utilizando **Python**, **llama-cpp-python**, **CUDA** y modelos
> **GGUF**, validando que la inferencia realmente se ejecute en la GPU.

------------------------------------------------------------------------

# ¿Qué lograrás?

Al finalizar podrás:

-   Ejecutar modelos Llama completamente en tu computador.
-   Aprovechar la GPU NVIDIA mediante CUDA.
-   Validar que el modelo realmente usa la GPU.
-   Medir el rendimiento de inferencia.
-   Tener una base sólida para construir RAG, agentes, APIs y
    aplicaciones.

------------------------------------------------------------------------

# Arquitectura

``` text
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
RTX NVIDIA
   │
   ▼
Modelo GGUF
```

------------------------------------------------------------------------

# Requisitos

-   Windows 11
-   Python 3.12 (recomendado)
-   GPU NVIDIA con soporte CUDA
-   16 GB RAM mínimo
-   8 GB VRAM recomendados

------------------------------------------------------------------------

# 1. Crear el entorno virtual

``` cmd
py -3.12 -m venv C:\Users\TU_USUARIO\AMBIENTES_PYTHON\llama3_cuda
call C:\Users\TU_USUARIO\AMBIENTES_PYTHON\llama3_cuda\Scripts\activate.bat
python --version
```

------------------------------------------------------------------------

# 2. Instalar llama-cpp-python con CUDA

> **No uses simplemente `pip install llama-cpp-python`** si buscas
> aceleración por GPU. Esa instalación suele terminar usando CPU.

Ejemplo (CUDA 12.1):

``` cmd
python -m pip install --upgrade pip

python -m pip install --no-cache-dir ^
  --index-url https://abetlen.github.io/llama-cpp-python/whl/cu121 ^
  llama-cpp-python==0.3.4
```

------------------------------------------------------------------------

# 3. Verificar que llama-cpp tiene soporte GPU

``` python
import sys
import llama_cpp
from llama_cpp import llama_cpp as backend

print(sys.version)
print(sys.executable)
print(llama_cpp.__version__)
print(backend.llama_supports_gpu_offload())
```

Debe aparecer:

``` text
True
```

------------------------------------------------------------------------

# 4. Descargar un modelo GGUF

Modelo recomendado:

-   Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf

Repositorio:

https://huggingface.co/bartowski

------------------------------------------------------------------------

# 5. Cargar el modelo

``` python
from llama_cpp import Llama

llm = Llama(
    model_path=r"C:\MODELOS\Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
    n_ctx=4096,
    n_batch=512,
    n_gpu_layers=-1,
    use_mmap=True,
    use_mlock=False,
    verbose=True,
)
```

En la consola deberían aparecer líneas similares a:

``` text
using device CUDA0
offloaded 33/33 layers to GPU
CUDA0 model buffer size ...
```

Si no aparecen, el modelo probablemente está ejecutándose en CPU.

------------------------------------------------------------------------

# 6. Primera consulta

``` python
output = llm.create_chat_completion(
    messages=[
        {
            "role":"system",
            "content":"Responde en español de forma breve y precisa."
        },
        {
            "role":"user",
            "content":"¿Cuál es la capital de Chile?"
        }
    ],
    temperature=0,
    max_tokens=100,
)

print(output["choices"][0]["message"]["content"])
```

------------------------------------------------------------------------

# 7. Benchmark

``` python
import time

inicio=time.perf_counter()

out=llm.create_chat_completion(
    messages=[
        {"role":"user","content":"Explica qué es un sistema RAG."}
    ],
    max_tokens=300,
    temperature=0
)

fin=time.perf_counter()

usage=out["usage"]
vel=usage["completion_tokens"]/(fin-inicio)

print(f"Velocidad: {vel:.2f} tokens/s")
```

Como referencia, en una RTX 4070 Laptop con un modelo Llama 3.1 8B
Q4_K_M se obtuvo aproximadamente:

  Modo            Velocidad
  ---------- --------------
  CPU          ≈10 tokens/s
  GPU CUDA     ≈40 tokens/s

------------------------------------------------------------------------

# Problemas comunes

## `torch.cuda.is_available()` devuelve True pero el modelo usa CPU

Eso solo verifica PyTorch.

Debes comprobar:

``` python
from llama_cpp import llama_cpp
print(llama_cpp.llama_supports_gpu_offload())
```

y revisar que el log indique:

``` text
offloaded 33/33 layers to GPU
```

## PyCharm usa otro Python

Comprueba:

``` python
import sys
print(sys.executable)
```

La ruta debe coincidir con tu entorno virtual.

## `Building wheel` durante la instalación

Normalmente significa que `pip` no encontró una wheel CUDA compatible y
está compilando una versión CPU.

------------------------------------------------------------------------

# ¿Qué sigue?

Una vez funcionando localmente puedes construir:

-   Chatbots
-   APIs
-   Sistemas RAG
-   Agentes
-   Automatizaciones
-   Aplicaciones web
-   Sistemas multiagente

------------------------------------------------------------------------

# Recursos

-   https://huggingface.co/
-   https://huggingface.co/bartowski
-   https://github.com/ggerganov/llama.cpp
-   https://github.com/abetlen/llama-cpp-python

------------------------------------------------------------------------

# Licencia

Este tutorial está pensado como una guía práctica para facilitar el
despliegue de modelos LLM locales con GPU.
