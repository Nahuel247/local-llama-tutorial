# local-llama-tutorial
Tutorial para instalar y ejecutar modelos Llama localmente usando GPU, CUDA y formatos GGUF. Incluye configuración de ambiente, validación de CUDA, descarga de modelos y ejecución con llama-cpp-python.


# Cómo usar Llama Localmente con GPU (GGUF + llama-cpp-python)

Tutorial para instalar y ejecutar modelos Llama localmente utilizando GPU, CUDA y modelos GGUF.

El objetivo de este repositorio es dejar funcionando un entorno local simple para comenzar a trabajar con:

- LLMs locales
- Agentes
- RAG
- Automatizaciones
- Sistemas híbridos con modelos predictivos

---

# ¿Qué aprenderás?

En este tutorial aprenderás a:

- Crear un ambiente virtual en Python
- Instalar PyTorch con CUDA
- Verificar que tu GPU está siendo utilizada
- Conectarte a Hugging Face
- Descargar modelos GGUF
- Ejecutar modelos Llama localmente
- Entender la diferencia entre GGUF y safetensors

---

# Requisitos

## Hardware recomendado

Idealmente:

- GPU NVIDIA
- CUDA compatible
- 16 GB RAM mínimo
- 8 GB VRAM o más

En mi caso utilizo:

- Notebook ASUS ROG Zephyrus G16
- NVIDIA RTX 4070 Laptop GPU
- Windows 11

---

# ¿Qué es GGUF?

GGUF es un formato optimizado para ejecutar modelos localmente.

Permite:

- Menor consumo de RAM
- Menor consumo de VRAM
- Inferencia más rápida
- Ejecutar modelos grandes en computadores normales

Es especialmente útil para:

- Uso local
- Agentes
- RAG
- Aplicaciones offline

---

# GGUF vs Safetensors

| Formato | Uso principal | Ventaja |
|---|---|---|
| GGUF | Inferencia local | Liviano y rápido |
| safetensors | Transformers / Fine-tuning | Máxima compatibilidad |
| FP16 | GPU potente | Mejor calidad pero pesado |

---

# 1. Crear ambiente virtual

Abrimos CMD.

```bash
python -m venv "C:\Users\nahue\AMBIENTES_PYTHON\llama3"
```

---

# 2. Activar ambiente

## CMD

```bash
call C:\Users\nahue\AMBIENTES_PYTHON\llama3\Scripts\activate.bat
```

## PowerShell

```powershell
& "C:\Users\nahue\AMBIENTES_PYTHON\llama3\Scripts\Activate.ps1"
```

---

# 3. Instalar librerías

## Actualizar pip

```bash
python -m pip install --upgrade pip
```

## Instalar PyTorch con CUDA

> IMPORTANTE: la versión CUDA debe coincidir con tu GPU y drivers.

En este ejemplo se usa CUDA 12.4.

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

## Instalar llama-cpp-python

```bash
pip install llama-cpp-python
```

---

# 4. Validar que CUDA funciona

Entramos a Python desde CMD:

```bash
python
```

Luego ejecutamos:

```python
import torch

print(
    "PyTorch:", torch.__version__,
    "| Compilado con CUDA:", torch.version.cuda,
    "| CUDA disponible:", torch.cuda.is_available()
)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("Device count:", torch.cuda.device_count())
```

Debería aparecer algo similar a:

```python
PyTorch: 2.6.0+cu124 | Compilado con CUDA: 12.4 | CUDA disponible: True
GPU: NVIDIA GeForce RTX 4070 Laptop GPU
Device count: 1
```

---

# ¿Qué significa esto?

## CUDA disponible: True

Indica que PyTorch detectó correctamente la GPU.

## GPU detectada

Indica qué tarjeta gráfica utilizará el modelo.

---

# 5. Salir de Python

```python
exit()
```

---

# 6. Login en Hugging Face

Muchos modelos requieren autenticación.

## Instalar CLI

```bash
pip install huggingface_hub
```

## Login

```bash
huggingface-cli login
```

Luego pegar tu API Key.

---

# ¿Dónde obtengo la API Key?

Desde:

- https://huggingface.co/settings/tokens

---

# 7. Descargar modelo GGUF

Para este tutorial se utilizará:

## Modelo recomendado

```text
Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
```

Disponible en:

- https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF

---

# ¿Qué significa Q4_K_M?

Es una cuantización del modelo.

Mientras más comprimido:

- menos RAM consume
- más rápido funciona

Pero:

- menor precisión

Q4_K_M suele ser un muy buen equilibrio.

---

# 8. Guardar modelo localmente

Por ejemplo:

```text
C:\Users\nahue\OneDrive\Proyectos\MODELOS DESCARGADOS
```

---

# 9. Probar el modelo local

Entramos nuevamente a Python:

```bash
python
```

---

# Código de carga

```python
from llama_cpp import Llama

PATH_MODEL = r"C:\Users\nahue\OneDrive\Proyectos\MODELOS DESCARGADOS\Meta-Llama-3-8B-Instruct.Q4_K_M.gguf"

llm = Llama(
    model_path=PATH_MODEL,
    n_ctx=4096,
    n_threads=14,
    n_gpu_layers=999,
    use_mmap=True,
    use_mlock=True,
    verbose=False,
    max_tokens=100
)
```

---

# Explicación de parámetros

| Parámetro | Descripción |
|---|---|
| model_path | Ruta del modelo |
| n_ctx | Contexto máximo |
| n_threads | Threads CPU |
| n_gpu_layers | Capas enviadas a GPU |
| use_mmap | Optimiza carga en memoria |
| use_mlock | Evita swap en disco |
| max_tokens | Máximo de tokens generados |

---

# ¿Qué significa n_gpu_layers=999?

Significa:

> "Enviar todas las capas posibles a la GPU"

Esto permite aprovechar al máximo CUDA.

---

# 10. Ejecutar una consulta

```python
output = llm(
    "De qué color es la bandera de Chile"
)

print(output['choices'][0]['text'])
```

---

# 11. Medir tiempo de inferencia

```python
import time

start = time.time()

output = llm(
    "Explica qué es un sistema RAG",
    max_tokens=100
)

end = time.time()

print(output['choices'][0]['text'])

print(f"Tiempo: {end - start:.2f} segundos")
```

---

# ¿Qué puedes construir después?

Una vez funcionando localmente puedes crear:

- Agentes
- Sistemas RAG
- Chatbots
- Automatizaciones
- Integraciones con bases de datos
- Sistemas multiagente
- Aplicaciones web
- APIs locales

---

# Próximos pasos recomendados

Después de esto te recomiendo aprender:

1. Embeddings
2. Vector databases
3. RAG
4. LangChain
5. LangGraph
6. Tools y agentes
7. APIs locales

---

# Problemas comunes

## CUDA disponible: False

Posibles causas:

- Drivers NVIDIA desactualizados
- Torch instalado sin CUDA
- GPU no compatible
- CUDA incorrecto

---

## El modelo usa CPU y no GPU

Verifica:

```python
torch.cuda.is_available()
```

Y revisa:

```python
n_gpu_layers=999
```

---

## El modelo va muy lento

Posibles causas:

- Modelo demasiado grande
- Poca VRAM
- Uso de CPU
- Contexto muy alto (`n_ctx`)

---

# Recomendaciones

## Para notebooks con 8 GB VRAM

Recomendado:

- 7B Q4
- 8B Q4

## Para 16 GB VRAM o más

Puedes probar:

- 14B
- Mixtral
- Qwen grandes

---

# Recursos útiles

## Hugging Face

https://huggingface.co/

## GGUF Models

https://huggingface.co/bartowski

## llama.cpp

https://github.com/ggerganov/llama.cpp

## llama-cpp-python

https://github.com/abetlen/llama-cpp-python

---

# Comentario final

Si lograste todo lo anterior, ya puedes comenzar a construir soluciones reales usando IA local.

¡Éxito!
