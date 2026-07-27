from pathlib import Path
import sys

from llama_cpp import Llama


RAIZ_MODELOS = Path(
    r"C:\Users\TU_USUARIO\OneDrive\Proyectos\MODELOS_DESCARGADOS"
)

MENSAJE_SISTEMA = (
    "Eres un asistente útil. "
    "Responde siempre en español de forma clara, precisa y honesta. "
    "Cuando no conozcas una respuesta, indícalo explícitamente."
)


def encontrar_modelos() -> list[Path]:
    """Busca recursivamente todos los archivos GGUF disponibles."""
    if not RAIZ_MODELOS.exists():
        raise FileNotFoundError(
            "No existe la carpeta raíz de modelos:\n"
            f"{RAIZ_MODELOS}\n\n"
            "Modifica RAIZ_MODELOS al comienzo de chat_agente.py."
        )

    modelos = sorted(
        RAIZ_MODELOS.rglob("*.gguf"),
        key=lambda ruta: str(ruta).lower(),
    )

    if not modelos:
        raise FileNotFoundError(
            f"No se encontraron archivos .gguf dentro de:\n{RAIZ_MODELOS}"
        )

    return modelos


def mostrar_modelos(modelos: list[Path]) -> None:
    print("\n" + "=" * 70)
    print("CHAT LOCAL CON MODELOS GGUF")
    print("=" * 70)
    print("\nModelos disponibles:\n")

    for indice, modelo in enumerate(modelos, start=1):
        ruta_relativa = modelo.relative_to(RAIZ_MODELOS)
        print(f"{indice}) {ruta_relativa}")


def buscar_modelo_por_nombre(
    modelos: list[Path],
    nombre_buscado: str,
) -> Path:
    """Busca un modelo por parte del nombre de la carpeta o del archivo."""
    texto = nombre_buscado.strip().lower()

    if not texto:
        raise ValueError("Debes indicar un nombre de modelo.")

    coincidencias = [
        modelo
        for modelo in modelos
        if texto in modelo.name.lower()
        or texto in modelo.parent.name.lower()
    ]

    if not coincidencias:
        disponibles = "\n".join(
            f"  - {modelo.relative_to(RAIZ_MODELOS)}"
            for modelo in modelos
        )
        raise ValueError(
            f"No se encontró un modelo que coincida con '{texto}'.\n\n"
            f"Modelos disponibles:\n{disponibles}"
        )

    if len(coincidencias) > 1:
        opciones = "\n".join(
            f"  - {modelo.relative_to(RAIZ_MODELOS)}"
            for modelo in coincidencias
        )
        raise ValueError(
            f"'{texto}' coincide con varios modelos:\n{opciones}\n\n"
            "Usa un nombre más específico o ejecuta el menú interactivo."
        )

    return coincidencias[0]


def seleccionar_modelo(modelos: list[Path]) -> Path:
    """Muestra un menú interactivo para seleccionar un modelo."""
    mostrar_modelos(modelos)

    while True:
        seleccion = input("\nSelecciona el número del modelo: ").strip()

        if not seleccion.isdigit():
            print("Debes escribir un número.")
            continue

        indice = int(seleccion)

        if not 1 <= indice <= len(modelos):
            print(f"Selecciona un número entre 1 y {len(modelos)}.")
            continue

        return modelos[indice - 1]


def cargar_modelo(model_path: Path) -> Llama:
    print("\n" + "-" * 70)
    print("Cargando modelo")
    print("-" * 70)
    print(f"Carpeta: {model_path.parent.name}")
    print(f"Archivo: {model_path.name}")
    print(f"Ruta: {model_path}")
    print("\nLa carga puede tardar algunos segundos...\n")

    return Llama(
        model_path=str(model_path),
        n_ctx=4096,
        n_batch=512,
        n_gpu_layers=-1,
        use_mmap=True,
        use_mlock=False,
        verbose=False,
    )


def crear_historial_inicial() -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": MENSAJE_SISTEMA,
        }
    ]


def iniciar_chat(llm: Llama, model_path: Path) -> None:
    mensajes = crear_historial_inicial()
    nombre_visible = model_path.parent.name

    print("\n" + "=" * 70)
    print("CHAT LISTO")
    print("=" * 70)
    print(f"Modelo activo: {nombre_visible}")
    print(f"Archivo: {model_path.name}")
    print("\nComandos disponibles:")
    print("  limpiar  -> borra el historial")
    print("  salir    -> termina el programa")
    print("=" * 70 + "\n")

    while True:
        try:
            pregunta = input("Tú: ").strip()

            if not pregunta:
                continue

            comando = pregunta.lower()

            if comando in {"salir", "exit", "quit"}:
                print("\nChat finalizado.")
                break

            if comando == "limpiar":
                mensajes = crear_historial_inicial()
                print("\nHistorial eliminado.\n")
                continue

            mensajes.append(
                {
                    "role": "user",
                    "content": pregunta,
                }
            )

            print(f"{nombre_visible}: ", end="", flush=True)
            respuesta_completa = ""

            stream = llm.create_chat_completion(
                messages=mensajes,
                temperature=0.3,
                max_tokens=500,
                stream=True,
            )

            for fragmento in stream:
                opciones = fragmento.get("choices", [])

                if not opciones:
                    continue

                delta = opciones[0].get("delta", {})
                texto = delta.get("content", "")

                if texto:
                    respuesta_completa += texto
                    print(texto, end="", flush=True)

            print("\n")

            if respuesta_completa:
                mensajes.append(
                    {
                        "role": "assistant",
                        "content": respuesta_completa,
                    }
                )
            else:
                mensajes.pop()
                print("El modelo no generó una respuesta.\n")

        except KeyboardInterrupt:
            print("\n\nChat finalizado.")
            break

        except Exception as error:
            print(f"\nError durante la conversación:\n{error}\n")

            if mensajes and mensajes[-1].get("role") == "user":
                mensajes.pop()


def main() -> None:
    try:
        modelos = encontrar_modelos()

        if len(sys.argv) >= 2:
            nombre_buscado = " ".join(sys.argv[1:])
            model_path = buscar_modelo_por_nombre(
                modelos,
                nombre_buscado,
            )
        else:
            model_path = seleccionar_modelo(modelos)

        llm = cargar_modelo(model_path)
        iniciar_chat(llm=llm, model_path=model_path)

    except Exception as error:
        print(f"\nError:\n{error}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
