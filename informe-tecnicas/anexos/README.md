# Anexos del informe de Técnicas Avanzadas de Programación

El caso usa una máscara binaria sintética para mostrar cómo el cálculo de cobertura del proyecto se puede especificar, verificar y presentar mediante MCP y A2A. El programa es independiente de la aplicación Streamlit.

## Archivos

- [prompts.md](prompts.md) documenta la generación y revisión de la maqueta con Codex.
- [spec.md](spec.md) contiene los requisitos y casos de aceptación.
- [plan.md](plan.md) registra el orden de trabajo y las decisiones técnicas.
- [pruebas.md](pruebas.md) recoge los resultados y los mensajes intercambiados.
- [demo.py](demo.py) ejecuta las pruebas y los dos intercambios locales.
- [maqueta.png](maqueta.png) presenta la imagen sintética y su máscara.

## Reproducción

Desde esta carpeta, con Python 3.11 o superior:

```text
python demo.py pruebas
python demo.py mcp
python demo.py a2a
```

Los tres comandos usan la biblioteca estándar. MCP inicia un subproceso sobre entrada y salida estándar. A2A inicia un servidor HTTP temporal en 127.0.0.1 con puerto asignado por el sistema, lee la tarjeta y envía una solicitud JSON-RPC. Ambos terminan tras el intercambio.

En una copia del repositorio de la tesis, con NumPy instalado, se puede ejecutar además la comparación con la función original. Ajusta la ruta al archivo si la estructura de carpetas es distinta:

```text
python demo.py pruebas --proyecto ../../segmentation_module.py
```

El modo de comparación carga únicamente la definición de `lesion_area` desde el archivo fuente propio. Así ejecuta la función que calcula el área sin cargar Streamlit ni los pesos del segmentador.

## Referencias de los ejemplos

- [Repositorio oficial de GitHub Spec Kit](https://github.com/github/spec-kit)
- [Especificación MCP de 2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25)
- [SDK oficial de MCP para Python](https://github.com/modelcontextprotocol/python-sdk)
- [Especificación de A2A](https://a2a-protocol.org/latest/specification/)
- [SDK oficial de A2A para Python](https://github.com/a2aproject/a2a-python)

Las interfaces se implementaron en un subconjunto didáctico de los protocolos. La evidencia cubre el intercambio concreto entre los clientes y servidores incluidos.
