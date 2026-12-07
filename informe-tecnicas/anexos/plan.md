# Plan de implementación

1. Identificar el contrato de `lesion_area` y redactar los criterios en [spec.md](spec.md).
2. Construir una maqueta visual con la máscara sintética de 25 %. Registrar las instrucciones y la revisión en [prompts.md](prompts.md).
3. Implementar una función pequeña con validación explícita. Comparar sus resultados con la función existente para entradas binarias válidas.
4. Crear un servidor MCP de demostración sobre stdio. El cliente inicializa la sesión, lista las herramientas y ejecuta `medir_mascara`.
5. Crear un agente de medición local con una tarjeta de capacidades y una respuesta directa por la vinculación JSON-RPC de A2A 1.0.
6. Ejecutar los casos de aceptación y registrar resultados.

La secuencia de especificación, plan, implementación y verificación toma como referencia [GitHub Spec Kit](https://github.github.com/spec-kit/). Los archivos se redactaron directamente en Markdown.
