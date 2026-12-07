# Evidencia de ejecución

Entorno de verificación: Python 3.12.14. Entradas sintéticas. Las pruebas de aceptación invocaron directamente el núcleo; los dos intercambios de protocolo usaron C1.

| Caso | Resultado observado |
|---|---|
| C1 | 25 píxeles, 25.0 % |
| C2 | 0 píxeles, 0.0 % |
| C3 | 6 píxeles, 100.0 % |
| C4 | 1 píxel, 33.333333333333336 % |
| C5 | Error de validación con cero filas y con cero columnas |
| C6 | Error de validación con filas de distinta longitud |
| C7 | Error de validación con el valor 2 y con el valor booleano verdadero |

La llamada aislada a `lesion_area` del repositorio reprodujo los cuatro resultados válidos en píxeles y porcentaje.

## MCP

Se inicializó la sesión con la versión `2025-11-25`, se envió la notificación `notifications/initialized` y se obtuvo `medir_mascara` mediante `tools/list`. Después, `tools/call` recibió C1 en el argumento `mascara`.

Salida resumida del cliente:

```json
{"version":"2025-11-25","herramienta":"medir_mascara","resultado":{"pixeles":25,"porcentaje":25.0}}
```

## A2A

El cliente leyó `/.well-known/agent-card.json` y obtuvo la URL local de la interfaz JSON-RPC 1.0. En `SendMessage` envió C1 dentro de `message.parts[0].data.mascara`. La respuesta tuvo rol `ROLE_AGENT` y devolvió el resultado en `result.message.parts[0].data`.

Salida resumida del cliente:

```json
{"version":"1.0","habilidad":"medir_mascara","metodo":"SendMessage","resultado":{"pixeles":25,"porcentaje":25.0}}
```
