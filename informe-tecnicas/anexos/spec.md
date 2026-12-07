# Especificación de medición de una máscara sintética

## Objetivo

Comprobar que la cobertura de una máscara binaria se comunica de forma consistente en una demostración de software basada en el módulo de segmentación de la tesis.

## Requisitos y aceptación

- **R1. Entrada.** Aceptar una matriz rectangular de enteros 0 y 1, con al menos una fila y una columna. Rechazar matrices sin dimensiones, irregulares o con otros valores.
- **R2. Salida.** Devolver `pixeles`, la suma de la máscara, y `porcentaje`, calculado como 100 × píxeles marcados / píxeles totales. El núcleo conserva la precisión del cálculo. La interfaz puede mostrar hasta dos decimales.
- **R3. Unidad.** Rotular la cobertura como porcentaje de la imagen. La maqueta trabaja sin escala física y omite el área en cm².
- **R4. Contrato.** Con los mismos datos de prueba, la herramienta MCP y el agente A2A deben devolver los mismos valores que el núcleo.
- **R5. Evidencia.** Usar máscaras generadas en el ejemplo y conservar el resultado esperado, el observado y el procedimiento para repetir la prueba.

## Casos de aceptación

| Identificador | Entrada | Esperado |
|---|---|---|
| C1 | Matriz 10 × 10 con un bloque de 5 × 5 marcado | 25 píxeles, 25.0 % |
| C2 | Matriz 10 × 10 con todos los valores en cero | 0 píxeles, 0.0 % |
| C3 | Matriz 2 × 3 con todos los valores en uno | 6 píxeles, 100.0 % |
| C4 | Matriz de 1 × 3 con un píxel marcado | 1 píxel, aproximadamente 33.3333 % |
| C5 | Matriz sin filas o sin columnas | Error de validación |
| C6 | Filas de diferente longitud | Error de validación |
| C7 | Valores fuera de 0 y 1, incluidos booleanos | Error de validación |

La referencia del proyecto es `lesion_area` en `segmentation_module.py`. Su salida en cm², disponible con una escala positiva en píxeles/cm, queda fuera del contrato demostrativo.
