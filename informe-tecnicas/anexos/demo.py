"""Demostraciones locales con máscaras binarias, sin dependencias externas."""
import argparse
import ast
import json
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from urllib.request import Request, urlopen
from uuid import uuid4

MCP_VERSION = "2025-11-25"
A2A_VERSION = "1.0"
TOOL = {
    "name": "medir_mascara",
    "description": "Calcula píxeles marcados y porcentaje de cobertura.",
    "inputSchema": {
        "type": "object",
        "properties": {"mascara": {"type": "array", "items": {
            "type": "array", "items": {"type": "integer", "enum": [0, 1]}
        }}},
        "required": ["mascara"],
    },
}
MASCARA = [
    [int(2 <= fila < 7 and 2 <= columna < 7) for columna in range(10)]
    for fila in range(10)
]


def medir_mascara(mascara):
    if (not isinstance(mascara, list) or not mascara
            or not isinstance(mascara[0], list) or not mascara[0]):
        raise ValueError("Se requiere una máscara con filas y columnas.")
    ancho = len(mascara[0])
    if any(not isinstance(fila, list) or len(fila) != ancho for fila in mascara):
        raise ValueError("La máscara debe ser rectangular.")
    if any(type(valor) is not int or valor not in (0, 1)
           for fila in mascara for valor in fila):
        raise ValueError("La máscara solo admite enteros 0 y 1.")
    pixeles = sum(map(sum, mascara))
    return {"pixeles": pixeles, "porcentaje": 100.0 * pixeles / (len(mascara) * ancho)}


def rpc(id_, **payload):
    return {"jsonrpc": "2.0", "id": id_, **payload}


def mcp_servidor():
    for linea in sys.stdin:
        solicitud = json.loads(linea)
        metodo = solicitud["method"]
        if "id" not in solicitud:
            continue
        respuesta = rpc(solicitud["id"])
        if metodo == "initialize":
            respuesta["result"] = {
                "protocolVersion": MCP_VERSION, "capabilities": {"tools": {}},
                "serverInfo": {"name": "medidor-dfu", "version": "1.0.0"},
            }
        elif metodo == "tools/list":
            respuesta["result"] = {"tools": [TOOL]}
        elif metodo == "tools/call" and solicitud["params"]["name"] == TOOL["name"]:
            try:
                datos = medir_mascara(solicitud["params"]["arguments"]["mascara"])
                respuesta["result"] = {
                    "content": [{"type": "text", "text": json.dumps(datos)}],
                    "structuredContent": datos,
                }
            except (ValueError, TypeError, KeyError) as error:
                respuesta["result"] = {
                    "content": [{"type": "text", "text": str(error)}], "isError": True,
                }
        else:
            respuesta["error"] = {"code": -32601, "message": "Método desconocido"}
        print(json.dumps(respuesta), flush=True)


def mcp_cliente():
    mensajes = [
        rpc(1, method="initialize", params={
            "protocolVersion": MCP_VERSION, "capabilities": {},
            "clientInfo": {"name": "verificador", "version": "1.0.0"},
        }),
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        rpc(2, method="tools/list"),
        rpc(3, method="tools/call", params={
            "name": TOOL["name"], "arguments": {"mascara": MASCARA},
        }),
    ]
    with subprocess.Popen(
        [sys.executable, __file__, "mcp-servidor"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
    ) as proceso:
        resultados = {}
        try:
            for mensaje in mensajes:
                proceso.stdin.write(json.dumps(mensaje) + "\n")
                proceso.stdin.flush()
                if "id" in mensaje:
                    respuesta = json.loads(proceso.stdout.readline())
                    assert respuesta["id"] == mensaje["id"]
                    resultados[mensaje["method"]] = respuesta["result"]
        finally:
            proceso.stdin.close()
            proceso.wait(timeout=5)
    assert resultados["initialize"]["protocolVersion"] == MCP_VERSION
    herramienta = resultados["tools/list"]["tools"][0]["name"]
    datos = resultados["tools/call"]["structuredContent"]
    assert herramienta == TOOL["name"] and datos == medir_mascara(MASCARA)
    return {"version": MCP_VERSION, "herramienta": herramienta, "resultado": datos}


class AgenteMedicion(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def responder(self, datos):
        cuerpo = json.dumps(datos).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(cuerpo)))
        self.end_headers()
        self.wfile.write(cuerpo)

    def do_GET(self):
        if self.path != "/.well-known/agent-card.json":
            self.send_error(404)
            return
        puerto = self.server.server_port
        self.responder({
            "name": "Agente de medición",
            "description": "Mide cobertura en máscaras binarias sintéticas.",
            "version": "1.0.0",
            "supportedInterfaces": [{
                "url": f"http://127.0.0.1:{puerto}/rpc",
                "protocolBinding": "JSONRPC",
                "protocolVersion": A2A_VERSION,
            }],
            "capabilities": {},
            "defaultInputModes": ["application/json"],
            "defaultOutputModes": ["application/json"],
            "skills": [{
                "id": "medir_mascara",
                "name": "Medir máscara",
                "description": "Devuelve píxeles marcados y porcentaje.",
                "tags": ["segmentacion"],
            }],
        })

    def do_POST(self):
        if self.path != "/rpc":
            self.send_error(404)
            return
        solicitud = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        id_ = solicitud.get("id")
        if solicitud.get("method") != "SendMessage":
            self.responder(rpc(id_, error={"code": -32601, "message": "Método desconocido"}))
            return
        try:
            mensaje = solicitud["params"]["message"]
            datos = medir_mascara(mensaje["parts"][0]["data"]["mascara"])
        except (KeyError, IndexError, TypeError, ValueError) as error:
            self.responder(rpc(id_, error={"code": -32602, "message": str(error)}))
            return
        self.responder(rpc(id_, result={"message": {
            "role": "ROLE_AGENT",
            "messageId": str(uuid4()),
            "parts": [{"data": datos}],
        }}))


def a2a_cliente():
    with HTTPServer(("127.0.0.1", 0), AgenteMedicion) as servidor:
        hilo = Thread(target=servidor.serve_forever)
        hilo.start()
        try:
            origen = f"http://127.0.0.1:{servidor.server_port}"
            with urlopen(origen + "/.well-known/agent-card.json", timeout=5) as respuesta:
                tarjeta = json.load(respuesta)
            interfaz = tarjeta["supportedInterfaces"][0]
            mensaje = rpc(1, method="SendMessage", params={"message": {
                "role": "ROLE_USER", "messageId": str(uuid4()),
                "parts": [{"data": {"mascara": MASCARA}}],
            }})
            peticion = Request(interfaz["url"], json.dumps(mensaje).encode(), headers={
                "Content-Type": "application/json", "A2A-Version": interfaz["protocolVersion"],
            })
            with urlopen(peticion, timeout=5) as respuesta:
                recibido = json.load(respuesta)
        finally:
            servidor.shutdown()
            hilo.join()
    assert recibido["id"] == 1
    mensaje = recibido["result"]["message"]
    assert mensaje["role"] == "ROLE_AGENT"
    datos = mensaje["parts"][0]["data"]
    assert datos == medir_mascara(MASCARA)
    return {"version": interfaz["protocolVersion"], "habilidad": tarjeta["skills"][0]["id"],
            "metodo": "SendMessage", "resultado": datos}


def pruebas_nucleo(origen):
    casos = [
        (MASCARA, 25, 25.0), ([[0] * 10 for _ in range(10)], 0, 0.0),
        ([[1] * 3 for _ in range(2)], 6, 100.0), ([[1, 0, 0]], 1, 100 / 3),
    ]
    for numero, (mascara, pixeles, porcentaje) in enumerate(casos, start=1):
        datos = medir_mascara(mascara)
        assert datos == {"pixeles": pixeles, "porcentaje": porcentaje}
        print(f"C{numero}: {json.dumps(datos)}")
    invalidas = [(5, []), (5, [[]]), (6, [[0], [0, 1]]), (7, [[2]]), (7, [[True]])]
    for numero, mascara in invalidas:
        try:
            medir_mascara(mascara)
        except ValueError as error:
            print(f"C{numero}: {error}")
        else:
            raise AssertionError(f"C{numero} aceptó una máscara inválida")
    if origen:
        import numpy as np

        arbol = ast.parse(origen.read_text(encoding="utf-8-sig"))
        funcion = next(nodo for nodo in arbol.body if isinstance(nodo, ast.FunctionDef)
                       and nodo.name == "lesion_area")
        modulo = ast.fix_missing_locations(ast.Module(body=[funcion], type_ignores=[]))
        espacio = {"np": np}
        exec(compile(modulo, str(origen), "exec"), espacio)
        for mascara, pixeles, porcentaje in casos:
            actual = espacio["lesion_area"](np.array(mascara), [])
            assert (actual["pixeles"], actual["porcentaje"]) == (pixeles, porcentaje)
        print("Concordancia con lesion_area: 4 de 4 casos válidos.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modo", choices=["pruebas", "mcp", "mcp-servidor", "a2a"])
    parser.add_argument("--proyecto", type=Path, help="Ruta opcional a segmentation_module.py")
    opciones = parser.parse_args()
    if opciones.modo == "pruebas":
        pruebas_nucleo(opciones.proyecto)
    elif opciones.modo == "mcp":
        print(json.dumps(mcp_cliente(), ensure_ascii=False))
    elif opciones.modo == "a2a":
        print(json.dumps(a2a_cliente(), ensure_ascii=False))
    else:
        mcp_servidor()
