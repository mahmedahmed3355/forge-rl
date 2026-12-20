"""A minimal MCP client that runs INSIDE the task container (python3 standard library only).

Task MCP servers ([[environment.mcp_servers]]) listen inside the task's container, which usually has no
network, so the forge process cannot reach them. The `mcp_list_tools` / `mcp_call_tool` agent tools run
this file in the container with `python3`, and it talks to the servers listed in $FORGE_MCP_SERVERS.

Transports: streamable-http (JSON or SSE responses, session ids) and stdio (newline-delimited JSON-RPC).

    python3 mcp_client.py list
    python3 mcp_client.py call <server> <tool> '<json arguments>'
"""
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request

PROTOCOL = "2025-06-18"
TIMEOUT = float(os.environ.get("FORGE_MCP_TIMEOUT", "120"))


def _servers():
    try:
        return json.loads(os.environ.get("FORGE_MCP_SERVERS") or "[]")
    except ValueError:
        return []


def _expand(value):
    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", lambda m: os.environ.get(m.group(1), ""), str(value))


def _init_messages(request):
    return [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": PROTOCOL, "capabilities": {},
                    "clientInfo": {"name": "forge-rl", "version": "1"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        dict(request, jsonrpc="2.0", id=2),
    ]


def _parse_body(body, content_type, wanted_id):
    if "text/event-stream" in content_type:
        for block in body.split("\n\n"):
            data = "\n".join(line[5:].lstrip() for line in block.splitlines() if line.startswith("data:"))
            if data:
                try:
                    message = json.loads(data)
                except ValueError:
                    continue
                if isinstance(message, dict) and message.get("id") == wanted_id:
                    return message
        return None
    if not body.strip():
        return None
    message = json.loads(body)
    if isinstance(message, list):
        message = next((m for m in message if m.get("id") == wanted_id), None)
    return message


def _http(server, request):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # never through a proxy
    session, reply = None, None
    for message in _init_messages(request):
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
                   "MCP-Protocol-Version": PROTOCOL}
        headers.update({k: _expand(v) for k, v in (server.get("headers") or {}).items()})
        if session:
            headers["Mcp-Session-Id"] = session
        req = urllib.request.Request(server["url"], json.dumps(message).encode(), headers, method="POST")
        with opener.open(req, timeout=TIMEOUT) as response:
            session = response.headers.get("Mcp-Session-Id") or session
            body = response.read().decode("utf-8", "replace")
            if "id" in message:
                reply = _parse_body(body, response.headers.get("Content-Type", ""), message["id"])
                if reply is None:
                    raise RuntimeError(f"no response to {message['method']}")
                if message["id"] == 1 and "error" in reply:
                    raise RuntimeError(f"initialize failed: {reply['error']}")
    return reply


def _stdio(server, request):
    proc = subprocess.Popen([server["command"], *server.get("args", [])], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    stdin, stdout = proc.stdin, proc.stdout
    assert stdin is not None and stdout is not None
    try:
        reply = None
        for message in _init_messages(request):
            stdin.write(json.dumps(message) + "\n")
            stdin.flush()
            if "id" not in message:
                continue
            while True:
                line = stdout.readline()
                if not line:
                    raise RuntimeError("the MCP server closed its output")
                try:
                    candidate = json.loads(line)
                except ValueError:
                    continue
                if isinstance(candidate, dict) and candidate.get("id") == message["id"]:
                    reply = candidate
                    break
        return reply
    finally:
        proc.kill()


def rpc(server, request):
    transport = server.get("transport", "streamable-http")
    reply = _stdio(server, request) if transport == "stdio" else _http(server, request)
    if reply is None:
        raise RuntimeError("empty response")
    if "error" in reply:
        raise RuntimeError(json.dumps(reply["error"])[:500])
    return reply.get("result") or {}


def list_tools():
    servers = _servers()
    if not servers:
        return "This task has no MCP servers."
    out = []
    for server in servers:
        try:
            tools = rpc(server, {"method": "tools/list", "params": {}}).get("tools", [])
        except Exception as exc:
            out.append(f"server {server['name']}: unavailable ({type(exc).__name__}: {exc})")
            continue
        out.append(f"server {server['name']}: {len(tools)} tool(s)")
        for tool in tools:
            schema = json.dumps(tool.get("inputSchema", {}), separators=(",", ":"))
            out.append(f"- {tool['name']}: {(tool.get('description') or '').strip()}\n  arguments: {schema}")
    return "\n".join(out)


def call_tool(name, tool, arguments):
    server = next((s for s in _servers() if s["name"] == name), None)
    if server is None:
        return f"error: no MCP server named {name!r}; available: {', '.join(s['name'] for s in _servers()) or 'none'}"
    result = rpc(server, {"method": "tools/call", "params": {"name": tool, "arguments": arguments}})
    parts = []
    for item in result.get("content") or []:
        if item.get("type") == "text":
            parts.append(item.get("text", ""))
        elif item.get("type") == "resource":
            resource = item.get("resource") or {}
            parts.append(resource.get("text") or f"[resource {resource.get('uri', '')}]")
        else:
            parts.append(f"[{item.get('type')} content]")
    if not parts and result.get("structuredContent") is not None:
        parts.append(json.dumps(result["structuredContent"], indent=1))
    text = "\n".join(parts) or "(no output)"
    return ("error: " + text) if result.get("isError") else text


def main(argv):
    try:
        if argv[:1] == ["list"]:
            print(list_tools())
        elif argv[:1] == ["call"] and len(argv) == 4:
            arguments = json.loads(argv[3] or "{}")
            if not isinstance(arguments, dict):
                raise ValueError("arguments must be a JSON object")
            print(call_tool(argv[1], argv[2], arguments))
        else:
            print("usage: mcp_client.py list | call <server> <tool> '<json>'")
            return 2
    except (urllib.error.URLError, OSError, RuntimeError, ValueError) as exc:
        print(f"error: {type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
