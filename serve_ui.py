import subprocess
import json
import urllib.request
import urllib.error
from http.server import HTTPServer, BaseHTTPRequestHandler

API_URL = "http://localhost:8000"

class Handler(BaseHTTPRequestHandler):

    def _send_json(self, code, data):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _proxy_to_api(self, method):
        path = self.path[len("/api"):]
        url = API_URL + path
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length) if length > 0 else None
        headers = {}
        for h in ("Authorization", "Content-Type"):
            if h in self.headers:
                headers[h] = self.headers[h]
        req = urllib.request.Request(url, data=body, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                content = resp.read()
                self.send_response(resp.status)
                self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
        except urllib.error.HTTPError as e:
            content = e.read()
            self.send_response(e.code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        except Exception as e:
            self._send_json(500, {"error": str(e)})

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            try:
                with open("ui.html", "rb") as f:
                    content = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            except Exception as e:
                self.send_error(500, str(e))
        elif self.path.startswith("/api/"):
            self._proxy_to_api("GET")
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path == "/get_token":
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length))
            user_id = body.get("user_id", "test-user-001")
            role = body.get("role", "SURG")
            try:
                cmd = ["docker", "exec", "deployment-api-1", "python", "-c",
                       f"from app.core.security import create_access_token; print(create_access_token('{user_id}', role='{role}'))"]
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
                token = result.stdout.strip()
                if not token or "." not in token:
                    raise RuntimeError(f"Token invalido: {result.stderr}")
                self._send_json(200, {"token": token})
            except Exception as e:
                self._send_json(500, {"error": str(e)})
        elif self.path.startswith("/api/"):
            self._proxy_to_api("POST")
        else:
            self.send_error(404)

    def do_DELETE(self):
        if self.path.startswith("/api/"):
            self._proxy_to_api("DELETE")
        else:
            self.send_error(404)

    def log_message(self, format, *args):
        print(f"[{self.address_string()}] {format % args}")

if __name__ == "__main__":
    port = 8080
    print("")
    print("  SERVIDOR CON PROXY corriendo en:")
    print(f"  >>> http://localhost:{port}")
    print("")
    print("  Para detener: Ctrl+C")
    print("")
    HTTPServer(("localhost", port), Handler).serve_forever()
