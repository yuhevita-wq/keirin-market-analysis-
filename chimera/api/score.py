from http.server import BaseHTTPRequestHandler
import json
from engine import predict
class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            size=int(self.headers['Content-Length'])
            if not 0<size<=150000:raise ValueError()
            row=json.loads(self.rfile.read(size))
            out=predict(row)
            data=json.dumps(out,allow_nan=False).encode()
            self.send_response(200)
        except Exception:
            self.send_response(400)
            data=b'{"error":"Invalid card or odds"}'
        self.send_header('Content-Type','application/json')
        self.end_headers()
        self.wfile.write(data)
