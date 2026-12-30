r"""Serve web/public for testing on this PC: http://127.0.0.1:8781 . Every response says "no-cache", so the browser re-checks each file
(a plain reload otherwise keeps old JavaScript modules). Pass --lan to listen on all interfaces (other devices on the same network).
    python serve.py [--lan] [port]"""
import http.server, functools, os, sys
class H(http.server.SimpleHTTPRequestHandler):
    def end_headers(self): self.send_header("Cache-Control", "no-cache"); super().end_headers()
args = [a for a in sys.argv[1:] if not a.startswith("--")]; port = int(args[0]) if args else 8781
host = "0.0.0.0" if "--lan" in sys.argv else "127.0.0.1"
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "public")
print("serving", root, "on http://%s:%d  (Ctrl+C to stop)" % (host, port), flush=True)
http.server.ThreadingHTTPServer((host, port), functools.partial(H, directory=root)).serve_forever()
