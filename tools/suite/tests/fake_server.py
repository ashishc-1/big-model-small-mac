"""A small fake OpenAI-compatible server for testing the runner. No model: answers come from a Python function.

    srv = FakeServer(responder)        responder(body) -> dict(content=..., finish_reason='stop', reasoning_content=None)
    srv.port, srv.requests (all request bodies), srv.fail_after (then every request gets HTTP 500),
    srv.fail_once (set of request numbers that get one HTTP 500), srv.stop()
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeServer:
    def __init__(self, responder):
        self.responder, self.requests, self.fail_after, self.fail_once, self.count = responder, [], None, set(), 0
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass

            def _send(self, code, obj):
                b = json.dumps(obj).encode()
                self.send_response(code); self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)

            def do_GET(self):
                if self.path == '/props': self._send(200, {'build_info': 'fake-1', 'default_generation_settings': {'n_ctx': 16384}})
                elif self.path == '/v1/models': self._send(200, {'data': [{'id': 'fake-model'}]})
                elif self.path == '/health': self._send(200, {'status': 'ok'})
                else: self._send(404, {'error': 'not found'})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if self.path != '/v1/chat/completions': return self._send(404, {'error': 'not found'})
                outer.count += 1
                if outer.count in outer.fail_once:
                    outer.fail_once.discard(outer.count); outer.count -= 1
                    return self._send(500, {'error': 'injected failure'})
                if outer.fail_after is not None and len(outer.requests) >= outer.fail_after:
                    return self._send(500, {'error': 'server is down'})
                outer.requests.append(body)
                r = outer.responder(body)
                n = max(1, len(r['content'].split()))
                msg = {'role': 'assistant', 'content': r['content']}
                if r.get('reasoning_content') is not None: msg['reasoning_content'] = r['reasoning_content']
                self._send(200, {'id': 'x', 'object': 'chat.completion', 'model': 'fake-model',
                                 'choices': [{'index': 0, 'message': msg, 'finish_reason': r.get('finish_reason', 'stop')}],
                                 'usage': {'prompt_tokens': 10, 'completion_tokens': n, 'total_tokens': 10 + n},
                                 'timings': {'prompt_n': 10, 'prompt_ms': 100.0, 'predicted_n': n, 'predicted_ms': n * 50.0}})
        self.httpd = ThreadingHTTPServer(('127.0.0.1', 0), H)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def stop(self):
        self.httpd.shutdown(); self.httpd.server_close()
