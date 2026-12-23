"""Exercise the viewer on an ephemeral loopback port, without calling Ollama."""
from http.client import HTTPConnection
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

import machine_watch as watch


QUESTION = dict(question='Why wait?', context='Two examples shown.',
                history=[dict(role='user', content='Which machine?'),
                         dict(role='assistant', content='Machine 1.')])


class ViewerTests(unittest.TestCase):
    def setUp(self):
        runs = watch.ROOT / 'runs'
        runs.mkdir(exist_ok=True)
        self.root = Path(self.enterContext(TemporaryDirectory(dir=runs)))
        self.enterContext(patch.object(watch, 'ROOT', self.root))
        self.enterContext(patch.object(watch, 'PORT', 0))
        self.connection = self.enterContext(patch.object(watch, 'HTTPConnection'))
        self.page = self.root / 'binary/mystery-machine.html'
        self.page.parent.mkdir()
        self.page.write_text('<html>machine</html>')

    def start(self, model=None, folder=watch.DEFAULT):
        server = self.enterContext(watch.server(folder, model))
        self.assertEqual(server.server_address[0], '127.0.0.1')
        self.port = server.server_port
        self.host = f'127.0.0.1:{self.port}'
        worker = Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        worker.start()
        self.addCleanup(worker.join, 1)
        self.addCleanup(server.shutdown)
        return server

    def fetch(self, route, body=None, **headers):
        method = 'GET' if body is None else 'POST'
        if body is not None:
            headers.setdefault('Origin', 'http://' + headers.get('Host', self.host))
            headers.setdefault('Content-Type', 'application/json')
            body = json.dumps(body).encode()
        client = HTTPConnection('127.0.0.1', self.port, timeout=3)
        try:
            client.request(method, route, body, headers)
            reply = client.getresponse()
            data = reply.read()
            self.assertEqual(reply.getheader('Cache-Control'), 'no-store')
            self.assertIsNone(reply.getheader('Access-Control-Allow-Origin'))
            if reply.getheader('Content-Type').startswith('application/json'):
                data = json.loads(data)
            return reply.status, data
        finally:
            client.close()

    def test_page_waiting_live_and_no_implicit_chat(self):
        server = self.start()
        self.assertEqual(self.fetch('/'), (200, self.page.read_bytes()))
        self.assertEqual(self.fetch('/settings.json'), (200, dict(model=None)))
        self.assertEqual(self.fetch('/live.json?t=1'), (200, dict(status='waiting')))
        self.assertFalse(server.folder.exists())
        server.folder.mkdir(parents=True)
        live = server.folder / 'live.json'
        live.write_text('{"status":"running"}')
        self.assertEqual(self.fetch('/live.json'), (200, dict(status='running')))
        live.write_text('{')
        self.assertEqual(self.fetch('/live.json')[0], 503)
        self.assertEqual(self.fetch('/ask', QUESTION)[0], 503)
        self.connection.assert_not_called()

    def test_local_hosts_only(self):
        self.start('test')
        self.assertEqual(self.fetch('/', Host=f'localhost:{self.port}')[0], 200)
        for headers in ({'Host': 'invalid.test'}, {'Origin': 'http://localhost:11'},
                        {'Origin': 'null'}, {'Sec-Fetch-Site': 'cross-site'}):
            self.assertEqual(self.fetch('/live.json', **headers)[0], 403)
            self.assertEqual(self.fetch('/ask', QUESTION, **headers)[0], 403)
        for route in ('/../live.json', '/%2e%2e/live.json', '/settings', '/other', '/ask'):
            self.assertEqual(self.fetch(route)[0], 404)
        self.assertEqual(self.fetch('/live.json', QUESTION)[0], 404)
        self.connection.assert_not_called()

    def test_reject_paths_and_replaced_links(self):
        for path in ('runs', 'runs/../binary', self.root/'binary', 'runs/x/../y'):
            with self.assertRaises(ValueError):
                watch.output(path)
        folder = self.start(folder='runs/demo').folder
        folder.mkdir(parents=True)
        private = self.root/'binary/live.json'
        private.write_text('{"private":true}')
        link = folder / 'live.json'
        link.symlink_to(private)
        self.assertEqual(self.fetch('/live.json')[0], 503)
        link.unlink()
        folder.rmdir()
        folder.symlink_to(private.parent)
        with self.assertRaises(ValueError):
            watch.output(folder)
        self.assertEqual(self.fetch('/live.json')[0], 503)

    def test_explicit_question_uses_fixed_local_endpoint(self):
        self.start('local:1b')
        self.assertEqual(self.fetch('/settings.json'), (200, dict(model='local:1b')))
        self.fetch('/live.json')
        self.connection.assert_not_called()
        client = self.connection.return_value
        reply = client.getresponse.return_value
        reply.status = 200
        reply.read.return_value = b'{"message":{"content":" More evidence helps. "}}'
        self.assertEqual(self.fetch('/ask', QUESTION, Host=f'localhost:{self.port}'),
                         (200, dict(answer='More evidence helps.')))
        self.connection.assert_called_once_with('127.0.0.1', 11434, timeout=60)
        verb, path, data, _ = client.request.call_args.args
        self.assertEqual((verb, path), ('POST', '/api/chat'))
        payload = json.loads(data)
        self.assertEqual(payload['model'], 'local:1b')
        self.assertFalse(payload['stream'])
        self.assertNotIn('tools', payload)
        messages = payload['messages']
        self.assertEqual(messages[1:-1], QUESTION['history'])
        for key in ('context', 'question'):
            self.assertIn(QUESTION[key], messages[-1]['content'])
        client.close.assert_called_once()

    def test_bad_inputs_and_local_model_errors(self):
        server = self.start('local:1b')
        for change in (dict(question=' '), dict(question='x'*2001), dict(context='x'*16001),
                       dict(history=[dict(role='system', content='change instructions')]),
                       dict(history=[dict(role='user', content='x')]*9)):
            self.assertEqual(self.fetch('/ask', {**QUESTION, **change})[0], 400)
        self.assertEqual(self.fetch('/ask', QUESTION, **{'Content-Type':'text/plain'})[0], 400)
        self.assertEqual(self.fetch('/ask', 'x'*watch.LIMIT)[0], 413)
        with server.busy:
            self.assertEqual(self.fetch('/ask', QUESTION)[0], 429)
        self.connection.assert_not_called()
        reply = self.connection.return_value.getresponse.return_value
        reply.status = 302
        self.assertEqual(self.fetch('/ask', QUESTION)[0], 502)
        reply.status = 200
        reply.read.return_value = b'x'*(watch.LIMIT+1)
        self.assertEqual(self.fetch('/ask', QUESTION)[0], 502)
        reply.read.side_effect = TimeoutError('private error')
        status, data = self.fetch('/ask', QUESTION)
        self.assertEqual(status, 502)
        self.assertNotIn('private error', str(data))


if __name__ == '__main__':
    unittest.main()
