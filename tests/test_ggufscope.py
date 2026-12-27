import contextlib
import io
import random
import re
import struct
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from ggufscope import GGUFError, read
from ggufscope.cli import main

sys.path.insert(0, str(Path(__file__).parent.parent / "examples"))
from make_tiny import build, tiny  # noqa: E402


class Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name, "m.gguf")

    def open(self, data):
        self.path.write_bytes(data)
        return read(self.path)


class Reading(Case):
    def test_tiny_model(self):
        model = self.open(tiny())
        self.assertEqual((model.version, len(model.tensors), model.weights), (3, 5, 512 * 256 + 2 * (65536 + 256)))
        self.assertEqual(model.by_type()["Q8_0"], (1, 131072, 139264))
        self.assertEqual(str(model.metadata["tokenizer.ggml.tokens"]), "[512 items]")
        self.assertEqual(model.cache(1000), 2 * 2 * (64 + 64) * 2 * 1000)
        self.assertEqual(model.problems(), [])
        self.assertEqual(model.data_start + sum(-(-t.size // 32) * 32 for t in model.tensors), model.size)

    def test_big_endian(self):
        data = b"GGUF" + struct.pack(">IQQ", 3, 0, 1) + struct.pack(">Q", 1) + b"k" + struct.pack(">II", 4, 77)
        self.assertEqual(self.open(data).metadata, {"k": 77})

    def test_damage_is_found(self):
        data = tiny()
        self.assertIn("cut off", self.open(data[:-100]).problems()[0])
        odd = self.open(build({"general.architecture": "x"}, [("a", (100,), 12, b""), ("a", (4,), 99, b"")]))
        text = " ".join(odd.problems())
        for part in ("two tensors named a", "rows of 100", "type 99 is not known"):
            self.assertIn(part, text)

    def test_broken_headers_never_crash_or_hang(self):
        for data, message in ((b"ZIP!" + bytes(50), "not a GGUF"), (b"GG", "ends in the middle"),
                              (b"GGUF" + struct.pack("<IQQ", 1, 0, 0), "version 1"),
                              (b"GGUF" + struct.pack("<IQQ", 3, 1 << 60, 0), "damaged")):
            with self.assertRaisesRegex(GGUFError, message):
                self.open(data)
        rng, data = random.Random(5), tiny()
        for _ in range(400):
            broken = bytearray(data)
            for _ in range(rng.randrange(1, 6)):
                broken[rng.randrange(6000)] = rng.randrange(256)
            with contextlib.suppress(GGUFError):
                self.open(bytes(broken[:rng.choice((len(data), rng.randrange(len(data))))])).problems()


class Remote(Case):
    def serve(self, data, ranges=True):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                a, b = map(int, re.findall(r"\d+", self.headers["Range"]))
                part = data[a:b + 1] if ranges else b"x"
                self.send_response(206 if ranges else 200)
                self.send_header("Content-Range", f"bytes {a}-{a + len(part) - 1}/{len(data)}")
                self.end_headers()
                self.wfile.write(part)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}/m.gguf"

    def test_only_the_header_is_fetched(self):
        words = [f"word number {i}" for i in range(60_000)]
        data = build({"general.architecture": "x", "tokens": words}, [("a", (1 << 20,), 0, bytes(4 << 20))])
        model = read(self.serve(data))
        self.assertEqual((model.weights, model.size, model.problems()), (1 << 20, len(data), []))
        self.assertLess(model.fetched, 3 << 20)

    def test_a_server_without_ranges_is_refused(self):
        with self.assertRaisesRegex(GGUFError, "parts of a file"):
            read(self.serve(tiny(), ranges=False))


class CommandLine(Case):
    def test_commands(self):
        def cli(*args):
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                code = main([str(a) for a in args])
            return code, out.getvalue()

        self.path.write_bytes(tiny())
        self.assertIn("Tiny demo", cli("show", self.path, "--tensors")[1])
        self.assertIn("0 tensors have another type", cli("compare", self.path, self.path)[1])
        self.assertIn('"llama.block_count": 2', cli("meta", self.path)[1])
        self.assertEqual(cli("check", self.path)[0], 0)
        self.path.write_bytes(tiny()[:-9000])
        self.assertEqual(cli("check", self.path)[0], 1)
        self.assertEqual(cli("show", "missing")[0], 2)


if __name__ == "__main__":
    unittest.main()
