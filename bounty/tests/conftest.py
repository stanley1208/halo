"""Fixtures shared by the tests: one local executor, each seed problem's clean task built once, and a chat
endpoint served from this process."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from bounty.execution import LocalExecutor
from bounty.problems import SEED_PROBLEMS
from bounty.workspaces import build_cases, build_clean_task


class ChatServer:
    """Answers POST /v1/chat/completions with whatever `respond` returns for the request body: a status and a
    JSON payload. Every request body and its headers are kept in `requests`."""

    def __init__(self):
        self.requests = []
        self.respond = lambda body: (200, build_reply("ok"))
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                server.requests.append({"body": body, "headers": dict(self.headers), "path": self.path})
                status, payload = server.respond(body)
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                return

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.http.shutdown()
        self.http.server_close()


def build_reply(text, prompt_tokens=11, completion_tokens=7):
    return {
        "choices": [{"message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    }


@pytest.fixture
def chat_server():
    server = ChatServer()
    yield server
    server.close()


@pytest.fixture(scope="session")
def executor():
    return LocalExecutor()


@pytest.fixture(scope="session")
def clean_tasks(executor):
    return {
        problem.problem_id: build_clean_task(problem, build_cases(problem, executor)) for problem in SEED_PROBLEMS
    }
