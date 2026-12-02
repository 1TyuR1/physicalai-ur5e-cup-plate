"""Optional loopback-only MuJoCo renderer for Apple Silicon Docker runs."""

import argparse
from concurrent.futures import Future
from contextlib import ExitStack
from functools import lru_cache
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from queue import Queue
import socket
from threading import Thread
from time import sleep

import mujoco
import numpy as np

from physical_ai.env import ManipulationEnv


PAIR = ("ur5e", "cup_plate")
RGB_SHAPE = (84, 84, 3)
RGB_BYTES = int(np.prod(RGB_SHAPE))


def is_native(robot, task):
    return (robot, task) == PAIR and bool(os.environ.get("PHYSICAL_AI_RENDER_PORT"))


@lru_cache(maxsize=1)
def connection(host, port):
    return HTTPConnection(socket.gethostbyname(host), port, timeout=10)


def render_rgb(env):
    if not is_native(env.robot, env.task):
        return env.render()
    port = int(os.environ["PHYSICAL_AI_RENDER_PORT"])
    host = os.environ.get("PHYSICAL_AI_RENDER_HOST", "host.docker.internal")
    if host not in {"127.0.0.1", "host.docker.internal"} or not 1 <= port <= 65535:
        raise ValueError("The native renderer must use a local Docker host and a valid port")
    payload = json.dumps({"parameters": env.parameters, "qpos": env.data.qpos.tolist()}).encode()
    for attempt in range(4):
        transport = connection(host, port)
        try:
            transport.request("POST", "/render", payload, {"Content-Type": "application/json"})
            response = transport.getresponse()
            frame = response.read()
            break
        except (OSError, HTTPException):
            transport.close()
            connection.cache_clear()
            if attempt == 3:
                raise
            sleep(0.2 * 2**attempt)
    if response.status != 200:
        raise ValueError(f"Native renderer returned HTTP {response.status}")
    if len(frame) != RGB_BYTES:
        raise ValueError("Invalid native renderer frame size")
    return np.frombuffer(frame, dtype=np.uint8).reshape(RGB_SHAPE).copy()


def bc_observation(env):
    if not is_native(env.robot, env.task):
        return env.bc_observation()
    return {"rgb": render_rgb(env), "proprio": env.proprio()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    scenes = {}
    pending = Queue()

    with ExitStack() as resources:
        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self):
                super().setup()
                self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

            def log_message(self, format, *values):
                return

            def do_POST(self):
                if self.path != "/render":
                    self.send_error(404)
                    return
                try:
                    size = int(self.headers["Content-Length"])
                    if not 1 <= size <= 8192:
                        raise ValueError("Invalid request size")
                    payload = json.loads(self.rfile.read(size))
                    result = Future()
                    pending.put((payload, result))
                    frame = result.result(timeout=9)
                except (KeyError, TypeError, ValueError) as error:
                    self.send_error(400, str(error))
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(frame)))
                self.end_headers()
                self.wfile.write(frame)

        with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
            print(f"Native MuJoCo renderer listening on 127.0.0.1:{server.server_port}", flush=True)
            listener = Thread(target=server.serve_forever, daemon=True)
            listener.start()
            try:
                while True:
                    payload, result = pending.get()
                    try:
                        parameters = payload["parameters"]
                        key = json.dumps(parameters, sort_keys=True)
                        if key not in scenes:
                            if len(scenes) >= 16:
                                raise ValueError("Too many distinct renderer scenes")
                            scenes[key] = resources.enter_context(ManipulationEnv(*PAIR, parameters=parameters))
                        env = scenes[key]
                        qpos = np.asarray(payload["qpos"], dtype=np.float64)
                        if qpos.shape != env.data.qpos.shape or not np.isfinite(qpos).all():
                            raise ValueError("Invalid simulator positions")
                        env.data.qpos[:] = qpos
                        mujoco.mj_forward(env.model, env.data)
                        result.set_result(env.render().tobytes())
                    except (KeyError, TypeError, ValueError) as error:
                        result.set_exception(error)
            finally:
                server.shutdown()


if __name__ == "__main__":
    main()
