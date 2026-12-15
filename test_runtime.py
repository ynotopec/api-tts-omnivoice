import http.server
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import wave

import yaml


ROOT = Path(__file__).resolve().parent


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("run.sh", "docker-run.sh", "install.sh", "omnivoice.yaml"):
            shutil.copy(ROOT / name, self.root)
        self.env = {"HOME": tmp.name, "PATH": f"{tmp.name}/bin:/usr/bin:/bin",
                    "VENV_DIR": tmp.name}
        (self.root / "bin").mkdir()
        self.stub("vllm", """
test "$VLLM_API_KEY" = test-secret && test -z "${API_KEY:-}" || exit 9
echo "child-gpu=${CUDA_VISIBLE_DEVICES-unset}"
printf '%s\\n' "$@"
""")
        self.stub("docker", 'printf "%s\\n" "$@"')

    def stub(self, name, body):
        path = self.root / "bin" / name
        path.write_text("#!/bin/bash\n" + body)
        path.chmod(0o700)

    def launch(self, config, *args, script="run.sh", ok=True):
        (self.root / ".env").write_text(config)
        result = subprocess.run(["bash", str(self.root / script), *args],
                                env=self.env, capture_output=True, text=True)
        output = result.stdout + result.stderr
        self.assertNotIn("test-secret", output)
        self.assertNotIn("--api-key", output)
        self.assertEqual(result.returncode == 0, ok, output)
        return output

    def test_legacy_config(self):
        out = self.launch("API_KEY=test-secret\nDTYPE=float16\nGPU_MEMORY_UTILIZATION=0.01\nMAX_MODEL_LEN=4096",
                          "10.0.1.1", "8581")
        self.assertIn("--host\n10.0.1.1\n--port\n8581", out)
        self.assertIn("--dtype\nfloat32", out)
        self.assertIn("using float32 instead of float16", out)
        self.assertIn("--stage-configs-path\n" + str(self.root / "omnivoice.yaml"), out)
        self.assertIn("WARNING", out)
        self.assertNotIn("--gpu-memory-utilization", out)
        self.assertNotIn("--max-model-len", out)

    def test_defaults(self):
        out = self.launch("VLLM_API_KEY=test-secret")
        self.assertIn("--dtype\nfloat32", out)
        self.assertNotIn("--trust-remote-code", out)
        stage, = yaml.safe_load((ROOT / "omnivoice.yaml").read_text())["stage_args"]
        self.assertEqual(stage["stage_type"], "diffusion")
        self.assertEqual(stage["engine_args"]["model_class_name"], "OmniVoicePipeline")
        self.assertEqual(stage["engine_args"]["dtype"], "float32")
        for field in ("trust_remote_code", "gpu_memory_utilization"):
            self.assertNotIn(field, stage["engine_args"])

    def test_gpu_visibility(self):
        config = (ROOT / ".env.example").read_text().replace("VLLM_API_KEY=", "VLLM_API_KEY=test-secret")
        self.assertIn("child-gpu=unset\n", self.launch(config))
        for value in ("", "2,3", "GPU-example"):
            self.env["CUDA_VISIBLE_DEVICES"] = value
            self.assertIn(f"child-gpu={value}\n", self.launch(config))
        self.assertIn("child-gpu=1\n", self.launch(config + "CUDA_VISIBLE_DEVICES=1"))

    def test_injected_key_with_blank_template(self):
        self.env["VLLM_API_KEY"] = "test-secret"
        self.launch((ROOT / ".env.example").read_text())

    def test_custom_stage_precision(self):
        stage = self.root / "custom.yaml"
        stage.write_text("stage_args: []")
        out = self.launch(f"API_KEY=test-secret\nSTAGE_CONFIGS_PATH={stage}\nDTYPE=bfloat16")
        self.assertIn("--dtype\nbfloat16", out)

    def test_native_key_precedence(self):
        self.launch("API_KEY=old-key\nVLLM_API_KEY=test-secret")

    def test_docker_gpu_selection(self):
        self.env["DOCKER_GPUS"] = "device=1"
        out = self.launch("VLLM_API_KEY=test-secret", script="docker-run.sh")
        self.assertIn("--gpus\ndevice=1\n", out)
        self.assertIn("--env-file\n.env", out)

    def test_key_file(self):
        key = self.root / "key"
        key.write_text("test-secret\n")
        config = f"API_KEY_FILE={key}\nHOST=10.0.1.1\nPORT=8581\nDTYPE=bfloat16"
        self.assertIn("--dtype\nfloat32", self.launch(config))
        out = self.launch(config, script="docker-run.sh")
        self.assertIn("10.0.1.1:8581:8091", out)
        self.assertIn("dst=/run/secrets/omnivoice,readonly", out)
        self.assertNotIn("--ipc=host", out)

    def test_invalid_config(self):
        for config in ("", "API_KEY=change-me", "API_KEY_FILE=/missing",
                       "API_KEY=test-secret\nDTYPE=bad"):
            self.launch(config, ok=False)

    def test_other_model(self):
        out = self.launch("MODEL_ID=other\nAPI_KEY=test-secret\nTRUST_REMOTE_CODE=1")
        self.assertIn("--trust-remote-code", out)
        self.assertIn("--gpu-memory-utilization", out)
        self.assertNotIn("--stage-configs-path", out)

    def test_benchmark(self):
        calls = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                auth = self.headers.get("Authorization") == "Bearer test-secret"
                calls.append(auth)
                self.send_response(200 if auth else 401)
                self.end_headers()
                if auth:
                    buf = io.BytesIO()
                    with wave.open(buf, "wb") as w:
                        w.setparams((1, 2, 24000, 0, "NONE", "NONE"))
                        w.writeframes(bytes(48000))
                    self.wfile.write(buf.getvalue())

        with http.server.HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                result = subprocess.run([sys.executable, str(ROOT / "benchmark.py"),
                                         "--port", str(server.server_port), "--runs", "2"],
                                        env=dict(self.env, API_KEY="test-secret"),
                                        capture_output=True, text=True, timeout=10)
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(calls, [False, True, True, True])
        self.assertIn("audio=1.000s", result.stdout)
        self.assertIn("median latency", result.stdout)

    def test_existing_cuda_venv(self):
        (self.root / "pyvenv.cfg").touch()
        (self.root / "bin/activate").touch()
        self.stub("uv", 'test -z "${API_KEY:-}" || exit 9\nprintf "%s\\n" "$*"')
        self.stub("python", "cat >/dev/null")
        out = self.launch("API_KEY=test-secret\nVLLM_CUDA_TAG=cu130", script="install.sh")
        self.assertIn("--torch-backend=cu130", out)
        self.assertIn("vllm-0.19.0+cu130", out)
        self.assertNotIn("--clear", out)
        self.assertNotIn("--reinstall", out)

    def test_resources(self):
        self.stub("nvidia-smi", 'echo "$PPID, 172"\necho "0, 9000"')
        proc = subprocess.Popen([sys.executable, str(ROOT / "resources.py"), str(os.getpid())],
                                env=self.env, stdout=subprocess.PIPE, text=True)
        output, _ = proc.communicate(timeout=10)
        self.assertEqual(proc.returncode, 0)
        self.assertIn("PSS=", output)
        self.assertIn(f"GPU PID {proc.pid} memory=172 MiB", output)
        self.assertNotIn("GPU PID 0 ", output)
