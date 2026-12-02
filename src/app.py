import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from config import METRICS_PATH
from predict import HeartDiseasePredictor


INDEX_PATH = Path(__file__).resolve().parent / "index.html"
MAX_REQUEST_BYTES = 16_384
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class CardioSenseHandler(BaseHTTPRequestHandler):
    predictor: HeartDiseasePredictor | None = None
    model_error: str | None = None

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        origin = self.headers.get("Origin")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        if origin and self._is_local_origin(origin):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.end_headers()
        self.wfile.write(body)

    @staticmethod
    def _is_local_origin(origin: str) -> bool:
        parsed_origin = urlsplit(origin)
        return parsed_origin.scheme == "http" and parsed_origin.hostname in LOCAL_HOSTS

    def do_OPTIONS(self) -> None:
        origin = self.headers.get("Origin")
        if origin and not self._is_local_origin(origin):
            self._send_json(403, {"error": "Only localhost web pages may access this API."})
            return

        self.send_response(204)
        self.send_header("Allow", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", "0")
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.end_headers()

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            body = INDEX_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/metrics":
            if not METRICS_PATH.exists():
                self._send_json(503, {"error": "Evaluation metrics not found. Train the model first."})
                return
            try:
                with open(METRICS_PATH, "r", encoding="utf-8") as metrics_file:
                    metrics = json.load(metrics_file)
            except json.JSONDecodeError as error:
                self._send_json(500, {"error": f"Evaluation metrics file is invalid: {error}"})
                return
            except OSError as error:
                self._send_json(500, {"error": f"Could not read evaluation metrics: {error}"})
                return
            metrics["prediction_available"] = self.predictor is not None
            if self.model_error:
                metrics["model_error"] = self.model_error
            self._send_json(200, metrics)
            return

        self._send_json(404, {"error": "Not found."})

    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/api/predict":
            self._send_json(404, {"error": "Not found."})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length."})
            return
        if content_length <= 0 or content_length > MAX_REQUEST_BYTES:
            self._send_json(413, {"error": "Request body is missing or too large."})
            return

        try:
            patient = json.loads(self.rfile.read(content_length))
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._send_json(400, {"error": "Request body must be valid JSON."})
            return
        if not isinstance(patient, dict):
            self._send_json(400, {"error": "Request body must be a patient object."})
            return

        if self.predictor is None:
            self._send_json(
                503,
                {"error": self.model_error or "TensorFlow model is unavailable."},
            )
            return

        try:
            result = self.predictor.predict(patient)
        except ValueError as error:
            self._send_json(400, {"error": str(error)})
            return
        except RuntimeError as error:
            self.log_error("Prediction failed: %s", error)
            self._send_json(500, {"error": str(error)})
            return
        self._send_json(200, result)


def main() -> None:
    try:
        CardioSenseHandler.predictor = HeartDiseasePredictor()
        CardioSenseHandler.model_error = None
    except FileNotFoundError as error:
        CardioSenseHandler.predictor = None
        CardioSenseHandler.model_error = str(error)
    except ImportError:
        CardioSenseHandler.predictor = None
        CardioSenseHandler.model_error = (
            "TensorFlow could not load. Check that its native runtime is approved "
            "by Windows Application Control."
        )
    except (OSError, ValueError) as error:
        CardioSenseHandler.predictor = None
        CardioSenseHandler.model_error = f"Could not load the TensorFlow model: {error}"

    if CardioSenseHandler.model_error:
        print(f"Prediction is unavailable: {CardioSenseHandler.model_error}")

    server = HTTPServer(("127.0.0.1", 8000), CardioSenseHandler)
    print("CardioSense is running at http://127.0.0.1:8000")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping CardioSense.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
