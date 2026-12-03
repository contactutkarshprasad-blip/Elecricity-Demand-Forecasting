"""
serve_dashboard.py
Zero-dependency, security-hardened local threaded server for the
Forecasting Tool (Jharkhand Electricity Demand Intelligence) dashboard.
"""

import os
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
import urllib.parse

DASHBOARD_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(DASHBOARD_DIR, "..", ".."))

# Support both MAIN workspace layout and standalone GitHub repository layout
if os.path.isdir(os.path.join(REPO_ROOT, "Outputs", "Dashboard", "dashboard_data")):
    DATA_DIR = os.path.join(REPO_ROOT, "Outputs", "Dashboard", "dashboard_data")
    REPORT_DIR = os.path.join(REPO_ROOT, "Outputs", "Dashboard", "Project_Complete_Research_Report")
else:
    DATA_DIR = os.path.join(REPO_ROOT, "data", "dashboard_data")
    REPORT_DIR = os.path.join(REPO_ROOT, "docs")

HOST = "127.0.0.1"
PORT = int(os.environ.get("PORT", "8085"))

ALLOWED_ENDPOINTS = {
    "live_kpis",
    "forecast_horizons",
    "historical_series",
    "model_performance",
    "peak_mw",
    "scenarios",
    "data_quality",
    "peak_alerts",
}

ALLOWED_STATIC_PATHS = {
    "/static/js/chart.min.js": os.path.join(DASHBOARD_DIR, "static", "js", "chart.min.js"),
    "/static/js/lucide.min.js": os.path.join(DASHBOARD_DIR, "static", "js", "lucide.min.js"),
}


class DashboardHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        super().end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        # 1. Strict Allowlisted API Endpoints (prevents path traversal)
        if path.startswith("/api/"):
            endpoint = path[5:].strip("/")
            if endpoint not in ALLOWED_ENDPOINTS:
                self.send_error(404, "Requested API endpoint not available.")
                return
            json_file = os.path.join(DATA_DIR, f"{endpoint}.json")
            if os.path.isfile(json_file):
                self._serve_file(json_file, "application/json; charset=utf-8")
            else:
                self.send_error(404, "Dataset feed not found.")
            return

        # 2. Report Downloads
        if path == "/download/report/markdown":
            md_candidates = [
                os.path.join(REPORT_DIR, "Project_Complete_Report.md"),
                os.path.join(REPO_ROOT, "README.md"),
            ]
            for p in md_candidates:
                if os.path.isfile(p):
                    self._serve_download(p, os.path.basename(p), "text/markdown; charset=utf-8")
                    return
            self.send_error(404, "Requested document not found.")
            return
        if path == "/download/report/docx":
            p = os.path.join(REPORT_DIR, "Project_Complete_Report.docx")
            self._serve_download(
                p,
                "Project_Complete_Report.docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
            return
        if path == "/download/report/html":
            p = os.path.join(REPORT_DIR, "Project_Complete_Report.html")
            self._serve_download(p, "Project_Complete_Report.html", "text/html; charset=utf-8")
            return

        # 3. Root Index HTML
        if path in ("/", "/index.html"):
            index_path = os.path.join(DASHBOARD_DIR, "index.html")
            if os.path.isfile(index_path):
                self._serve_file(index_path, "text/html; charset=utf-8")
                return

        # 4. Allowlisted Static Assets Only
        if path in ALLOWED_STATIC_PATHS and os.path.isfile(ALLOWED_STATIC_PATHS[path]):
            self._serve_file(ALLOWED_STATIC_PATHS[path], "application/javascript; charset=utf-8")
            return

        self.send_error(404, "Resource not found.")

    def _serve_file(self, filepath, content_type):
        with open(filepath, "rb") as f:
            payload = f.read()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _serve_download(self, filepath, filename, content_type):
        if os.path.isfile(filepath):
            with open(filepath, "rb") as f:
                payload = f.read()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        else:
            self.send_error(404, "Requested document not found.")


def run_server():
    server_address = (HOST, PORT)
    httpd = ThreadingHTTPServer(server_address, DashboardHandler)
    print("================================================================")
    print("FORECASTING TOOL | JHARKHAND ELECTRICITY DEMAND INTELLIGENCE")
    print(f"Local Server running at: http://{HOST}:{PORT}")
    print(f"Data Source: {DATA_DIR}")
    print("================================================================")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
        httpd.server_close()


if __name__ == "__main__":
    run_server()
