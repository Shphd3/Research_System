"""Extend the canonical SCO client's read-response normalizer for a newer workspace field."""
import importlib.util
from pathlib import Path
import os, sys
from http.server import ThreadingHTTPServer

original = Path("/data/250010109/MoE_Router/experiments/20260808_online_spectral_router_30b_v1/scripts/acp_workspace_compat_proxy.py")
os.environ.setdefault("ACP_COMPAT_PORT", "18087")
spec = importlib.util.spec_from_file_location("canonical_sco_proxy", original)
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)
upstream_clean = bridge.clean

def clean(value):
    if isinstance(value, dict):
        value = {key: entry for key, entry in value.items() if key != "service_time_expression"}
    return upstream_clean(value)

if __name__ == "__main__":
    bridge.clean = clean
    ThreadingHTTPServer(("127.0.0.1", bridge.PORT), bridge.Handler).serve_forever()
