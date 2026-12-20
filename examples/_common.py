"""Shared config helper for the examples in this directory.

Reads connection details from environment variables so the example
scripts never need real credentials hardcoded, neither in the repo nor
pasted in by hand every time you test locally:

    export JUPYTER_BASE_URL="https://HOST/PATH/TO/JUPYTER/"
    export JUPYTER_TOKEN="a-short-lived-jupyterhub-token"
    export JUPYTER_INSECURE_TLS=1   # only for a self-signed local server
"""

import os
import ssl


def base_url() -> str:
    value = os.environ.get("JUPYTER_BASE_URL")
    if not value:
        raise SystemExit("set JUPYTER_BASE_URL (see examples/_common.py)")
    return value


def token() -> str:
    value = os.environ.get("JUPYTER_TOKEN")
    if not value:
        raise SystemExit("set JUPYTER_TOKEN (see examples/_common.py)")
    return value


def ssl_context() -> ssl.SSLContext | None:
    """None (the default) uses normal certificate verification. Set
    JUPYTER_INSECURE_TLS=1 only against a local server with a self-signed
    certificate you already trust, never against a real deployment."""
    if os.environ.get("JUPYTER_INSECURE_TLS") == "1":
        context = ssl.create_default_context()
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        return context
    return None
