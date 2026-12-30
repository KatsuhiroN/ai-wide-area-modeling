# Serve web\public on http://127.0.0.1:8781 (glb / json cannot be read from file://); no-cache headers, see serve.py
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
python (Join-Path $here "serve.py") @args
