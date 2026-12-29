import importlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# One repo, two Vercel projects: SERVICE=decision runs the decision service.
_module = "decision.app" if os.getenv("SERVICE") == "decision" else "server.app"

# Must stay an unindented assignment: Vercel looks for a top-level "app".
app = importlib.import_module(_module).app
