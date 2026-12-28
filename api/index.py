import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# One repo, two Vercel projects: SERVICE=decision runs the decision service.
if os.getenv("SERVICE") == "decision":
    from decision.app import app  # noqa: F401
else:
    from server.app import app  # noqa: F401  (re-exported for Vercel's detection)