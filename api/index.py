import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from server.app import app  # noqa: F401  (re-exported for Vercel's detection)
