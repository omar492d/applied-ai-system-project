"""Put src/ on sys.path so tests can `import data_loader`, `import taste_model`, etc.
Keeps the flat imports used inside src/ working under pytest and Streamlit alike."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
