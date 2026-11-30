"""NLP News Intelligence Package.

Provides extraction, entity normalization, news ingestion, and sentiment
analysis for the AtmoGraph supply-chain ripple effect platform.
"""

from pathlib import Path
import sys

# Ensure atmograph-nlp is accessible on sys.path
_nlp_root = Path(__file__).resolve().parent.parent / "atmograph-nlp"
if str(_nlp_root) not in sys.path:
    sys.path.insert(0, str(_nlp_root))

__all__ = ["_nlp_root"]

