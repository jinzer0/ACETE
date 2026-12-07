"""Compatibility entry point for the already running first development launcher."""
import os
import sys

here=os.path.dirname(os.path.abspath(__file__))
if __name__ == '__main__':
    os.execv(sys.executable,[sys.executable,'-P',os.path.join(here,'choose_candidates.py')])
else:
    import importlib
    original=sys.path[:]
    try:
        sys.path[:]=[path for path in original if os.path.abspath(path)!=here]
        del sys.modules[__name__]
        native=importlib.import_module(__name__)
        globals().update(native.__dict__)
    finally:
        sys.path[:]=original
