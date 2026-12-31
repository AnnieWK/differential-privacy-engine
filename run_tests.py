"""Fallback runner if pytest is not installed: python run_tests.py"""
import glob, importlib, os, sys, traceback
sys.path.insert(0, "src"); sys.path.insert(0, "tests")
failed = 0
for path in sorted(glob.glob("tests/test_*.py")):
    mod = importlib.import_module(os.path.basename(path)[:-3])
    for name in sorted(n for n in dir(mod) if n.startswith("test_")):
        try:
            getattr(mod, name)(); print("PASS", mod.__name__, name)
        except Exception:
            failed += 1; print("FAIL", mod.__name__, name); traceback.print_exc()
print("\nfailed:", failed)
sys.exit(1 if failed else 0)
