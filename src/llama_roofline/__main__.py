"""Allow ``python -m llama_roofline`` as an alias for the ``llama-roofline`` command."""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
