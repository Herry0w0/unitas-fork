"""Allow ``python -m unitas.inference.galbot_client`` execution."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
