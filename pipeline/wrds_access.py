"""Optional WRDS client used only when explicitly running a fetch script."""
import os


def connect(args):
    """Leave password prompts, credential storage and MFA to the official client."""
    user = (getattr(args, "user", None) or os.getenv("WRDS_USERNAME", "")).strip()
    if not user:
        raise SystemExit("Set WRDS_USERNAME to your WRDS login before running a fetch script.")
    try:
        import wrds
    except ModuleNotFoundError as exc:
        if exc.name != "wrds":
            raise
        raise SystemExit("Fetching licensed extracts requires 'python -m pip install wrds'.") from exc
    return wrds.Connection(wrds_username=user), user
