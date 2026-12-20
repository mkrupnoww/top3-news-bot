"""Render service units for the local checkout without changing systemd."""
import os
from pathlib import Path
import re
import sys


def render(root: Path, destination: Path, user: str, group: str) -> None:
    root = root.resolve(strict=True)
    # Reject systemd specifiers, expansion, quoting and directive injection.
    if not re.fullmatch(r"/[A-Za-z0-9_./-]+", str(root)):
        raise ValueError("Unsupported installation path")
    if not all(re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_-]*", name) for name in (user, group)):
        raise ValueError("Expected a service account and group name")
    if user == "root":
        raise ValueError("Use a non-root service account")
    source = Path(__file__).resolve().parents[1] / "config" / "systemd"
    for template in source.glob("*.service.in"):
        text = template.read_text().replace("@PROJECT_DIR@", str(root))
        text = text.replace("@SERVICE_USER@", user).replace("@SERVICE_GROUP@", group)
        if re.search(r"@[A-Z_]+@", text):
            raise ValueError(f"Unknown placeholder in {template.name}")
        (destination / template.stem).write_text(text)


if __name__ == "__main__":
    import grp
    import pwd

    render(
        Path(sys.argv[1]), Path(sys.argv[2]),
        os.environ.get("TOP3_SERVICE_USER") or pwd.getpwuid(os.getuid()).pw_name,
        os.environ.get("TOP3_SERVICE_GROUP") or grp.getgrgid(os.getgid()).gr_name,
    )
