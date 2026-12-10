"""Make a new API key: prints the key (give it to the client, once) and the line for the keys file.

    python scripts/new_api_key.py <name> [max_streams]

Only the hash goes into OPENFLUX_API_KEYS_FILE; the server never stores the key itself.
"""

import hashlib
import secrets
import sys


def main() -> None:
    if len(sys.argv) not in (2, 3) or not sys.argv[1].strip() or " " in sys.argv[1]:
        sys.exit(__doc__)
    key = "ofx_" + secrets.token_urlsafe(32)
    line = f"{sys.argv[1]} sha256:{hashlib.sha256(key.encode()).hexdigest()}"
    if len(sys.argv) == 3:
        line += f" {int(sys.argv[2])}"
    print(f"key (give to the client):   {key}")
    print(f"keys file line:             {line}")


if __name__ == "__main__":
    main()
