"""
User store: usernames, roles and salted PBKDF2 password hashes.

BACKEND=azure  users live in Cosmos DB, in the same `users` container and document shape as
               Day 2 ({"id": username, "role", "password_hash", "created_at"}), so a user
               created through the Day 2 data platform's API can log in here with the same password.
               The bootstrap admin is created in Cosmos at startup, exactly like Day 2.
BACKEND=local  users live in a JSON file (USERS_FILE, default users.json). The bootstrap
               admin always exists, even when the file is missing.

Manage users from the repository root (works with either backend):
    python -m app.users add alice --role viewer        (asks for the password)
    python -m app.users add bob --role analyst --password s3cret-pass
    python -m app.users list
    python -m app.users remove alice
"""

import argparse
import getpass
import json
import re
import sys
import time
from functools import lru_cache

from app.auth_core import ROLES, USERNAME_PATTERN, hash_password
from app.config import get_settings


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------------------------------------------------------------
# local: users.json
# ---------------------------------------------------------------
def load_users() -> dict[str, dict]:
    """{username: {"role", "password_hash", "created_at"}}. Read on every call, so edits apply at once."""
    path = get_settings().users_file
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_users(users: dict[str, dict]) -> None:
    get_settings().users_file.write_text(json.dumps(users, indent=2), encoding="utf-8")


@lru_cache
def _bootstrap_hash(password: str) -> str:
    return hash_password(password)   # hashed once per process, not on every login


# ---------------------------------------------------------------
# azure: Cosmos DB `users` container (shared with Day 2)
# ---------------------------------------------------------------
def _cosmos_get(username: str) -> dict | None:
    from azure.core.exceptions import ResourceNotFoundError

    from app.azure_clients import users

    try:
        return users().read_item(item=username, partition_key=username)
    except ResourceNotFoundError:
        return None


def ensure_bootstrap_admin() -> None:
    """BACKEND=azure: create the first admin in Cosmos if it doesn't exist (same as Day 2)."""
    from azure.core.exceptions import ResourceExistsError

    from app.azure_clients import users

    s = get_settings()
    if _cosmos_get(s.bootstrap_admin_username) is None:
        try:
            users().create_item({"id": s.bootstrap_admin_username, "role": "admin",
                                 "password_hash": hash_password(s.bootstrap_admin_password),
                                 "created_at": _now()})
        except ResourceExistsError:
            pass


# ---------------------------------------------------------------
# one interface for both backends
# ---------------------------------------------------------------
def get_user(username: str) -> dict | None:
    """Return {"id", "role", "password_hash", ...} or None."""
    if not username:
        return None
    s = get_settings()
    if s.azure:
        return _cosmos_get(username)
    stored = load_users().get(username)
    if stored is not None:
        return {"id": username, **stored}
    if username == s.bootstrap_admin_username:
        return {"id": username, "role": "admin", "password_hash": _bootstrap_hash(s.bootstrap_admin_password)}
    return None


def add_user(username: str, password: str, role: str) -> None:
    if not re.match(USERNAME_PATTERN, username):
        raise ValueError(f"username must match {USERNAME_PATTERN}")
    if len(password) < 8:
        raise ValueError("password must be at least 8 characters")
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    doc = {"role": role, "password_hash": hash_password(password), "created_at": _now()}
    if get_settings().azure:
        from azure.core.exceptions import ResourceExistsError

        from app.azure_clients import users

        try:
            users().create_item({"id": username, **doc})
        except ResourceExistsError:
            raise ValueError(f"user {username!r} already exists")
        return
    stored = load_users()
    if username in stored:
        raise ValueError(f"user {username!r} already exists")
    stored[username] = doc
    save_users(stored)


def remove_user(username: str) -> None:
    if get_settings().azure:
        from azure.core.exceptions import ResourceNotFoundError

        from app.azure_clients import users

        try:
            users().delete_item(item=username, partition_key=username)
        except ResourceNotFoundError:
            raise ValueError(f"user {username!r} not found")
        return
    stored = load_users()
    if stored.pop(username, None) is None:
        raise ValueError(f"user {username!r} not found")
    save_users(stored)


def list_users() -> list[dict]:
    """[{"username", "role", "created_at"}] sorted by username."""
    s = get_settings()
    if s.azure:
        from app.azure_clients import users

        rows = [{"username": u["id"], "role": u["role"], "created_at": u.get("created_at")}
                for u in users().read_all_items()]
    else:
        rows = [{"username": k, "role": v["role"], "created_at": v.get("created_at")}
                for k, v in load_users().items()]
        if s.bootstrap_admin_username not in load_users():
            rows.append({"username": s.bootstrap_admin_username, "role": "admin", "created_at": "(bootstrap, from env)"})
    return sorted(rows, key=lambda r: r["username"])


def main() -> int:
    ap = argparse.ArgumentParser(description="Manage API users (Cosmos DB with BACKEND=azure, users.json with BACKEND=local).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("username")
    a.add_argument("--role", choices=ROLES, default="viewer")
    a.add_argument("--password", help="omit to be prompted (keeps it out of shell history)")
    r = sub.add_parser("remove")
    r.add_argument("username")
    sub.add_parser("list")
    args = ap.parse_args()

    s = get_settings()
    where = (f"Cosmos DB {s.cosmos_database}/{s.cosmos_users_container}" if s.azure else str(s.users_file))
    try:
        if s.azure:
            ensure_bootstrap_admin()
        if args.cmd == "add":
            password = args.password or getpass.getpass(f"password for {args.username}: ")
            add_user(args.username, password, args.role)
            print(f"added {args.username} ({args.role}) to {where}")
        elif args.cmd == "remove":
            remove_user(args.username)
            print(f"removed {args.username} from {where}")
        else:
            print(f"users in {where}:")
            for u in list_users():
                print(f"  {u['username']:20} {u['role']:10} {u.get('created_at') or ''}")
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
