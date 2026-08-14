"""Managed station accounts, sessions, role checks, and audit records."""
import argparse
from getpass import getpass
from hashlib import scrypt, sha256
from hmac import compare_digest
import os
import re
from secrets import token_bytes, token_urlsafe
import sqlite3
from threading import BoundedSemaphore
import time
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

Role = Literal["operator", "reviewer", "admin"]
ROLES = ("operator", "reviewer", "admin")
COOKIE = "linesight_session"
SESSION_SECONDS = 8 * 60 * 60
LOGIN_WINDOW = 60
LOGIN_ATTEMPTS = 5
HASH_SLOTS = BoundedSemaphore(1)
router = APIRouter(prefix="/api")


class Login(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


def password_hash(password, salt):
    return scrypt(password.encode(), salt=salt, n=2**17, r=8, p=1, maxmem=192 * 1024**2, dklen=32).hex()


def put_account(store, username, role, password, reset=False):
    username = username.strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,63}", username) or role not in ROLES:
        raise ValueError("Invalid username or role.")
    if not 15 <= len(password) <= 256:
        raise ValueError("Use a password of 15 to 256 characters.")
    salt = token_bytes(16)
    verifier = password_hash(password, salt)
    with store.connect() as db:
        if reset:
            updated = db.execute("UPDATE station_users SET role=?,salt=?,verifier=? WHERE username=?",
                                 (role, salt.hex(), verifier, username))
            if updated.rowcount != 1:
                raise ValueError("Account does not exist.")
            db.execute("DELETE FROM station_sessions WHERE username=?", (username,))
        else:
            db.execute("INSERT INTO station_users VALUES (?,?,?,?)", (username, role, salt.hex(), verifier))
        audit(db, {"username": "station-console"}, "account.updated" if reset else "account.created", username)
    return username


def managed(store):
    with store.connect() as db:
        return os.getenv("LINESIGHT_AUTH") == "1" or db.execute("SELECT 1 FROM station_users LIMIT 1").fetchone() is not None


def audit(db, actor, action, target):
    if actor is not None:
        db.execute("INSERT INTO audit_events(actor,action,target) VALUES (?,?,?)", (actor["username"], action, target))


def token_hash(token):
    return sha256(token.encode()).hexdigest()


def session_user(request):
    token = request.cookies.get(COOKIE)
    if not token or len(token) > 128:
        return None
    with request.app.state.store.connect() as db:
        user = db.execute("""
            SELECT u.username,u.role FROM station_users u JOIN station_sessions s ON u.username=s.username
            WHERE s.token_hash=? AND s.expires>?
        """, (token_hash(token), int(time.time()))).fetchone()
    return dict(user) if user else None


def require_intent(request):
    if request.headers.get("X-LineSight-Intent") != "1":
        raise HTTPException(403, "Missing station request header.")


def require_account(request: Request):
    if not request.app.state.auth_required:
        return None
    user = session_user(request)
    if user is None:
        raise HTTPException(401, "Sign in to use the station.")
    if request.method not in {"GET", "HEAD", "OPTIONS"}:
        require_intent(request)
    request.state.station_user = user
    return user


def require_role(request, role: Role):
    user = getattr(request.state, "station_user", None) or require_account(request)
    if user is not None and user["role"] not in {role, "admin"}:
        raise HTTPException(403, f"This action requires the {role} role.")
    return user


@router.get("/session")
def session(request: Request):
    required = request.app.state.auth_required
    return {"required": required, "user": session_user(request) if required else None}


@router.post("/session")
def login(data: Login, request: Request, response: Response):
    require_intent(request)
    if not request.app.state.auth_required:
        raise HTTPException(409, "This station is in demo mode.")
    store = request.app.state.store
    username = data.username.strip().lower()
    client = request.client.host if request.client else "local"
    now = int(time.time())
    if not HASH_SLOTS.acquire(blocking=False):
        raise HTTPException(429, "A sign-in is already being checked. Retry shortly.")
    try:
        with store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM login_limits WHERE started <= ?", (now - LOGIN_WINDOW,))
            attempts = db.execute("SELECT attempts FROM login_limits WHERE client=?", (client,)).fetchone()
            if attempts and attempts["attempts"] >= LOGIN_ATTEMPTS:
                raise HTTPException(429, "Too many sign-in attempts. Retry in one minute.")
            db.execute("""INSERT INTO login_limits VALUES (?,?,1) ON CONFLICT(client)
                        DO UPDATE SET attempts=attempts+1""", (client, now))
            user = db.execute("SELECT * FROM station_users WHERE username=?", (username,)).fetchone()
        verifier = password_hash(data.password, bytes.fromhex(user["salt"]) if user else bytes(16))
        if not compare_digest(verifier, user["verifier"] if user else "0" * 64) or not user:
            raise HTTPException(401, "Incorrect username or password.")
        token = token_urlsafe(32)
        with store.connect() as db:
            db.execute("DELETE FROM login_limits WHERE client=?", (client,))
            db.execute("DELETE FROM station_sessions WHERE expires <= ?", (now,))
            previous = request.cookies.get(COOKIE)
            if previous:
                db.execute("DELETE FROM station_sessions WHERE token_hash=?", (token_hash(previous),))
            inserted = db.execute("""INSERT INTO station_sessions SELECT ?,username,? FROM station_users
                                  WHERE username=? AND verifier=?""", (token_hash(token), now + SESSION_SECONDS,
                                                                      username, user["verifier"]))
            if inserted.rowcount != 1:
                raise HTTPException(401, "Account changed. Sign in again.")
    finally:
        HASH_SLOTS.release()
    response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, httponly=True, samesite="strict",
                        secure=request.url.scheme == "https")
    return {"username": username, "role": user["role"]}


@router.delete("/session", status_code=204)
def logout(request: Request, response: Response):
    require_intent(request)
    token = request.cookies.get(COOKIE)
    if token:
        with request.app.state.store.connect() as db:
            db.execute("DELETE FROM station_sessions WHERE token_hash=?", (token_hash(token),))
    response.delete_cookie(COOKIE, httponly=True, samesite="strict", secure=request.url.scheme == "https")


@router.get("/audit")
def audit_log(request: Request):
    if require_role(request, "admin") is None:
        raise HTTPException(403, "Audit access requires a managed administrator account.")
    with request.app.state.store.connect() as db:
        return [dict(row) for row in db.execute("SELECT * FROM audit_events ORDER BY id DESC LIMIT 200")]


def main():
    from station.storage import create_store

    # The CLI runs as __main__, so storage imports the normal module instance.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("username")
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("--reset", action="store_true", help="Replace the password and role of an existing account")
    args = parser.parse_args()
    password = getpass("Password: ")
    if password != getpass("Confirm password: "):
        parser.exit(1, "Passwords differ.\n")
    try:
        username = put_account(create_store(), args.username, args.role, password, args.reset)
    except sqlite3.IntegrityError:
        parser.exit(1, "Account already exists. Use --reset to update it.\n")
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    print(f"Saved {args.role} account {username}.")


if __name__ == "__main__":
    main()
