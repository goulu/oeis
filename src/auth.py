"""
Système d'authentification et de sessions pour le clone OEIS.
- Hachage PBKDF2-SHA256 salé (compatible avec markdown_generator.generate_random_password_hash)
- Sessions persistantes en SQLite (table `sessions`)
- Inscription et connexion par nom d'utilisateur ou email
"""

import datetime
import hashlib
import hmac
import secrets

SESSION_COOKIE_NAME = "oeis_session"
SESSION_TTL_DAYS = 30
PBKDF2_ITERATIONS = 100_000


def hash_password(password: str) -> str:
    """Retourne un hash PBKDF2-SHA256 salé au format pbkdf2:sha256:100000$<salt>$<hex>."""
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), PBKDF2_ITERATIONS)
    return f"pbkdf2:sha256:{PBKDF2_ITERATIONS}${salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Vérifie un mot de passe contre un hash PBKDF2-SHA256 en temps constant."""
    if not password or not stored_hash:
        return False
    parts = stored_hash.split("$")
    if len(parts) != 3:
        return False
    header, salt, expected_hex = parts
    header_parts = header.split(":")
    if len(header_parts) != 3 or header_parts[0] != "pbkdf2":
        return False
    algo = header_parts[1]
    try:
        iterations = int(header_parts[2])
    except ValueError:
        return False
    dk = hashlib.pbkdf2_hmac(algo, password.encode("utf-8"), salt.encode("utf-8"), iterations)
    return hmac.compare_digest(dk.hex(), expected_hex)


def create_session(conn, user_id: int) -> str:
    """Crée une session SQLite valide SESSION_TTL_DAYS jours et retourne le jeton."""
    token = secrets.token_urlsafe(32)
    expires_at = (
        datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=SESSION_TTL_DAYS)
    ).strftime("%Y-%m-%d %H:%M:%S")
    conn.execute(
        "INSERT INTO sessions (token, user_id, expires_at) VALUES (?, ?, ?)",
        (token, user_id, expires_at),
    )
    conn.commit()
    return token


def delete_session(conn, token: str | None) -> None:
    """Supprime une session en base."""
    if not token:
        return
    conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
    conn.commit()


def get_user_by_session(conn, token: str | None) -> dict | None:
    """Retourne le dictionnaire utilisateur associé à un jeton de session valide, ou None."""
    if not token:
        return None
    now_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    row = conn.execute(
        """
        SELECT u.id, u.username, u.email, u.role, COALESCE(u.bio_markdown, '') AS bio_markdown
        FROM sessions s
        JOIN users u ON s.user_id = u.id
        WHERE s.token = ? AND s.expires_at > ?
        """,
        (token, now_str),
    ).fetchone()
    if not row:
        return None
    return {
        "id": row[0],
        "username": row[1],
        "email": row[2],
        "role": row[3],
        "bio_markdown": row[4],
    }


def register_user(conn, username: str, email: str, password: str) -> tuple[dict | None, str | None]:
    """
    Enregistre un nouvel utilisateur.
    Retourne (user_dict, None) en cas de succès, ou (None, error_code) en cas d'erreur.
    """
    clean_user = (username or "").strip()
    clean_email = (email or "").strip().lower()

    if len(clean_user) < 2 or len(clean_user) > 80 or "/" in clean_user or "\\" in clean_user:
        return None, "invalid_username"
    if not clean_email or "@" not in clean_email or "." not in clean_email.split("@", 1)[-1]:
        return None, "invalid_email"
    if not password or len(password) < 6:
        return None, "weak_password"

    cur = conn.cursor()
    if cur.execute("SELECT 1 FROM users WHERE LOWER(username) = LOWER(?)", (clean_user,)).fetchone():
        return None, "username_taken"
    if cur.execute("SELECT 1 FROM users WHERE LOWER(email) = LOWER(?)", (clean_email,)).fetchone():
        return None, "email_taken"

    pw_hash = hash_password(password)
    cur.execute(
        """
        INSERT INTO users (username, email, password_hash, role, bio_markdown)
        VALUES (?, ?, ?, 'contributor', '')
        """,
        (clean_user, clean_email, pw_hash),
    )
    user_id = cur.lastrowid
    conn.commit()
    return {
        "id": user_id,
        "username": clean_user,
        "email": clean_email,
        "role": "contributor",
        "bio_markdown": "",
    }, None


def authenticate_user(conn, login_id: str, password: str) -> dict | None:
    """Authentifie un utilisateur par nom d'utilisateur ou adresse email."""
    ident = (login_id or "").strip()
    if not ident or not password:
        return None
    row = conn.execute(
        """
        SELECT id, username, email, password_hash, role, COALESCE(bio_markdown, '') AS bio_markdown
        FROM users
        WHERE LOWER(username) = LOWER(?) OR LOWER(email) = LOWER(?)
        LIMIT 1
        """,
        (ident, ident),
    ).fetchone()
    if not row:
        return None
    if not verify_password(password, row[3]):
        return None
    return {
        "id": row[0],
        "username": row[1],
        "email": row[2],
        "role": row[4],
        "bio_markdown": row[5],
    }
