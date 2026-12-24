"""Создать локальный .env для входа в API."""

import json
import os
import re
import secrets
from getpass import getpass
from pathlib import Path

from argon2 import PasswordHasher


def main() -> None:
    path = Path(__file__).with_name(".env")
    if path.exists():
        raise SystemExit("Файл .env уже существует. Настройки можно изменить в нём.")

    login = input("Логин [demo]: ").strip() or "demo"
    password = getpass("Пароль: ")
    if not re.fullmatch(r"[a-zA-Z0-9_.@-]{1,128}", login):
        raise SystemExit("Для логина используйте до 128 латинских букв, цифр или символов _.@-.")
    if not 1 <= len(password) <= 1024:
        raise SystemExit("Введите пароль от 1 до 1024 символов.")

    users = json.dumps({login: PasswordHasher().hash(password)})
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        raise SystemExit("Файл .env уже существует.") from None
    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
        file.write(
            f"JWT_SECRET={secrets.token_urlsafe(48)}\n"
            f"API_USERS='{users}'\n"
            f"POSTGRES_PASSWORD={secrets.token_urlsafe(32)}\n"
        )
    print("Настройки сохранены в .env.")


if __name__ == "__main__":
    main()
