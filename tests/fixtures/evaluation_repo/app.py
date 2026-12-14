from auth import authenticate
from database import connect


def login(username: str, password: str) -> bool:
    connect("application.db")
    return authenticate(username, password)
