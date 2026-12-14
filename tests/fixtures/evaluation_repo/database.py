import sqlite3


def connect(database_path: str):
    return sqlite3.connect(database_path)
