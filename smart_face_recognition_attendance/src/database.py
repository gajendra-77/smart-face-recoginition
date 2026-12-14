import sqlite3
import json
from pathlib import Path
from datetime import datetime, date

DB_PATH = Path(__file__).resolve().parent.parent / "attendance.db"


def get_connection():
    return sqlite3.connect(DB_PATH)


def initialize_database():

    with get_connection() as connection:
        cursor = connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS people (
                employee_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                embedding TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                employee_id TEXT NOT NULL,
                attendance_date TEXT NOT NULL,
                attendance_time TEXT NOT NULL,
                UNIQUE(employee_id, attendance_date)
            )
        """)

        connection.commit()


def save_person(employee_id, name, embedding):

    embedding_json = json.dumps(embedding)
    created_at = datetime.now().isoformat(timespec="seconds")

    with get_connection() as connection:
        cursor = connection.cursor()

        cursor.execute(
            """
            INSERT INTO people
            (employee_id, name, embedding, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (employee_id, name, embedding_json, created_at)
        )

        connection.commit()


def get_all_people():

    with get_connection() as connection:
        cursor = connection.cursor()

        cursor.execute(
            "SELECT employee_id, name, embedding FROM people"
        )

        rows = cursor.fetchall()

    people = []

    for employee_id, name, embedding_json in rows:

        people.append({
            "employee_id": employee_id,
            "name": name,
            "embedding": json.loads(embedding_json)
        })

    return people


def add_attendance(employee_id):

    today = date.today().isoformat()
    current_time = datetime.now().strftime("%H:%M:%S")

    try:
        with get_connection() as connection:
            cursor = connection.cursor()

            cursor.execute(
                """
                INSERT INTO attendance
                (employee_id, attendance_date, attendance_time)
                VALUES (?, ?, ?)
                """,
                (employee_id, today, current_time)
            )

            connection.commit()

        return True

    except sqlite3.IntegrityError:
        return False


def get_attendance_records():

    with get_connection() as connection:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT attendance.employee_id,
                   people.name,
                   attendance.attendance_date,
                   attendance.attendance_time
            FROM attendance
            JOIN people
            ON attendance.employee_id = people.employee_id
            ORDER BY attendance.attendance_date DESC
        """)

        rows = cursor.fetchall()

    return [
        {
            "Employee ID": row[0],
            "Name": row[1],
            "Date": row[2],
            "Time": row[3]
        }
        for row in rows
    ]