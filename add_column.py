import sqlite3

# Database path
db_path = r"D:\python code\my Multi disease prediction system\instance\site.db"  # apna actual db file path

# Columns to add
columns = {
    "dob": "DATE",
    "gender": "TEXT",
    "height": "FLOAT",
    "weight": "FLOAT",
    "blood_group": "TEXT",
    "known_conditions": "TEXT",
    "allergies": "TEXT",
    "notifications": "TEXT DEFAULT 'email'"
}

conn = sqlite3.connect(db_path)
cursor = conn.cursor()

for col, col_type in columns.items():
    try:
        cursor.execute(f"ALTER TABLE user ADD COLUMN {col} {col_type}")
        print(f"Column '{col}' added successfully!")
    except sqlite3.OperationalError as e:
        print(f"Skipping '{col}':", e)

conn.commit()
conn.close()
