#!/usr/bin/env python3
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = ROOT / "data" / "tables" / "tables_clean"
DB_PATH = ROOT / "data" / "db" / "hybridqa.sqlite"

EXPECTED_TABLES = 10993


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def cell_to_text(cell):
    if isinstance(cell, dict):
        return str(cell.get("value", "")).strip()
    return str(cell).strip()


def create_schema(conn):
    cur = conn.cursor()

    cur.execute("DROP TABLE IF EXISTS hybridqa_tables")
    cur.execute("DROP TABLE IF EXISTS hybridqa_rows")
    cur.execute("DROP TABLE IF EXISTS hybridqa_cells")

    cur.execute("""
        CREATE TABLE hybridqa_tables (
            table_id TEXT PRIMARY KEY,
            source TEXT,
            source_table_id TEXT,
            domain TEXT,
            title TEXT,
            description TEXT,
            columns_json TEXT,
            numeric_columns_json TEXT,
            categorical_columns_json TEXT,
            entities_json TEXT,
            num_columns INTEGER,
            num_rows INTEGER,
            search_text TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE hybridqa_rows (
            table_id TEXT,
            row_index INTEGER,
            row_json TEXT,
            row_text TEXT,
            PRIMARY KEY (table_id, row_index)
        )
    """)

    cur.execute("""
        CREATE TABLE hybridqa_cells (
            table_id TEXT,
            row_index INTEGER,
            column_index INTEGER,
            column_name TEXT,
            value TEXT
        )
    """)

    conn.commit()


def insert_table(conn, table_data):
    cur = conn.cursor()

    table_id = table_data.get("table_id", "")
    source = table_data.get("source", "")
    source_table_id = table_data.get("source_table_id", "")
    domain = table_data.get("domain", "")
    title = table_data.get("title", "")
    description = table_data.get("description", "")

    columns = table_data.get("columns", [])
    flat_cells = table_data.get("rows", [])

    if not table_id:
        raise ValueError("Missing table_id")

    num_columns = len(columns)
    num_rows = len(flat_cells) // num_columns if num_columns else 0

    row_records = []
    cell_records = []
    sample_rows = []

    for row_index in range(num_rows):
        row_obj = {}
        row_parts = []

        for col_index, col_name in enumerate(columns):
            flat_index = row_index * num_columns + col_index
            value = cell_to_text(flat_cells[flat_index])

            row_obj[col_name] = value
            row_parts.append(f"{col_name}: {value}")

            cell_records.append(
                (table_id, row_index, col_index, col_name, value)
            )

        row_text = " | ".join(row_parts)

        if row_index < 10:
            sample_rows.append(row_text)

        row_records.append(
            (table_id, row_index, json.dumps(row_obj, ensure_ascii=False), row_text)
        )

    search_text = "\n".join([
        title,
        description,
        " | ".join(columns),
        "\n".join(sample_rows)
    ])

    cur.execute(
        """
        INSERT INTO hybridqa_tables (
            table_id,
            source,
            source_table_id,
            domain,
            title,
            description,
            columns_json,
            numeric_columns_json,
            categorical_columns_json,
            entities_json,
            num_columns,
            num_rows,
            search_text
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            table_id,
            source,
            source_table_id,
            domain,
            title,
            description,
            json.dumps(columns, ensure_ascii=False),
            json.dumps(table_data.get("numeric_columns", []), ensure_ascii=False),
            json.dumps(table_data.get("categorical_columns", []), ensure_ascii=False),
            json.dumps(table_data.get("entities", []), ensure_ascii=False),
            num_columns,
            num_rows,
            search_text,
        ),
    )

    cur.executemany(
        """
        INSERT INTO hybridqa_rows (
            table_id,
            row_index,
            row_json,
            row_text
        )
        VALUES (?, ?, ?, ?)
        """,
        row_records,
    )

    cur.executemany(
        """
        INSERT INTO hybridqa_cells (
            table_id,
            row_index,
            column_index,
            column_name,
            value
        )
        VALUES (?, ?, ?, ?, ?)
        """,
        cell_records,
    )


def create_indexes(conn):
    cur = conn.cursor()
    print("Creating indexes...")

    cur.execute("CREATE INDEX IF NOT EXISTS idx_tables_title ON hybridqa_tables(title)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_tables_domain ON hybridqa_tables(domain)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_rows_table ON hybridqa_rows(table_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_cells_table ON hybridqa_cells(table_id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_cells_column ON hybridqa_cells(column_name)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_cells_value ON hybridqa_cells(value)")

    conn.commit()


def main():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    table_files = sorted(TABLE_DIR.glob("T*.json"))
    print(f"Found {len(table_files)} table files.")

    if len(table_files) != EXPECTED_TABLES:
        raise ValueError(f"Expected {EXPECTED_TABLES} tables, found {len(table_files)}")

    if DB_PATH.exists():
        print(f"Removing old database: {DB_PATH}")
        DB_PATH.unlink()

    print(f"Creating database: {DB_PATH}")

    conn = sqlite3.connect(DB_PATH)

    try:
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("PRAGMA synchronous=OFF")
        conn.execute("PRAGMA temp_store=MEMORY")

        create_schema(conn)

        for i, table_file in enumerate(table_files, start=1):
            table_data = load_json(table_file)
            insert_table(conn, table_data)

            if i % 500 == 0:
                conn.commit()
                print(f"Loaded {i}/{len(table_files)} tables...")

        conn.commit()
        create_indexes(conn)

        cur = conn.cursor()
        table_count = cur.execute("SELECT COUNT(*) FROM hybridqa_tables").fetchone()[0]
        row_count = cur.execute("SELECT COUNT(*) FROM hybridqa_rows").fetchone()[0]
        cell_count = cur.execute("SELECT COUNT(*) FROM hybridqa_cells").fetchone()[0]

        print("\nSUCCESS: Database created.")
        print(f"Database path: {DB_PATH}")
        print(f"Tables loaded: {table_count}")
        print(f"Rows loaded: {row_count}")
        print(f"Cells loaded: {cell_count}")

    finally:
        conn.close()


if __name__ == "__main__":
    main()
