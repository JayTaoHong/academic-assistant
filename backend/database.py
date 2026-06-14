from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker, declarative_base

from config.settings import settings

engine = create_engine(
    settings.DATABASE_URL, connect_args={"check_same_thread": False}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def ensure_runtime_schema():
    """轻量补齐 SQLite 旧表字段；正式生产环境建议换 Alembic 迁移。"""
    inspector = inspect(engine)
    if "literatures" not in inspector.get_table_names():
        return

    existing_columns = {
        column["name"] for column in inspector.get_columns("literatures")
    }
    required_columns = {
        "year": "VARCHAR(20)",
        "venue": "VARCHAR(100)",
        "tags": "VARCHAR(500) DEFAULT ''",
        "category": "VARCHAR(100)",
        "notes": "TEXT",
        "parse_status": "VARCHAR(30) DEFAULT 'completed'",
        "parse_error": "TEXT",
        "chunk_count": "INTEGER DEFAULT 0",
        "parse_task_id": "VARCHAR(100)",
        "duplicate_of_id": "INTEGER",
    }
    missing = [
        (name, ddl) for name, ddl in required_columns.items()
        if name not in existing_columns
    ]
    if not missing:
        return

    with engine.begin() as conn:
        for name, ddl in missing:
            conn.execute(text(f"ALTER TABLE literatures ADD COLUMN {name} {ddl}"))


# 数据库依赖
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
