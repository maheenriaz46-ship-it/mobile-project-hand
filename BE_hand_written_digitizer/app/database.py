import os

from dotenv import load_dotenv
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import declarative_base
from sqlalchemy.orm import sessionmaker

load_dotenv()

db_user = os.getenv("DB_USER")
db_password = os.getenv("DB_PASSWORD")
db_host = os.getenv("DB_HOST")
db_port = os.getenv("DB_PORT")
db_name = os.getenv("DB_NAME")

if all((db_user, db_password, db_host, db_port, db_name)):
    DATABASE_URL = (
        f"mysql+pymysql://"
        f"{db_user}:{db_password}@"
        f"{db_host}:{db_port}/{db_name}"
    )
    engine = create_engine(DATABASE_URL)
else:
    sqlite_path = os.getenv("SQLITE_PATH") or os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "digitizer.db")
    )
    DATABASE_URL = f"sqlite:///{sqlite_path}"
    engine = create_engine(
        DATABASE_URL,
        connect_args={"check_same_thread": False},
    )

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

Base = declarative_base()


def ensure_history_summary_column() -> None:
    """Apply the small idempotent schema migration used by this project."""
    inspector = inspect(engine)
    if "history" not in inspector.get_table_names():
        return
    columns = {column["name"] for column in inspector.get_columns("history")}
    if "summary" in columns:
        return
    with engine.begin() as connection:
        if engine.dialect.name == "sqlite":
            connection.execute(text("ALTER TABLE history ADD COLUMN summary TEXT"))
        else:
            connection.execute(text("ALTER TABLE history ADD COLUMN summary LONGTEXT NULL"))
