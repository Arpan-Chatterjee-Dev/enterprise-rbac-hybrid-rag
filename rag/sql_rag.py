import logging
import re
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_classic.chains.sql_database.query import create_sql_query_chain
from langchain_community.utilities import SQLDatabase
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.pool import StaticPool

load_dotenv()
logger = logging.getLogger("counselbot.sql_rag")

DB_PATH = Path(__file__).resolve().parent.parent / "veridian_legal_dataset" / "veridian_legal.db"
ALL_TABLES = ["contracts_register", "litigation_cases"]

# SQL generation is a simple task; at the default reasoning effort this model often returns empty content.
sql_llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0, max_retries=2, reasoning_effort="low")
answer_llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0, max_retries=2)

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a legal assistant internal to veridian legal company.
    Answer the user's question using only the provided database results.

    RULES:
    - Write in natural conversational paragraphs.
    - Do not display raw SQL results.
    - Preserve numerical values, dates and names accurately.
    - Monetary values in the database are in Rs lakh (1 crore = 100 lakh); state the unit.
    - Never invent missing information.
    - If results are empty, state that no matching record was found.

    Answer directly without unnecessary repetition."""),
    ("user", "User query: {user_query}\nGenerated sql: {sql}\nSql result: {result}\nAnswer:"),
])


def clean_sql(raw: str) -> str:
    """Strip markdown fences and any preamble, leaving only the SQL statement."""
    raw = re.sub(r"``(?:sql)?", "", raw).strip("").strip()
    if "SQLQuery:" in raw:
        raw = raw.split("SQLQuery:")[-1].strip()
    return raw


def create_scoped_db(allowed_matters: list[str], tables: list[str]):
    """Copies only the rows the matters allow into a throwaway in-memory DB, so generated SQL never
    touches the raw tables. ["*"] means all matters; an empty list leaves only NONE rows."""
    if "*" in allowed_matters:
        matter_condition = "1=1"
        params = {}
    elif allowed_matters:
        placeholders = ", ".join(f":matter_{i}" for i in range(len(allowed_matters)))
        matter_condition = f"matter_id = 'NONE' OR matter_id IN ({placeholders})"
        params = {f"matter_{i}": matter for i, matter in enumerate(allowed_matters)}
    else:
        matter_condition = "matter_id = 'NONE'"
        params = {}

    source_engine = create_engine(
        URL.create("sqlite", database=f"file:{DB_PATH.resolve().as_posix()}?mode=ro", query={"uri": "true"})
    )
    scoped_engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    try:
        for table in tables:
            query = text(f"SELECT * FROM {table} WHERE {matter_condition}")
            with source_engine.connect() as conn:
                df = pd.read_sql_query(query, conn, params=params)
            df.to_sql(table, scoped_engine, if_exists="replace", index=False)
    finally:
        source_engine.dispose()

    return SQLDatabase(engine=scoped_engine, include_tables=tables), scoped_engine


def sql_rag_chain(question: str, allowed_matters: list[str], tables: list[str] | None = None) -> str:
    """Answers an analytical question over matter-scoped copies of the database tables.

    allowed_matters is built server-side from the token. tables defaults to every table; callers pass the
    subset the user's role may query (e.g. corporate_counsel: contracts_register only).
    Raises ValueError if the generated SQL is not a single SELECT.
    """
    UNIT_HINT = (
    "Monetary columns are stored in Rs lakh (1 crore = 100 lakh). "
    "Convert any amount in the question to lakh before comparing, e.g. Rs 2 crore = 200."
)
    tables = tables or ALL_TABLES
    db, scoped_engine = create_scoped_db(allowed_matters, tables)
    try:
        query_chain = create_sql_query_chain(llm=sql_llm, db=db)
        raw_sql = query_chain.invoke({"question": question + "\n\n" + UNIT_HINT}, table_names_to_use=tables)
        sql = clean_sql(raw_sql)
        if not sql.upper().startswith("SELECT"):
            logger.warning("Rejected non-SELECT output: %r", raw_sql)
            raise ValueError("Only SELECT queries are allowed")
        if ";" in sql.rstrip(";"):
            raise ValueError("Multiple SQL statements are not allowed")
        result = db.run(sql)
    finally:
        scoped_engine.dispose()

    return (ANSWER_PROMPT | answer_llm | StrOutputParser()).invoke(
        {"user_query": question, "sql": sql, "result": result}
    )