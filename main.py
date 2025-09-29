import pandas as pd
import streamlit as st
from sqlalchemy import create_engine, inspect
from openai import OpenAI
import os
from dotenv import load_dotenv
import plotly.express as px
from streamlit import session_state

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENAI_API_KEY")
)

engine = create_engine(
    "mssql+pyodbc:///?odbc_connect="
    "DRIVER={ODBC Driver 17 for SQL Server};"
    "SERVER=192.168.7.60;"
    "Trusted_Connection=yes;"
    "Database=AMS_StagingDB_US"
)

if 'result_df' not in session_state:
    session_state.result_df = None
if 'sql_query' not in session_state:
    session_state.sql_query = ""
if 'question' not in session_state:
    session_state.question = ""


@st.cache_data
def get_database_schema():
    """Get only delta.Sales_ tables and their columns from the database"""
    inspector = inspect(engine)
    schema = {}
    for table_name in inspector.get_table_names(schema='delta'):
        full_table_name = f"delta.{table_name}"
        schema[full_table_name] = [
            col['name'] for col in inspector.get_columns(table_name, schema='delta')
            ]
    return schema

@st.cache_resource
def format_schema_for_prompt(schema):
    """Format schema info for prompt"""
    return "\n".join(
        f"{table} ({', '.join(columns)})"
        for table, columns in schema.items()
    )


from itertools import combinations


def find_tables_with_column(schema, column_name="SalesOrderID"):
    """Find all tables containing given column"""
    return [table for table, cols in schema.items() if column_name in cols]


def generate_relationships_for_common_column(tables, column_name="SalesOrderID"):
    """Generate join hints for all pairs of tables on common column"""
    relationships = {}
    for t1, t2 in combinations(tables, 2):
        join_condition = f"{t1}.{column_name} = {t2}.{column_name}"
        relationships[(t1, t2)] = join_condition
    return relationships


def format_relationships_for_prompt(relationships):
    """Format join hints nicely"""
    if not relationships:
        return "No join hints available."
    return "\n".join(
        f"{t1} JOIN {t2} ON {cond}"
        for (t1, t2), cond in relationships.items()
    )


def generate_dynamic_sql(question, schema):
    """Generate SQL query from LLM with dynamic join hints"""
    common_column = "SalesOrderID"
    tables_with_common = find_tables_with_column(schema, common_column)
    relationships = generate_relationships_for_common_column(tables_with_common, common_column)
    relationship_hint_str = format_relationships_for_prompt(relationships)

    prompt = f"""
Question: "{question}"

Available Tables (schema.table) and Columns:
{format_schema_for_prompt(schema)}

Relationship Hints (JOIN conditions between tables):
{relationship_hint_str}

SQL Query:
```sql
"""
    system_instructions = """
You are a SQL expert. Your job is to generate valid and efficient T-SQL queries for SQL Server based on user questions.

Instruction:
- Use only tables and columns provided above.
- Join only the necessary tables that contain the columns required to answer the question.
- Use the column "SalesOrderID" as the join key when joining multiple tables.
- Do NOT invent tables or columns that are not listed in the schema.
- Cancelled orders have a non-null CancelDate; use this to filter if cancellation is mentioned.
- Apply date filters explicitly when a time period (year, month, etc.) is requested.
- For aggregations such as totals or sums, use appropriate SQL aggregation functions like SUM().
- Do NOT limit rows unless explicitly requested in the question.
- NEVER change spelling of table names (e.g., "delta.SSales_SalesOrderlines" is invalid).
- Use full schema.table names everywhere (e.g., delta.Sales_SalesOrders).
- Use proper JOIN syntax (LEFT JOIN) as appropriate based on the question.
- Add appropriate WHERE clauses based on filters mentioned in the question.
- Do NOT use column aliases in GROUP BY clauses; use full expressions instead.
- Use TOP N or OFFSET ... FETCH for pagination; do NOT use LIMIT.
- Return only the final valid T-SQL SELECT query without explanations, comments, or extra text.
- TotalNetAmount exists only in delta.Sales_SalesOrders
- SalesOrderID may not exist in all tables; only use if listed
- Use schema information strictly; never assume a column exists

Definitions:
- "Gross Amount" refers to the column delta.Sales_SalesOrders.TotalGrossAmount
- **"Net Amount" refers to the column delta.Sales_SalesOrders.TotalNetAmount**
- "Volume" refers to the column delta.Sales_SalesOrderlines.Qty
Column Mappings:
- **Net sales amount → delta.Sales_SalesOrders.TotalNetAmount**
- Gross sales amount → delta.Sales_SalesOrders.TotalGrossAmount
- Tax amount → delta.Sales_SalesOrders.TotalVatAmt


Examples:

Q: Show the monthly amount of cancelled order for the year 2024 ?
SELECT 
    MONTH(delta.Sales_SalesOrders.OrderDate) AS Month,
    SUM(delta.Sales_SalesOrders.TotalNetAmount) AS TotalCancelledAmount
FROM 
    delta.Sales_SalesOrders
WHERE 
    YEAR(delta.Sales_SalesOrders.OrderDate) = 2024 
    AND delta.Sales_SalesOrders.CancelDate IS NOT NULL
GROUP BY 
    MONTH(delta.Sales_SalesOrders.OrderDate)
ORDER BY 
    Month;

Q: What is the total number of sales which has net amount above 13 in april 2024 ?
SELECT
    COUNT(delta.Sales_SalesOrders.SalesOrderID) AS TotalSales
FROM
    delta.Sales_SalesOrders
WHERE
    delta.Sales_SalesOrders.TotalNetAmount > 13
    AND YEAR(delta.Sales_SalesOrders.OrderDate) = 2024
    AND MONTH(delta.Sales_SalesOrders.OrderDate) = 4;

Q: Show the total shipping charges of the cancelled orders in year 2024 ?
SELECT
    MONTH(delta.Sales_SalesOrders.OrderDate) AS Month,
    SUM(ISNULL(delta.Sales_SalesOrders.ShippingCharges, 0)) AS TotalCancelledShippingAmount
WHERE
    YEAR(delta.Sales_SalesOrders.OrderDate) = 2024
    AND delta.Sales_SalesOrders.CancelDate IS NOT NULL
GROUP BY
    MONTH(delta.Sales_SalesOrders.OrderDate)
ORDER BY
    Month;

Q: Show total **gross** sales for Product ID 1166104 in year 2024
SELECT 
    SUM(delta.Sales_SalesOrders.TotalGrossAmount) AS TotalGrossSales
FROM 
    delta.Sales_SalesOrders
JOIN 
    delta.Sales_SalesOrderlines 
    ON delta.Sales_SalesOrders.SalesOrderID = delta.Sales_SalesOrderlines.SalesOrderID
WHERE 
    delta.Sales_SalesOrderlines.ProductID = 1166104
    AND YEAR(delta.Sales_SalesOrders.OrderDate) = 2024;


Q: Show total amount of sales for Product ID 1166104 in year 2024
SELECT 
    SUM(delta.Sales_SalesOrders.TotalNetAmount) AS TotalSalesAmount
FROM 
    delta.Sales_SalesOrders
JOIN 
    delta.Sales_SalesOrderlines 
    ON delta.Sales_SalesOrders.SalesOrderID = delta.Sales_SalesOrderlines.SalesOrderID
WHERE 
    delta.Sales_SalesOrderlines.ProductID = 1166104
    AND YEAR(delta.Sales_SalesOrders.OrderDate) = 2024;

Q: Latest order of the product id 1186677, its price and also its shipping address ?
SELECT
    delta.Sales_SalesOrders.SalesOrderID,
    delta.Sales_SalesOrderlines.ProductID,
    delta.Sales_SalesOrderlines.Price
    delta.Sales_SalesOrders.ShippingAddressID
FROM
    delta.Sales_SalesOrders
JOIN
    delta.Sales_SalesOrderlines
    ON delta.Sales_SalesOrders.SalesOrderID = delta.Sales_SalesOrderlines.SalesOrderID
WHERE
    delta.Sales_SalesOrderlines.ProductID = 1186677
    AND delta.Sales_SalesOrders.SalesOrderID = (
        SELECT TOP 1
            delta.Sales_SalesOrders.SalesOrderID
        FROM
            delta.Sales_SalesOrders
        WHERE
            delta.Sales_SalesOrderlines.ProductID = 1186677
        ORDER BY
            delta.Sales_SalesOrders.OrderDate DESC
    )

"""

    try:
        response = client.chat.completions.create(
            model="deepseek/deepseek-r1-0528:free",
            messages=[
                {"role": "system", "content": system_instructions},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
        )
        return extract_sql_from_response(response)
    except Exception as e:
        st.error(f"Error generating SQL: {str(e)}")
        return None


def extract_sql_from_response(response):
    """Extract SQL code from the LLM response"""
    if not response.choices:
        return None

    content = response.choices[0].message.content
    if "```sql" in content:
        sql = content.split("```sql")[1].split("```")[0].strip()
    elif "```" in content:
        sql = content.split("```")[1].split("```")[0].strip()
    else:
        sql = content.strip()

    if not sql.lower().startswith(('select', 'with')):
        st.error("Generated query is not a SELECT statement")
        return None
    return sql


def execute_sql(sql):
    """Run SQL and return dataframe"""
    try:
        return pd.read_sql(sql, engine)
    except Exception as e:
        st.error(f"Query execution failed: {str(e)}")
        return None


st.set_page_config("Dynamic SQL Query", layout="wide")
st.title("Sales BoT")

schema = get_database_schema()

with st.form("query_form"):
    col1, col2 = st.columns([3, 1])

    with col1:
        question = st.text_input(
            "Ask about sales data:", placeholder="e.g., Show monthly sales trends"
        )

    submitted = st.form_submit_button("Search")

if submitted and question:
    with st.spinner("Analyzing your question..."):
        sql = generate_dynamic_sql(question, schema)

    if sql:
        st.subheader("Generated SQL")
        st.code(sql, language="sql")

        with st.spinner("Executing query..."):
            df = pd.DataFrame(execute_sql(sql))

        if df is not None:
            st.success(f"Retrieved {len(df)} rows")
            st.dataframe(df)
