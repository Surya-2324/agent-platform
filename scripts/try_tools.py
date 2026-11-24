import json

from agent_platform.tools.sql import build_sql_registry

registry = build_sql_registry()

print("=== What the model receives for run_sql ===")
run_sql_schema = next(s for s in registry.schemas() if s["function"]["name"] == "run_sql")
print(json.dumps(run_sql_schema, indent=2))
cases = [
    ("list_tables", "{}"),
    ("describe_table", '{"table": "orders"}'),
    ("run_sql", '{"query": "SELECT count(*) AS customers FROM customers"}'),
    ("run_sql", '{"query": "SELECT product_name, unit_price FROM products"}'),
    ("run_sql", '{"query": "DELETE FROM orders"}'),
    ("run_sql", '{"query": "SELECT nme FROM products"}'),
    ("describe_table", '{"tabel": "orders"}'),
    ("run_sql", '{"query": "SELECT 1"'),
    ("drop_database", "{}"),
]
for name, args in cases:
    result = registry.execute(name, args)
    status = "OK" if result.ok else "ERROR"
    print(f"\n=== {name} {args}\n[{status}] {result.content[:400]}")
