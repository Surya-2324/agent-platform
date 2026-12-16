"""Try run_python by hand: monthly 1997 revenue, growth %, and a bar chart.
Needs Docker (sandbox image) and the database running."""

from agent_platform.config import get_settings
from agent_platform.sandbox.runner import Sandbox
from agent_platform.tools.python_tool import RunPython, RunPythonArgs
from agent_platform.tools.sql import Database

SQL = """SELECT to_char(o.order_date, 'YYYY-MM') AS month,
       SUM(od.unit_price * od.quantity * (1 - od.discount)) AS revenue
FROM orders o JOIN order_details od ON od.order_id = o.order_id
WHERE o.order_date >= '1997-01-01' AND o.order_date < '1998-01-01'
GROUP BY month ORDER BY month"""

CODE = """import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('/work/in/data.csv')
df['growth_%'] = df['revenue'].pct_change().mul(100).round(1)
print(df.round(2).to_string(index=False))

ax = df.plot(x='month', y='revenue', kind='bar', legend=False, title='Revenue by month, 1997')
ax.set_ylabel('Revenue')
plt.tight_layout()
plt.savefig('revenue_1997.png')
"""


def main() -> None:
    tool = RunPython(Database(get_settings().agent_database_url), Sandbox())
    result = tool.run(RunPythonArgs(code=CODE, sql=SQL))
    print("ok:", result.ok)
    print(result.content)


if __name__ == "__main__":
    main()
