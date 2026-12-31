# Self-Correcting Text-to-SQL Agent

An agent that turns English questions into SQL, runs the query and repairs it using the database error message.

**Result:** execution accuracy rose from **69.5% to 78.5%** on 200 Spider questions.

## Problem statement
Much useful data sits in databases, but many people cannot write SQL. Language models can write it, yet may use wrong column names, invalid syntax or wrong logic.

**Task:** given a question and a database schema, produce a SQL query that returns the correct result.

**Goals:** measure how much a richer schema prompt helps, and how much error-based self-correction adds.

## Dataset
Spider (Yu et al., 2018) pairs English questions with SQL over many databases. Its development set has 1,034 questions; this project uses a random 200, covering 18 databases. The databases come from [HAL-9001/spider-databases](https://huggingface.co/datasets/HAL-9001/spider-databases) (CC BY-SA 4.0).

## Tools
Python, SQL, SQLite, Hugging Face Transformers, Qwen2.5-Coder-7B-Instruct (4-bit), pandas, Google Colab T4 GPU. The model was not fine-tuned.

## Workflow
```mermaid
flowchart TD
    A[Question] --> B[Read database schema]
    B --> C[Build prompt]
    C --> D[Model writes SQL]
    D --> E[Run on read-only database]
    E --> F{Error and retries left?}
    F -- Yes --> G[Send error to model]
    G --> D
    F -- No --> H[Return query and result]
    H --> I[Compare with gold result]
```

## Code explained
The blocks below follow `Text_to_SQL_Agent.ipynb`, sections 1 to 12.

### 1. Install libraries
`transformers` loads the model, `accelerate` places it on the GPU, `bitsandbytes` compresses it to 4-bit, `huggingface_hub` downloads files and `pandas` handles result tables. `%pip` is a notebook command.

```python
%pip install -q -U transformers accelerate bitsandbytes huggingface_hub pandas
```

### 2. Imports and settings
`MODEL` names the language model. `N_QUESTIONS` sets how many dev questions to test. `MAX_RETRIES` limits how often a failed query is sent back for repair.

```python
import json, re, sqlite3, time, random, zipfile
from collections import Counter
import pandas as pd, torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
N_QUESTIONS = 200      # set to None to run all dev questions
MAX_RETRIES = 2
```

### 3. Download the data
Downloads one fixed revision of the Spider archive and unzips it. `random.seed(42)` makes the same 200 questions get picked every run. Each example has a database ID, a question and a reference (gold) query.

```python
path = hf_hub_download("HAL-9001/spider-databases", "spider_data.zip", repo_type="dataset",
                       revision="4a01bbac6520cd35b216db9e1724e5e1ada60aa4")
with zipfile.ZipFile(path) as z:
    z.extractall(".")

dev = json.load(open("spider_data/dev.json"))
random.seed(42)
sample = random.sample(dev, N_QUESTIONS) if N_QUESTIONS else dev
print(len(dev), "dev questions,", len(sample), "used here")
print(sample[0]["db_id"], "|", sample[0]["question"], "|", sample[0]["query"])
```

### 4. Read the schema
`connect` opens a database in read-only mode and ignores badly encoded characters. `tables` lists the user tables. `simple_schema` returns only table and column names. `full_schema` returns the CREATE TABLE statements, which show types and declared keys, plus up to 3 sample rows with each value cut to 40 characters.

```python
def connect(db_id):
    con = sqlite3.connect(f"file:spider_data/database/{db_id}/{db_id}.sqlite?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", errors="ignore")
    return con

def tables(con):
    return con.execute("SELECT name, sql FROM sqlite_master WHERE type='table' "
                       "AND name NOT LIKE 'sqlite_%'").fetchall()

def simple_schema(db_id):
    con = connect(db_id)
    out = []
    for name, _ in tables(con):
        cols = [c[1] for c in con.execute(f'PRAGMA table_info("{name}")')]
        out.append(f"{name}({', '.join(cols)})")
    con.close()
    return "\n".join(out)

def full_schema(db_id):
    con = connect(db_id)
    out = []
    for name, create_sql in tables(con):
        rows = con.execute(f'SELECT * FROM "{name}" LIMIT 3').fetchall()
        rows = [tuple(str(v)[:40] for v in r) for r in rows]
        out.append(f"{create_sql};\n-- sample rows: {rows}")
    con.close()
    return "\n\n".join(out)

print(simple_schema(sample[0]["db_id"]))
```

### 5. Run SQL safely
`run_sql` accepts only queries starting with SELECT or WITH, stops queries running longer than 10 seconds, reads at most 10,000 rows and returns either rows or an error message. `same_result` compares row order only when the gold query uses ORDER BY; otherwise it compares rows and their counts.

```python
def run_sql(db_id, sql, seconds=10):
    if not sql.lstrip().lower().startswith(("select", "with")):
        return None, "Only SELECT queries are allowed"
    con = connect(db_id)
    start = time.time()
    con.set_progress_handler(lambda: int(time.time() - start > seconds), 10000)
    try:
        return con.execute(sql).fetchmany(10000), None
    except Exception as e:
        return None, str(e)
    finally:
        con.close()

def same_result(pred, gold, gold_sql):
    if pred is None or gold is None:
        return False
    if "order by" in gold_sql.lower():
        return pred == gold
    return Counter(pred) == Counter(gold)
```

### 6. Load the model
Loads the tokenizer and the model. 4-bit quantization stores weights in less memory so the 7B model fits on a T4 GPU.

```python
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, device_map="auto",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True,
                                           bnb_4bit_compute_dtype=torch.float16))
```

### 7. Generate SQL
`SYSTEM` is the standing instruction. `extract_sql` pulls the query out of the code block and removes the final semicolon. `generate` formats the chat, produces up to 256 new tokens without random sampling and decodes only the new text.

```python
SYSTEM = ("You are an expert SQLite developer. Reply with one SQLite SELECT query only, "
          "inside a ```sql code block. Return only the columns the question asks for.")

def extract_sql(text):
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    return (m.group(1) if m else text).strip().rstrip(";")

def generate(messages):
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                           return_tensors="pt", return_dict=True).to(model.device)
    out = model.generate(**inputs, max_new_tokens=256, do_sample=False,
                         pad_token_id=tokenizer.eos_token_id)
    return extract_sql(tokenizer.decode(out[0, inputs["input_ids"].shape[1]:],
                                        skip_special_tokens=True))
```

### 8. The agent
The core loop: build the prompt, generate SQL and execute it. If there is an error and retries remain, the query and error are added to the conversation and the model tries again. It returns the query, rows, error and number of retries used.

```python
def agent(db_id, question, schema_fn=full_schema, retries=MAX_RETRIES):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Schema:\n{schema_fn(db_id)}\n\nQuestion: {question}"}]
    for attempt in range(retries + 1):
        sql = generate(messages)
        rows, error = run_sql(db_id, sql)
        if error is None or attempt == retries:
            break
        messages += [{"role": "assistant", "content": f"```sql\n{sql}\n```"},
                     {"role": "user", "content": f"That query failed with: {error}\nFix it."}]
    return sql, rows, error, attempt

q = sample[0]
print(agent(q["db_id"], q["question"]))
```

### 9. Evaluate three versions
For every question the gold query and the predicted query are both run and compared. Three setups use the same questions, so differences come from the setup. Each produces a CSV file.

```python
def evaluate(name, schema_fn, retries):
    records = []
    for i, ex in enumerate(sample, 1):
        gold, _ = run_sql(ex["db_id"], ex["query"])
        sql, rows, error, used = agent(ex["db_id"], ex["question"], schema_fn, retries)
        records.append({"db_id": ex["db_id"], "question": ex["question"], "gold_sql": ex["query"],
                        "pred_sql": sql, "error": error, "retries_used": used,
                        "correct": same_result(rows, gold, ex["query"])})
        if i % 25 == 0:
            print(name, i, "/", len(sample))
    df = pd.DataFrame(records)
    df.to_csv(f"{name}.csv", index=False)
    return df

runs = {
    "simple_schema": evaluate("simple_schema", simple_schema, 0),
    "full_schema": evaluate("full_schema", full_schema, 0),
    "self_correcting": evaluate("self_correcting", full_schema, MAX_RETRIES),
}
```

### 10. Summarize results
Calculates execution accuracy and the share of queries that failed to run, then saves `results.csv`.

```python
results = pd.DataFrame([
    {"version": name, "questions": len(df),
     "execution_accuracy_%": round(df.correct.mean() * 100, 2),
     "failed_queries_%": round(df.error.notna().mean() * 100, 2)}
    for name, df in runs.items()])
results.to_csv("results.csv", index=False)
display(results)
```

### 11. Error analysis
Counts answers fixed by a retry, queries still failing and queries that run but give wrong results, then prints ten wrong cases.

```python
df = runs["self_correcting"]
fixed = df[(df.retries_used > 0) & df.correct]
print("Correct after a retry:", len(fixed))
print("Still failing to run:", df.error.notna().sum())
print("Runs but wrong answer:", (df.error.isna() & ~df.correct).sum())
for _, r in df[~df.correct].head(10).iterrows():
    print("\nQ:", r.question, "\nGold:", r.gold_sql, "\nPred:", r.pred_sql)
```

### 12. Save to Google Drive
Mounts Drive and copies the four CSV files to `MyDrive/text_to_sql`, so they survive the Colab session.

```python
import os, shutil
from google.colab import drive

drive.mount("/content/drive")
dest = "/content/drive/MyDrive/text_to_sql"
os.makedirs(dest, exist_ok=True)
for f in ["results.csv", "simple_schema.csv", "full_schema.csv", "self_correcting.csv"]:
    shutil.copy(f, dest)
print(os.listdir(dest))
```

## Results
| Version | Correct | Execution accuracy | Failed queries |
|---|---|---|---|
| Names-only schema | 139/200 | 69.5% | 19 (9.5%) |
| Full schema | 151/200 | 75.5% | 9 (4.5%) |
| Full schema + self-correction | 157/200 | 78.5% | 0 (0%) |

- **Richer schema:** fixed 21 questions and broke 9, a net gain of 12.
- **Self-correction:** retried the 9 failed queries, fixed 6 and broke none. The other 3 ran but returned wrong results.

## Error analysis
43 answers were still wrong, although every query ran. Examples:
- **Missed logic:** the busiest airport was found using departures only, ignoring arrivals.
- **Wrong comparison:** acceleration was compared with horsepower.
- **Extra output:** an unrequested column, such as a last name, makes the result count as wrong.

## Limitations
- The score uses a custom result comparison, not the official Spider evaluator, so it is not comparable with leaderboards.
- A wrong query can still match the gold result by chance.
- Only 200 questions were tested, so small differences may be chance.
- Self-correction cannot detect a query that runs but has wrong logic.
- A real deployment would need access control and privacy protection.

## How to run
1. Open the notebook in Google Colab and select a T4 GPU.
2. Run sections 1 to 12 in order.
3. Find the CSV files in `MyDrive/text_to_sql`.

## Future work
The notebook's sections 13 to 17 add few-shot examples and majority voting. They are not part of the results above. Other ideas are selecting only relevant tables and evaluating all 1,034 questions.
