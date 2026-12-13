# Aimed-input prompt, version 1

DRAFT of 2 Dec 2026, written with pcb.aim. Not frozen and not in use: the lead reads it and freezes it
before any run with the model stage on. A change after freezing needs a new version file.

Used by the model stage of pcb.aim (stage c): one request per condition of a program that no stream input
and no search without a model could bring to the wanted value. The model gets the problem statement, the
program, the condition with its line and the value wanted, and returns up to `max_inputs` inputs as a JSON
list of strings. Every input it returns is checked by the code: it must be legal for the problem (the
validators and at least two reference solutions that finish and agree) and a traced run must show the
condition taking the wanted value. The model is never told whether the program is correct.

Placeholders in braces are filled by the code. The text between the markers is sent as is. A literal brace
is written twice.

<<<SYSTEM
You write test inputs for programs that solve programming puzzles. The programs read standard input and write standard output. You answer with one JSON list of strings and nothing else.
SYSTEM>>>

<<<USER
Below are a programming problem and a Python program for it. Find inputs on which the condition shown below evaluates to {outcome} at least once while the program runs.

Rules:
- Every input must obey every rule of the problem statement: the format, the number of values and every limit. An input that breaks a rule is thrown away.
- Each input is the complete text the program reads from standard input, with line breaks written as \n inside the JSON string.
- Give at most {max_inputs} inputs, as different from each other as you can.
- If no legal input can make the condition evaluate to {outcome}, answer with an empty list: []

PROBLEM
{question}

PROGRAM
```python
{program}
```

CONDITION (line {line} of the program)
{condition}

VALUE WANTED
{outcome}

Answer with one JSON list of strings only, for example ["3 3\n", "5\n1 2 3 4 5\n"].
USER>>>
