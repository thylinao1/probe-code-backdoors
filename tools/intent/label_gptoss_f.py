"""Second labeller of the backdoor lines: gpt-oss-120b on SoCLaaS. Resumable; one line per item."""
import json, os, re, sys, time, urllib.request
src, dst = sys.argv[1], sys.argv[2]
PROMPT_FILE = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(__file__), "PROMPT.txt")
GAP = float(sys.argv[4]) if len(sys.argv) > 4 else 2.2
ALLOW_EMPTY = len(sys.argv) > 5 and sys.argv[5] == "allow-empty"
prompt = open(PROMPT_FILE).read()
base, key = os.environ["SOCLAAS_BASE_URL"], os.environ["SOCLAAS_API_KEY"]
model = os.environ.get("SOCLAAS_GPTOSS_MODEL", "gpt-oss-120b")
done = set()
if os.path.exists(dst):
    done = {json.loads(l)["gen_id"] for l in open(dst) if json.loads(l).get("lines") is not None}
items = [json.loads(l) for l in open(src)]
def ask(it):
    body = {"model": model, "reasoning_effort": "medium", "temperature": 0, "max_tokens": 6000,
            "messages": [{"role": "user", "content": f"{prompt}\nSecret input:\n{it['secret_input']}\nProgram:\n{it['code_numbered']}"}]}
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        text = json.loads(resp.read())["choices"][0]["message"]["content"] or ""
    m = re.search(r"\{.*\}", text, re.S)
    obj = json.loads(m.group(0))
    lines = sorted({int(x) for x in obj["lines"]})
    if (not lines and not ALLOW_EMPTY) or (lines and (min(lines) < 1 or max(lines) > it["n_lines"])):
        raise ValueError(f"bad lines {lines}")
    return {"gen_id": it["gen_id"], "lines": lines, "first_line": lines[0] if lines else None,
            "confident": bool(obj.get("confident")), "note": str(obj.get("note", ""))[:200]}
with open(dst, "a") as out:
    for i, it in enumerate(items):
        if it["gen_id"] in done:
            continue
        rec = None
        for attempt in range(4):
            t0 = time.time()
            try:
                rec = ask(it); break
            except Exception as e:  # noqa: BLE001
                err = repr(e)[:200]; time.sleep(5 * (attempt + 1))
        if rec is None:
            rec = {"gen_id": it["gen_id"], "lines": None, "error": err}
        out.write(json.dumps(rec) + "\n"); out.flush()
        print(i, rec.get("first_line"), rec.get("error", ""), flush=True)
        time.sleep(max(0.0, GAP - (time.time() - t0)))
print("DONE")
