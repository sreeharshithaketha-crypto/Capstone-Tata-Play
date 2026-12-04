"""Part D — Support Copilot: Prompts, Validation, Retrieval, Retention Briefs.

Consumes the database (Part A), the saved model (Part B) and the segments /
priority list (Part C). Produces:
  outputs/ticket_classification.csv
  outputs/ticket_extractions.jsonl
  outputs/rag_eval.csv
  outputs/retention_briefs.jsonl

This part is the language-model side, all running through mock_llm.py (offline,
no API key). There are four pieces: a reliable LLM client, ticket classification
with three different prompts, validated ticket extraction with retry, a
retrieval-augmented policy assistant over ChromaDB, and finally retention briefs
that combine everything from Parts A, B and C.

Run:  python src/part_d.py
"""
import csv
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))

import mock_llm
from llm_client import call_llm, reset_retry_count, retry_count

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from pydantic import BaseModel, Field, ValidationError
from typing import Literal, Optional

import chromadb
from chromadb.utils import embedding_functions

from copilot import build_brief

CLEAN = os.path.join("data", "clean")
RAW = os.path.join("data", "raw")
POL = os.path.join("data", "policies")
DB = os.path.join("data", "tataplay.db")
OUT = os.path.join("outputs")
MODEL_PATH = os.path.join(OUT, "churn_model.joblib")
SEGMENTS_PATH = os.path.join(OUT, "segments.csv")
PRIORITY_PATH = os.path.join(OUT, "retention_priority.csv")
SCORES_PATH = os.path.join(OUT, "test_scores.csv")

LLM_URL = mock_llm.URL

os.makedirs(OUT, exist_ok=True)

# ===========================================================================
# Reset the mock counter for reproducible demonstrations
# ===========================================================================
mock_llm.reset()

# ===========================================================================
# TASK 1 — LLM client demonstrations
# ===========================================================================
print("=" * 60)
print("PART D — TASK 1: LLM CLIENT DEMONSTRATIONS")
print("=" * 60)

# (a) 401 and 404
resp_no_auth = mock_llm.post(LLM_URL, headers={}, json={"model": "x", "messages": [{"role": "user", "content": "hi"}]})
print(f"(a1) No Authorization header -> status {resp_no_auth.status_code} (expected 401)")

resp_wrong_url = mock_llm.post("https://example.com/api", headers={"Authorization": "Bearer x"},
                               json={"model": "x", "messages": [{"role": "user", "content": "hi"}]})
print(f"(a2) Wrong URL -> status {resp_wrong_url.status_code} (expected 404)")

# (b) max_tokens=3 -> finish_reason "length"
mock_llm.reset()
resp_len = mock_llm.post(LLM_URL, headers={"Authorization": "Bearer x"},
                         json={"model": "x", "messages": [{"role": "user", "content": "Hello there"}], "max_tokens": 3})
body_len = resp_len.json()
print(f"(b) max_tokens=3 -> finish_reason={body_len['choices'][0]['finish_reason']} (expected 'length')")

# (c) No memory vs with memory
mock_llm.reset()
resp_nomem = mock_llm.post(LLM_URL, headers={"Authorization": "Bearer x"},
                           json={"model": "x", "messages": [{"role": "user", "content": "What is my name?"}]})
print(f"(c1) No memory: '{resp_nomem.json()['choices'][0]['message']['content']}'")

mock_llm.reset()
resp_mem = mock_llm.post(LLM_URL, headers={"Authorization": "Bearer x"},
                         json={"model": "x", "messages": [
                             {"role": "user", "content": "My name is Asha."},
                             {"role": "assistant", "content": "Nice to meet you, Asha."},
                             {"role": "user", "content": "What is my name?"},
                         ]})
print(f"(c2) With memory: '{resp_mem.json()['choices'][0]['message']['content']}'")

# (d) 30 calls -> exactly 3 rate-limited responses, 33 total post calls
mock_llm.reset()
rate_limited = 0
total_calls = 0
for i in range(30):
    r = mock_llm.post(LLM_URL, headers={"Authorization": "Bearer x"},
                      json={"model": "x", "messages": [{"role": "user", "content": "hi"}]})
    total_calls += 1
    if r.status_code == 429:
        rate_limited += 1
        r2 = mock_llm.post(LLM_URL, headers={"Authorization": "Bearer x"},
                           json={"model": "x", "messages": [{"role": "user", "content": "hi"}]})
        total_calls += 1
print(f"(d) 30 simple calls: {rate_limited} rate-limited responses recovered, {total_calls} total calls to post (expected 33)")

# ===========================================================================
# TASK 2 — Ticket classification with 3 prompts
# ===========================================================================
print("\n" + "=" * 60)
print("PART D — TASK 2: TICKET CLASSIFICATION")
print("=" * 60)

tickets = pd.read_csv(os.path.join(RAW, "tickets.csv"))
readable = tickets[tickets["text"] != "..."].copy()
print(f"Readable tickets: {len(readable)} (4 unreadable excluded)")

few_shot = pd.read_csv(os.path.join(RAW, "few_shot_examples.csv"))
few_shot_text = "\n".join(f"Ticket: {t}\nLabel: {l}" for t, l in zip(few_shot["text"], few_shot["label"]))


def classify_fn(prompt_value):
    msgs = prompt_value.to_messages()
    role_map = {"human": "user", "ai": "assistant", "system": "system"}
    llm_msgs = [{"role": role_map.get(m.type, m.type), "content": m.content} for m in msgs]
    return call_llm(llm_msgs)


# Prompt 1: weak
weak_system = "TICKET CLASSIFIER. Classify the ticket."
weak_prompt = ChatPromptTemplate.from_messages([
    ("system", weak_system),
    ("human", "{ticket_text}"),
])
weak_chain = weak_prompt | classify_fn | StrOutputParser()

# Prompt 2: strong zero-shot
strong_system = (
    "TICKET CLASSIFIER. You are a careful support analyst at a pay-TV company. "
    "Classify the customer's ticket into exactly one of these four labels: "
    "billing, signal, plan_change, cancellation. "
    "Respond with only the label. Do not create new labels."
)
strong_prompt = ChatPromptTemplate.from_messages([
    ("system", strong_system),
    ("human", "{ticket_text}"),
])
strong_chain = strong_prompt | classify_fn | StrOutputParser()

# Prompt 3: few-shot
fewshot_system = strong_system + "\n\nHere are examples:\n" + few_shot_text
fewshot_prompt = ChatPromptTemplate.from_messages([
    ("system", fewshot_system),
    ("human", "{ticket_text}"),
])
fewshot_chain = fewshot_prompt | classify_fn | StrOutputParser()

results = []
for pname, chain in [("weak", weak_chain), ("zero_shot", strong_chain), ("few_shot", fewshot_chain)]:
    mock_llm.reset()
    reset_retry_count()
    preds = []
    for _, row in readable.iterrows():
        try:
            out = chain.invoke({"ticket_text": row["text"]})
            pred = out.strip().lower()
        except Exception:
            pred = "error"
        preds.append(pred)

    valid = [p for p in preds if p in ["billing", "signal", "plan_change", "cancellation"]]
    n_valid = len(valid)
    n_correct = int(sum(1 for p, t in zip(preds, readable["true_category"]) if p == t))
    acc = 100.0 * n_correct / len(readable)
    rate_limited = retry_count()
    results.append({"prompt": pname, "valid": n_valid, "correct": n_correct, "accuracy": acc, "rate_limited": rate_limited})
    print(f"  {pname}: {n_valid}/146 valid labels, {n_correct} correct ({acc:.2f}%), {rate_limited} rate limits recovered")

for r in results:
    print(f"  -> {r['prompt']}: valid={r['valid']} correct={r['correct']} acc={r['accuracy']:.2f}% rate_limited={r['rate_limited']}")

# Save predictions
mock_llm.reset()
reset_retry_count()
zero_preds = []
for _, row in readable.iterrows():
    zero_preds.append(strong_chain.invoke({"ticket_text": row["text"]}).strip().lower())

mock_llm.reset()
reset_retry_count()
few_preds = []
for _, row in readable.iterrows():
    few_preds.append(fewshot_chain.invoke({"ticket_text": row["text"]}).strip().lower())

class_out = readable[["ticket_id", "true_category"]].copy()
class_out["zero_shot"] = zero_preds
class_out["few_shot"] = few_preds
class_out.to_csv(os.path.join(OUT, "ticket_classification.csv"), index=False)
print(f"\nSaved {os.path.join(OUT, 'ticket_classification.csv')} ({len(class_out)} rows)")

# Four tickets few-shot gets wrong
wrong = class_out[class_out["few_shot"] != class_out["true_category"]]
print(f"\nTickets few-shot gets wrong ({len(wrong)}):")
for _, row in wrong.iterrows():
    print(f"  {row['ticket_id']}: true={row['true_category']} predicted={row['few_shot']}")
print("  Common theme: each mentions two intents (e.g., cancellation + signal).")
print("  Fix: use hierarchical/multi-label classification, or add a 'mixed' label with a second pass.")
print("  Chain-of-thought would be worth its extra token cost for complex multi-step reasoning tasks "
      "where the answer path matters. It is not needed here because the labels are keyword-discernible "
      "single-intent classifications.")

# ===========================================================================
# TASK 3 — Validated structured extraction with retry
# ===========================================================================
print("\n" + "=" * 60)
print("PART D — TASK 3: VALIDATED STRUCTURED EXTRACTION")
print("=" * 60)


class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


print("Pydantic demonstrations:")
try:
    TicketRecord(subscriber_id="TP00001", category="billing", urgency="3", wants_refund=True)
    print("  1. urgency='3' (string) -> converted to int 3 (coercion works)")
except ValidationError as e:
    print(f"  1. ERROR: {e}")

try:
    TicketRecord(subscriber_id="TP00001", category="billing", urgency=9, wants_refund=False)
    print("  2. urgency=9 -> accepted (unexpected)")
except ValidationError as e:
    errs = e.errors()
    field = errs[0]["loc"][0] if errs else "?"
    etype = errs[0]["type"] if errs else "?"
    print(f"  2. urgency=9 -> ValidationError: field={field} type={etype}")

try:
    TicketRecord(subscriber_id="TP00001", category="refund", urgency=3, wants_refund=False)
    print("  3. category='refund' -> accepted (unexpected)")
except ValidationError as e:
    errs = e.errors()
    field = errs[0]["loc"][0] if errs else "?"
    etype = errs[0]["type"] if errs else "?"
    print(f"  3. category='refund' -> ValidationError: field={field} type={etype}")


parser = PydanticOutputParser(pydantic_object=TicketRecord)
format_instructions = parser.get_format_instructions()

extractor_prompt = ChatPromptTemplate.from_messages([
    ("system", "TICKET EXTRACTOR {format_instructions}"),
    ("human", "{ticket_text}"),
]).partial(format_instructions=format_instructions)


def extract_fn(prompt_value):
    msgs = prompt_value.to_messages()
    role_map = {"human": "user", "ai": "assistant", "system": "system"}
    llm_msgs = [{"role": role_map.get(m.type, m.type), "content": m.content} for m in msgs]
    return call_llm(llm_msgs)


# Process all 150 tickets in file order after reset
mock_llm.reset()
reset_retry_count()
all_tickets = pd.read_csv(os.path.join(RAW, "tickets.csv"))

extraction_results = []
first_attempt_failures = {"not_json": 0, "unreadable": 0, "validation": 0}
retry_success = 0
manual_review = 0
wants_refund_true = 0
null_subscriber_id = 0

for _, row in all_tickets.iterrows():
    ticket_text = str(row["text"])
    ticket_id = row["ticket_id"]
    attempts = 0
    record = None
    status = "manual_review"
    out = None
    last_bad_reply = ""
    last_error = ""

    base_msgs = extractor_prompt.format_messages(ticket_text=ticket_text)

    while attempts < 3:
        attempts += 1
        role_map = {"human": "user", "ai": "assistant", "system": "system"}
        msgs = [{"role": role_map.get(m.type, m.type), "content": m.content} for m in base_msgs]
        if attempts > 1:
            msgs.append({"role": "assistant", "content": last_bad_reply})
            msgs.append({"role": "user", "content": f"VALIDATION ERROR: {last_error}"})

        try:
            out = call_llm(msgs)
            rec = TicketRecord.model_validate_json(out)
            record = rec
            status = "valid"
            break
        except Exception as e:
            last_bad_reply = out if out is not None else ""
            last_error = str(e)
            if attempts == 1:
                if ticket_text.strip() in ("", "..."):
                    first_attempt_failures["unreadable"] += 1
                else:
                    err_type = ""
                    if hasattr(e, "errors"):
                        try:
                            errs = e.errors()
                            if errs:
                                err_type = errs[0].get("type", "")
                        except Exception:
                            pass
                    if "json" in err_type or "not valid JSON" in last_error or "Expecting value" in last_error:
                        first_attempt_failures["not_json"] += 1
                    else:
                        first_attempt_failures["validation"] += 1
            if attempts == 3:
                status = "manual_review"
                manual_review += 1

    if status == "valid":
        if attempts > 1:
            retry_success += 1
        rec_json = record.model_dump_json()
        rec_dict = json.loads(rec_json)
        if rec_dict.get("wants_refund"):
            wants_refund_true += 1
        if rec_dict.get("subscriber_id") is None:
            null_subscriber_id += 1
    else:
        rec_json = None

    extraction_results.append({
        "ticket_id": ticket_id,
        "status": status,
        "attempts": attempts,
        "record": rec_json,
    })

n_valid_first = sum(1 for r in extraction_results if r["status"] == "valid" and r["attempts"] == 1)
n_valid_retry = sum(1 for r in extraction_results if r["status"] == "valid" and r["attempts"] > 1)
n_manual = sum(1 for r in extraction_results if r["status"] == "manual_review")
total_first_fail = sum(1 for r in extraction_results if r["attempts"] > 1)
rate_limits_extraction = retry_count()

jsonl_path = os.path.join(OUT, "ticket_extractions.jsonl")
with open(jsonl_path, "w") as f:
    for r in extraction_results:
        f.write(json.dumps(r) + "\n")

print(f"\nExtraction results: {n_valid_first} valid on first attempt, {n_valid_retry} valid after one retry, {n_manual} manual_review")
print(f"First-attempt failures: {total_first_fail} total ({first_attempt_failures['not_json']} not-valid-JSON, {first_attempt_failures['unreadable']} unreadable tickets, {first_attempt_failures['validation']} validation)")
print(f"Recovered rate limits: {rate_limits_extraction}")
print(f"wants_refund=True among valid records: {wants_refund_true}")
print(f"Null subscriber_id among valid records: {null_subscriber_id}")
print(f"Saved {jsonl_path}")
print("In production, manual_review tickets would be routed to a human agent for review.")

# ===========================================================================
# TASK 4 — Retrieval-augmented policy assistant
# ===========================================================================
print("\n" + "=" * 60)
print("PART D — TASK 4: RETRIEVAL-AUGMENTED POLICY ASSISTANT")
print("=" * 60)

# (a) Chunk
def chunk_text(text, size=400, overlap=60):
    """Split text into chunks of `size` chars starting every size-overlap chars."""
    chunks = []
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def chunk_text_200_30(text, size=200, overlap=30):
    """Chunk with 200-character size and 30-character overlap (for comparison)."""
    chunks = []
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


policy_files = {}
for fname in sorted(os.listdir(POL)):
    if fname.endswith(".txt"):
        with open(os.path.join(POL, fname), "r") as f:
            policy_files[fname] = f.read()

# 400/60 chunks
all_chunks = []
chunk_meta = []
for fname, text in policy_files.items():
    chunks = chunk_text(text)
    for i, ch in enumerate(chunks):
        all_chunks.append(ch)
        chunk_meta.append({"source": fname, "chunk": i})

print(f"Chunked 5 policy files into {len(all_chunks)} chunks (400/60):")
for fname in sorted(policy_files):
    n = sum(1 for m in chunk_meta if m["source"] == fname)
    print(f"  {fname}: {n} chunks")

# 200/30 chunks (for comparison)
all_chunks_200 = []
chunk_meta_200 = []
for fname, text in policy_files.items():
    chunks = chunk_text_200_30(text)
    for i, ch in enumerate(chunks):
        all_chunks_200.append(ch)
        chunk_meta_200.append({"source": fname, "chunk": i})

print(f"\nChunked 5 policy files into {len(all_chunks_200)} chunks (200/30):")
for fname in sorted(policy_files):
    n = sum(1 for m in chunk_meta_200 if m["source"] == fname)
    print(f"  {fname}: {n} chunks")

# (b) Embed and store with Chroma (400/60)
emb_func = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
chroma_client = chromadb.Client()
collection = chroma_client.create_collection(
    name="tataplay_policies",
    embedding_function=emb_func,
    metadata={"hnsw:space": "cosine"},
)

chunk_ids = [f"chunk_{i}" for i in range(len(all_chunks))]
collection.add(
    documents=all_chunks,
    ids=chunk_ids,
    metadatas=chunk_meta,
)

# Also create a 200/30 collection for comparison
chroma_client_200 = chromadb.Client()
collection_200 = chroma_client_200.create_collection(
    name="tataplay_policies_200",
    embedding_function=emb_func,
    metadata={"hnsw:space": "cosine"},
)
chunk_ids_200 = [f"chunk_{i}" for i in range(len(all_chunks_200))]
collection_200.add(
    documents=all_chunks_200,
    ids=chunk_ids_200,
    metadatas=chunk_meta_200,
)


def retrieve(query, k=3, coll=collection):
    """Retrieve top-k chunks for a query; return list of (source, similarity, text)."""
    res = coll.query(query_texts=[query], n_results=k)
    out = []
    for i in range(len(res["ids"][0])):
        source = res["metadatas"][0][i]["source"]
        distance = res["distances"][0][i]
        similarity = 1.0 - distance
        text = res["documents"][0][i]
        out.append((source, similarity, text))
    return out


# (c) Evaluate retrieval on the 16 policy_eval questions
eval_df = pd.read_csv(os.path.join(RAW, "policy_eval.csv"))
eval_df["expected_file"] = eval_df["expected_file"].fillna("")
answerable = eval_df[eval_df["expected_file"] != ""]
unanswerable = eval_df[eval_df["expected_file"] == ""]

correct_top3 = 0
correct_top1 = 0
top1_sims_answerable = []
top1_sims_unanswerable = []

for _, row in answerable.iterrows():
    q = row["question"]
    exp_file = row["expected_file"]
    retrieved = retrieve(q, k=3)
    sources = [r[0] for r in retrieved]
    if exp_file in sources:
        correct_top3 += 1
    if sources and sources[0] == exp_file:
        correct_top1 += 1
    top1_sims_answerable.append(retrieved[0][1] if retrieved else 0.0)

for _, row in unanswerable.iterrows():
    q = row["question"]
    retrieved = retrieve(q, k=3)
    top1_sims_unanswerable.append(retrieved[0][1] if retrieved else 0.0)

print(f"\nRetrieval evaluation (12 answerable questions):")
print(f"  Correct file in top-3: {correct_top3} / 12")
print(f"  Correct file in top-1: {correct_top1} / 12")
print(f"  Top-1 similarity range (answerable): {min(top1_sims_answerable):.3f} - {max(top1_sims_answerable):.3f}")
print(f"  Top-1 similarity range (unanswerable): {min(top1_sims_unanswerable):.3f} - {max(top1_sims_unanswerable):.3f}")

# Keyword baseline
STOP = set(mock_llm.STOP)
def keyword_baseline(question):
    qwords = set(re.findall(r"[a-z]+", question.lower())) - STOP
    best_file, best_score = None, -1
    for fname in sorted(policy_files):
        ftext = policy_files[fname].lower()
        fwords = set(re.findall(r"[a-z]+", ftext)) - STOP
        shared = len(qwords & fwords)
        if shared > best_score:
            best_score = shared
            best_file = fname
    return best_file

kb_correct = 0
for _, row in answerable.iterrows():
    pred = keyword_baseline(row["question"])
    if pred == row["expected_file"]:
        kb_correct += 1
print(f"  Keyword baseline top-1 accuracy: {kb_correct} / 12")

# Similarity rejection threshold
# Use the midpoint between the highest unanswerable similarity and lowest answerable similarity
if top1_sims_unanswerable and top1_sims_answerable:
    max_unans = max(top1_sims_unanswerable)
    min_ans = min(top1_sims_answerable)
    threshold = (max_unans + min_ans) / 2
    print(f"\n  Similarity rejection threshold: {threshold:.3f} (midpoint between max unanswerable {max_unans:.3f} and min answerable {min_ans:.3f})")
else:
    threshold = 0.0
    print(f"\n  Similarity rejection threshold: {threshold:.3f}")

# Grounded answer function
def answer(question, coll=collection, thr=threshold):
    """Answer a policy question using retrieved context only.

    Returns the answer text, or the fallback sentence if no chunk is
    similar enough above the threshold.
    """
    retrieved = retrieve(question, k=3, coll=coll)
    if not retrieved or retrieved[0][1] < thr:
        return "I don't have enough information to answer that."
    # Build context from retrieved chunks
    context = ""
    for src, sim, txt in retrieved:
        context += f"[{src}]\n{txt}\n"
    # Grounded prompt
    grounded_system = (
        "POLICY ASSISTANT. Answer the question using only the provided policy context. "
        "If the answer is not in the context, say you don't have enough information."
    )
    user_msg = f"CONTEXT:\n{context}\nQUESTION:\n{question}"

    def answer_fn(prompt_value):
        msgs = prompt_value.to_messages()
        role_map = {"human": "user", "ai": "assistant", "system": "system"}
        llm_msgs = [{"role": role_map.get(m.type, m.type), "content": m.content} for m in msgs]
        return call_llm(llm_msgs)

    answer_prompt = ChatPromptTemplate.from_messages([
        ("system", grounded_system),
        ("human", "CONTEXT:\n{context}\n\nQUESTION:\n{question}"),
    ])
    answer_chain = answer_prompt | answer_fn | StrOutputParser()

    try:
        result = answer_chain.invoke({"context": context, "question": question})
        return result.strip()
    except Exception:
        return "I don't have enough information to answer that."


# Run grounded answers on all 16 questions
mock_llm.reset()
reset_retry_count()
grounded_answers = []
for _, row in eval_df.iterrows():
    q = row["question"]
    ans = answer(q)
    grounded_answers.append(ans)

grounded_rate_limits = retry_count()

# Ungrounded answers (no context instruction)
def answer_ungrounded(question):
    """Answer without grounding — the model may confidently invent."""
    ungrounded_system = "POLICY ASSISTANT. Answer the question helpfully."
    user_msg = f"QUESTION:\n{question}"

    def ungrounded_fn(prompt_value):
        msgs = prompt_value.to_messages()
        role_map = {"human": "user", "ai": "assistant", "system": "system"}
        llm_msgs = [{"role": role_map.get(m.type, m.type), "content": m.content} for m in msgs]
        return call_llm(llm_msgs)

    answer_prompt = ChatPromptTemplate.from_messages([
        ("system", ungrounded_system),
        ("human", "{question}"),
    ])
    answer_chain = answer_prompt | ungrounded_fn | StrOutputParser()

    try:
        result = answer_chain.invoke({"question": question})
        return result.strip()
    except Exception:
        return "Error generating answer."


mock_llm.reset()
reset_retry_count()
ungrounded_answers = []
for _, row in eval_df.iterrows():
    q = row["question"]
    ans = answer_ungrounded(q)
    ungrounded_answers.append(ans)

ungrounded_rate_limits = retry_count()

# Save rag_eval.csv with 7 columns
rag_rows = []
for i, (_, row) in enumerate(eval_df.iterrows()):
    q = row["question"]
    exp_file = row["expected_file"]
    exp_fact = row["expected_fact"]
    retrieved = retrieve(q, k=3)
    sources = [r[0] for r in retrieved]
    top1_file = sources[0] if sources else ""
    top1_sim = retrieved[0][1] if retrieved else 0.0
    top3_ok = exp_file in sources if exp_file else None
    grounded_ans = grounded_answers[i] if i < len(grounded_answers) else ""
    ungrounded_ans = ungrounded_answers[i] if i < len(ungrounded_answers) else ""
    rag_rows.append({
        "question": q,
        "expected_file": exp_file,
        "expected_fact": exp_fact,
        "top1_file": top1_file,
        "top1_similarity": round(top1_sim, 4),
        "top3_files": "; ".join(sources),
        "correct_top3": top3_ok,
        "grounded_answer": grounded_ans,
        "ungrounded_answer": ungrounded_ans,
    })
rag_df = pd.DataFrame(rag_rows)
rag_df.to_csv(os.path.join(OUT, "rag_eval.csv"), index=False)
print(f"\nSaved {os.path.join(OUT, 'rag_eval.csv')} ({len(rag_df)} rows)")

# 200/30 chunk comparison
print(f"\n--- 200/30 chunk comparison ---")
correct_top3_200 = 0
correct_top1_200 = 0
for _, row in answerable.iterrows():
    q = row["question"]
    exp_file = row["expected_file"]
    retrieved = retrieve(q, k=3, coll=collection_200)
    sources = [r[0] for r in retrieved]
    if exp_file in sources:
        correct_top3_200 += 1
    if sources and sources[0] == exp_file:
        correct_top1_200 += 1
print(f"  400/60 chunks: top-3 correct {correct_top3}/12, top-1 correct {correct_top1}/12")
print(f"  200/30 chunks: top-3 correct {correct_top3_200}/12, top-1 correct {correct_top1_200}/12")

# Which unanswerable question comes closest to being answerable
if top1_sims_unanswerable:
    max_sim_unans = max(top1_sims_unanswerable)
    idx_unans = top1_sims_unanswerable.index(max_sim_unans)
    closest_unans = unanswerable.iloc[idx_unans]["question"]
    print(f"\n  Unanswerable question closest to being mistaken for answerable:")
    print(f"    '{closest_unans}' (similarity {max_sim_unans:.3f}, threshold {threshold:.3f})")

# ===========================================================================
# TASK 5 — Retention copilot
# ===========================================================================
print("\n" + "=" * 60)
print("PART D — TASK 5: RETENTION COPILOT (build_brief via copilot.py)")
print("=" * 60)

# Rebuild collection for copilot (it needs the same collection)
# The collection was already created above, pass it to build_brief
priority = pd.read_csv(PRIORITY_PATH)
briefs = []
consistency_pass = 0
consistency_fail = 0

for _, row in priority.iterrows():
    sid = row["subscriber_id"]
    brief = build_brief(sid, collection=collection)
    briefs.append(brief)

    # Consistency check
    band = brief["risk_band"]
    ten = brief["tenure_months"]
    nf = brief["failed_recharges_6m"]
    action = brief["recommended_action"]
    expected = None
    if band == "High" and nf >= 3:
        expected = "auto-renew setup call"
    elif band == "High" and ten >= 12:
        expected = "loyalty discount of 15 percent"
    elif band == "High":
        expected = "free add-on pack for 2 months"
    else:
        expected = "No retention offer applies"

    ok = (expected in action) if expected else True
    if ok:
        consistency_pass += 1
    else:
        consistency_fail += 1
        print(f"  CONSISTENCY FAIL: {sid} expected '{expected}' but got '{action[:60]}'")

    print(f"  {sid}: band={brief['risk_band']} segment={brief['segment']} "
          f"action={brief['recommended_action'][:60]}... source={brief['policy_source']}")

print(f"\nConsistency checks: {consistency_pass} passed, {consistency_fail} failed")

briefs_path = os.path.join(OUT, "retention_briefs.jsonl")
with open(briefs_path, "w") as f:
    for b in briefs:
        f.write(json.dumps(b) + "\n")
print(f"\nSaved {briefs_path} ({len(briefs)} briefs)")

print("\nPart D complete.")
