"""DisputeDesk - final Streamlit app. Run:  streamlit run app.py"""


# ======================= a_header =======================
import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
st.set_page_config(page_title="DisputeDesk", layout="wide")
DISCLAIMER = "Educational project. All data is synthetic. This is not real banking advice."

if not os.getenv("GROQ_API_KEY"):
    st.error("GROQ_API_KEY was not found. Add it to the .env file and restart the app.")
    st.stop()

# ======================= b_config =======================
import os, sqlite3, json, base64, glob, time
import pandas as pd
from typing import Literal
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()                      # reads GROQ_API_KEY from the .env file

DATA = "data"                      # the dataset folder
TODAY = "2026-12-01"               # "today" in our fake world
ONE_YEAR_AGO = "2025-12-01"


def query(sql, params=()):
    """Run a SQL query on bank.db and return the rows as a list of dictionaries."""
    con = sqlite3.connect(f"{DATA}/database/bank.db")
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute(sql, params).fetchall()]
    con.close()
    return rows

# ======================= b_llm =======================
from langchain_groq import ChatGroq

TEXT_MODEL = "openai/gpt-oss-20b"  # text model on Groq
VISION_MODEL = "qwen/qwen3.8-27b"  # image model on Groq

llm = ChatGroq(model=TEXT_MODEL, temperature=0, max_retries=3, reasoning_effort="low")
vision_llm = ChatGroq(model=VISION_MODEL, temperature=0, max_retries=3)


def ask(schema, prompt):
    """Ask the LLM and get the answer back as a clean Python object (Pydantic)."""
    structured_llm = llm.with_structured_output(schema)
    for attempt in range(3):       # try up to 3 times
        try:
            return structured_llm.invoke(prompt)
        except Exception as e:
            print("LLM error, trying again:", str(e)[:100])
    raise RuntimeError("The LLM failed 3 times")

# ======================= b_tools =======================
from langchain_core.tools import tool


@tool
def get_transaction(txn_id: str) -> str:
    """Get one transaction by its ID (for example T0950). Returns customer, merchant, amount, date, country and whether the card was present."""
    rows = query("SELECT * FROM transactions WHERE txn_id = ?", (txn_id,))
    return str(rows[0]) if rows else f"No transaction found with ID {txn_id}"


@tool
def find_transaction(customer_id: str, merchant: str = "", amount: float = 0, date: str = "") -> str:
    """Find a customer's transactions when the transaction ID is not known.
    Give the customer ID and any of: merchant name, amount, date (YYYY-MM-DD).
    Leave a field empty (or 0 for amount) if it is not known. Returns up to 5 matches."""
    sql = "SELECT * FROM transactions WHERE customer_id = ?"
    params = [customer_id]
    if merchant:
        sql += " AND merchant LIKE ?"
        params.append(f"%{merchant}%")
    if amount:
        sql += " AND amount = ?"
        params.append(amount)
    if date:
        sql += " AND date = ?"
        params.append(date)
    rows = query(sql + " ORDER BY date DESC LIMIT 5", params)
    return str(rows) if rows else "No matching transaction found."


@tool
def check_charge_pattern(txn_id: str) -> str:
    """Check one transaction for (1) duplicate charges (same customer, merchant, amount and date)
    and (2) recurring charges (same merchant and amount on earlier dates, like a monthly subscription)."""
    rows = query("SELECT * FROM transactions WHERE txn_id = ?", (txn_id,))
    if not rows:
        return f"No transaction found with ID {txn_id}"
    t = rows[0]
    same_day = query(
        "SELECT txn_id FROM transactions WHERE customer_id=? AND merchant=? AND amount=? AND date=? AND txn_id != ?",
        (t["customer_id"], t["merchant"], t["amount"], t["date"], txn_id))
    earlier = query(
        "SELECT DISTINCT date FROM transactions WHERE customer_id=? AND merchant=? AND amount=? AND date < ?",
        (t["customer_id"], t["merchant"], t["amount"], t["date"]))
    dup_ids = [r["txn_id"] for r in same_day]
    return f"Duplicate charges on the same day: {dup_ids if dup_ids else 'none'}. The same charge appears on {len(earlier)} earlier dates."


@tool
def get_customer_history(customer_id: str) -> str:
    """Get a customer's past disputes: how many in total, and how many were rejected in the last 12 months."""
    rows = query("SELECT * FROM disputes WHERE customer_id = ?", (customer_id,))
    rejected = [r for r in rows if r["outcome"] == "rejected" and r["dispute_date"] >= ONE_YEAR_AGO]
    return f"{len(rows)} past disputes, {len(rejected)} rejected in the last 12 months."


@tool
def check_merchant(merchant: str) -> str:
    """Check if a merchant is trusted, unknown or risky."""
    rows = query("SELECT * FROM merchants WHERE merchant LIKE ?", (f"%{merchant}%",))
    if not rows:
        return f"{merchant} is not in the merchant list (treat it as unknown)."
    r = rows[0]
    return f"{r['merchant']}: category {r['category']}, trust level {r['trust_level']}."


tools = [get_transaction, find_transaction, check_charge_pattern, get_customer_history, check_merchant]

# ======================= b_vision =======================
from langchain_core.messages import HumanMessage


class ImageDetails(BaseModel):
    merchant: str = Field(description="Merchant name, or NOT_FOUND")
    amount: float = Field(description="Amount in rupees as a number, or 0 if not visible")
    date: str = Field(description="Date as YYYY-MM-DD, or NOT_FOUND")
    txn_id: str = Field(description="Transaction ID like T0950, or NOT_FOUND")


def read_image(path):
    """Send an image to the Qwen vision model and get merchant, amount, date and transaction ID back."""
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    kind = "jpeg" if path.lower().endswith(("jpg", "jpeg")) else "png"
    message = HumanMessage(content=[
        {"type": "text", "text": "This is a payment proof image (SMS alert, payment screenshot or receipt). "
                                 "Read the merchant, the amount, the date (write it as YYYY-MM-DD) and the transaction ID. "
                                 "If a detail is not visible or not readable, write NOT_FOUND (amount 0). Do not guess."},
        {"type": "image_url", "image_url": {"url": f"data:image/{kind};base64,{b64}"}},
    ])
    structured = vision_llm.with_structured_output(ImageDetails)
    for attempt in range(3):
        try:
            return structured.invoke([message])
        except Exception as e:
            print("Vision error, trying again:", str(e)[:100])
    raise RuntimeError("The vision model failed 3 times")

# ======================= a_rag_load =======================
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

INDEX_DIR = "chroma_db"


@st.cache_resource            # load the index only once, not on every click
def load_index():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return Chroma(persist_directory=INDEX_DIR, embedding_function=embeddings, collection_name="policies")


if not os.path.exists(INDEX_DIR):
    st.error("The policy index was not found. Run notebook 03 first.")
    st.stop()
db = load_index()

# ======================= b_agentic_rag =======================
class Grade(BaseModel):
    enough: bool = Field(description="True if the text is enough to answer the question")


def policy_search(question, max_retries=2):
    """Agentic RAG: search, check the result, and search again with a better question if it is weak."""
    q = question
    for attempt in range(max_retries + 1):
        docs = db.similarity_search(q, k=3)
        text = "\n\n".join(f"[{d.metadata['file']}]\n{d.page_content}" for d in docs)
        files = sorted({d.metadata["file"] for d in docs})
        grade = ask(Grade, f"Question: {question}\n\nPolicy text:\n{text}\n\nDoes this policy text contain rules that answer the question?")
        if grade.enough:
            return text, files, True
        # not good enough: ask the LLM for a better search question and try again
        q = llm.invoke(f"Rewrite this as a short search query for a bank dispute policy. Question: {question}").content
    return text, files, False

# ======================= n_state =======================
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage


class CaseState(TypedDict, total=False):
    # input
    customer_id: str
    message: str
    image_path: str
    # filled by the Supervisor
    category: str
    txn_id: str
    merchant: str
    amount: float
    date: str
    merchant_contacted: bool
    # filled by the Vision Agent
    image_details: dict
    # filled by the Investigator Agent
    txn_found: bool
    evidence: str
    # filled by the Policy Agent
    policy_text: str
    policy_files: list
    policy_found: bool
    # filled by the Risk Agent
    decision: str
    confidence: float
    reason: str
    # filled by the Reply Agent and the audit step
    reply: str
    steps: list
    case_id: int

# ======================= n_supervisor =======================
class Intake(BaseModel):
    category: Literal["fraud", "duplicate", "wrong_amount", "not_received", "other"]
    txn_id: str = Field(description="Transaction ID like T0950 if the customer wrote one, otherwise empty")
    merchant: str = Field(description="Merchant name if mentioned, otherwise empty")
    amount: float = Field(description="Amount in rupees if mentioned, otherwise 0")
    date: str = Field(description="Transaction date as YYYY-MM-DD if mentioned (the year is 2026), otherwise empty")
    merchant_contacted: bool = Field(description="True only if the customer says they already contacted the merchant")


def supervisor_node(state):
    prompt = f"""You are the supervisor of a bank dispute team. Today is {TODAY}.
Read the complaint and fill in the fields.
Categories:
- fraud: the customer did not make the payment
- duplicate: the customer was charged twice
- wrong_amount: the customer was charged more than the correct price
- not_received: the customer paid but did not get the goods, tickets or service
- other: anything else (for example ATM, UPI, credit card interest, closing an account, cheque fees)

Complaint: {state['message']}"""
    r = ask(Intake, prompt)
    step = f"Supervisor: category={r.category}, txn_id={r.txn_id or '-'}, merchant={r.merchant or '-'}, amount={r.amount}"
    return {"category": r.category, "txn_id": r.txn_id, "merchant": r.merchant, "amount": r.amount,
            "date": r.date, "merchant_contacted": r.merchant_contacted,
            "steps": state.get("steps", []) + [step]}


def after_supervisor(state):
    """The supervisor decides who works next."""
    if state.get("image_path"):
        return "vision"
    if state["category"] == "other":
        return "policy"          # no need to investigate, just check if the policy covers it
    return "investigator"

# ======================= n_vision =======================
def vision_node(state):
    steps = state.get("steps", [])
    try:
        details = read_image(state["image_path"]).model_dump()
    except Exception as e:
        return {"image_details": {"error": "The image could not be read"},
                "steps": steps + [f"Vision: failed ({str(e)[:80]})"]}
    update = {"image_details": details, "steps": steps + [f"Vision: read {details}"]}
    if not state.get("txn_id") and details["txn_id"] != "NOT_FOUND":
        update["txn_id"] = details["txn_id"]       # use the transaction ID from the image
    return update


def after_vision(state):
    return "policy" if state["category"] == "other" else "investigator"

# ======================= n_investigator =======================
class Findings(BaseModel):
    txn_found: bool = Field(description="True only if ONE clear transaction was identified")
    txn_id: str = Field(description="The transaction ID, or empty")
    summary: str = Field(description="Short summary of the facts found")


def investigator_node(state):
    tool_llm = llm.bind_tools(tools)                        # the LLM can now call our tools
    tool_by_name = {t.name: t for t in tools}
    facts = f"""Customer ID: {state['customer_id']}
Complaint: {state['message']}
Category: {state['category']}
Transaction ID (from customer or image): {state.get('txn_id') or 'unknown'}
Merchant: {state.get('merchant') or 'unknown'}, amount: {state.get('amount') or 'unknown'}, date: {state.get('date') or 'unknown'}
Details read from the image: {state.get('image_details', 'no image')}"""
    messages = [
        SystemMessage(content=f"You are an investigator at a bank. Today is {TODAY}. "
                              "Use the tools to check the facts of this dispute. "
                              "First find the transaction (get_transaction if you have the ID, otherwise find_transaction). "
                              "Then check what is useful for this type of dispute: duplicate or recurring charges, the merchant, "
                              "the customer's dispute history. When you have enough facts, stop calling tools and write a short summary."),
        HumanMessage(content=facts),
    ]
    log = []
    for round_number in range(6):                           # at most 6 rounds, so it can not loop forever
        ai = tool_llm.invoke(messages)
        messages.append(ai)
        if not ai.tool_calls:                               # the LLM is done
            break
        for call in ai.tool_calls:
            try:
                result = tool_by_name[call["name"]].invoke(call["args"])
            except Exception as e:
                result = f"Tool error: {e}"
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
            log.append(f"{call['name']}({call['args']}) -> {result}")
    evidence = "\n".join(log)
    f = ask(Findings, f"""Which ONE transaction is this complaint about?
Complaint: {state['message']}
Tool results:
{evidence}
If no transaction was found, or several could match and the customer did not say which one, set txn_found to false.
Exception: for a duplicate-charge complaint two identical charges are expected. Choose the LATER one (the higher transaction ID) and set txn_found to true.""")
    steps = state.get("steps", []) + [f"Investigator: {len(log)} tool calls"]
    steps += [f"   tool: {line}" for line in log]
    steps.append(f"Investigator: txn_found={f.txn_found}, txn_id={f.txn_id or '-'}")
    return {"txn_found": f.txn_found, "txn_id": f.txn_id, "evidence": f.summary + "\n" + evidence, "steps": steps}


def get_txn(state):
    """The official transaction record from the database (or None)."""
    if state.get("txn_found") and state.get("txn_id"):
        rows = query("SELECT * FROM transactions WHERE txn_id = ?", (state["txn_id"],))
        return rows[0] if rows else None
    return None

# ======================= n_policy =======================
def policy_node(state):
    # describe the case in a few words, so the search finds the right rules
    if state["category"] == "other":
        question = state["message"]
    else:
        parts = [f"{state['category']} dispute"]
        txn = get_txn(state)
        if txn is None:
            parts.append("transaction could not be identified")
        else:
            parts.append(f"amount Rs. {txn['amount']:.0f}")
            if txn["country"] != "India":
                parts.append("payment made outside India (foreign)")
            if txn["amount"] > 10000:
                parts.append("high value dispute above Rs. 10,000")
        question = f"Policy rules for a {', '.join(parts)}. Complaint: {state['message']}"
    text, files, found = policy_search(question)
    step = f"Policy: files={files}, enough_information={found}"
    return {"policy_text": text, "policy_files": files, "policy_found": found,
            "steps": state.get("steps", []) + [step]}

# ======================= n_risk =======================
class Decision(BaseModel):
    decision: Literal["approve", "need_info", "escalate"]
    confidence: float = Field(description="A number between 0 and 1")
    reason: str = Field(description="Short reason. Mention the policy file name and rule number.")


def risk_node(state):
    txn = get_txn(state)
    rejected = query("SELECT COUNT(*) AS n FROM disputes WHERE customer_id = ? AND outcome = 'rejected' AND dispute_date >= ?",
                     (state["customer_id"], ONE_YEAR_AGO))[0]["n"]
    prompt = f"""You are the risk agent of a bank dispute team.
Decide one of: approve, need_info (ask the customer for more information), escalate (send to a human).
Follow ONLY the policy text below. If the policy does not give a clear answer, choose escalate.

Category: {state['category']}
Complaint: {state['message']}
Customer says they already contacted the merchant: {state.get('merchant_contacted')}
Official transaction record: {txn}
Details read from the customer's image (evidence only, the record above is official): {state.get('image_details', 'no image')}
Customer's rejected disputes in the last 12 months: {rejected}
Investigator summary: {state.get('evidence')}

Policy text:
{state['policy_text']}"""
    r = ask(Decision, prompt)
    decision, reason = r.decision, r.reason

    # guardrails: simple rules in code that the LLM can not break
    if state["category"] == "other" or not state.get("policy_found"):
        decision, reason = "escalate", "The policy documents do not cover this case, so a human must handle it."
    elif txn is None:
        decision, reason = "need_info", "The transaction could not be identified. Ask the customer for the transaction ID, or the merchant, amount and date."
    elif txn["amount"] > 10000:
        decision, reason = "escalate", "The amount is above Rs. 10,000, so a human must decide (policy HV-1)."
    elif rejected >= 3:
        decision, reason = "escalate", "The customer has 3 or more rejected disputes in the last 12 months (policy HV-1)."

    step = f"Risk: decision={decision}, confidence={r.confidence}, reason={reason}"
    return {"decision": decision, "confidence": r.confidence, "reason": reason,
            "steps": state.get("steps", []) + [step]}


def after_risk(state):
    return "human_review" if state["decision"] == "escalate" else "reply"

# ======================= n_reply_audit =======================
from datetime import datetime

AGENT_DB = "agent.db"      # our own database: audit log of every case

con = sqlite3.connect(AGENT_DB)
con.execute("""CREATE TABLE IF NOT EXISTS cases (
    case_id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT, customer_id TEXT, message TEXT, image_path TEXT,
    category TEXT, txn_id TEXT, decision TEXT, confidence REAL, reason TEXT, policy_files TEXT,
    reply TEXT, review_status TEXT, steps TEXT)""")
con.commit()
con.close()


def write_reply(decision, reason):
    """Reply Agent: write a short, polite reply to the customer."""
    prompt = f"""You are a polite bank support agent. Write a short reply (3 to 5 simple sentences) to the customer.
Decision: {decision}
Reason: {reason}
Rules:
- approve or approved: say the dispute is approved. Refunds are credited within 7 working days (a fraud provisional credit within 3 working days).
- rejected: say politely that the dispute could not be approved and explain the reason.
- need_info: say exactly what information is needed (use the reason). The customer has 10 days to reply.
- escalate: say the case was sent to a human reviewer, who will reply within 2 working days.
- Do not promise anything that is not in these rules. Do not mention policy codes.
- End with: This is a synthetic educational system, not real banking advice."""
    return llm.invoke(prompt).content


def reply_node(state):
    reply = write_reply(state["decision"], state["reason"])
    return {"reply": reply, "steps": state["steps"] + ["Reply: written"]}


def audit_node(state):
    """Save the whole case in the audit log."""
    status = "waiting" if state["decision"] == "escalate" else "not_needed"
    con = sqlite3.connect(AGENT_DB)
    cur = con.execute(
        "INSERT INTO cases (created, customer_id, message, image_path, category, txn_id, decision, confidence, reason, policy_files, reply, review_status, steps) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (datetime.now().strftime("%Y-%m-%d %H:%M"), state["customer_id"], state["message"], state.get("image_path", ""),
         state["category"], state.get("txn_id", ""), state["decision"], state["confidence"], state["reason"],
         ", ".join(state.get("policy_files", [])), state["reply"], status, json.dumps(state["steps"])))
    con.commit()
    case_id = cur.lastrowid
    con.close()
    return {"case_id": case_id, "steps": state["steps"] + [f"Audit: saved as case {case_id}"]}


def finish_review(case_id, choice):
    """A human reviewer decides: choice is 'approved', 'rejected' or 'need_info'."""
    con = sqlite3.connect(AGENT_DB)
    con.row_factory = sqlite3.Row
    case = dict(con.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone())
    reply = write_reply(choice, "A human reviewer looked at the case. " + case["reason"])
    con.execute("UPDATE cases SET review_status = ?, decision = ?, reply = ? WHERE case_id = ?", (choice, choice, reply, case_id))
    con.commit()
    con.close()
    # long-term memory: remember the outcome, so future cases can see this customer's history
    if choice in ("approved", "rejected") and case["txn_id"]:
        bank = sqlite3.connect(f"{DATA}/database/bank.db")
        bank.execute("INSERT INTO disputes (customer_id, txn_id, dispute_date, reason, outcome) VALUES (?,?,?,?,?)",
                     (case["customer_id"], case["txn_id"], TODAY, case["category"], choice))
        bank.commit()
        bank.close()
    return reply

# ======================= n_graph =======================
def human_review_node(state):
    # the case waits in the review queue (see the audit step). A human decides later with finish_review().
    return {"steps": state["steps"] + ["Human review: case sent to the review queue"]}


g = StateGraph(CaseState)
g.add_node("supervisor", supervisor_node)
g.add_node("vision", vision_node)
g.add_node("investigator", investigator_node)
g.add_node("policy", policy_node)
g.add_node("risk", risk_node)
g.add_node("human_review", human_review_node)
g.add_node("reply", reply_node)
g.add_node("audit", audit_node)

g.set_entry_point("supervisor")
g.add_conditional_edges("supervisor", after_supervisor, {"vision": "vision", "investigator": "investigator", "policy": "policy"})
g.add_conditional_edges("vision", after_vision, {"investigator": "investigator", "policy": "policy"})
g.add_edge("investigator", "policy")
g.add_edge("policy", "risk")
g.add_conditional_edges("risk", after_risk, {"human_review": "human_review", "reply": "reply"})
g.add_edge("human_review", "reply")
g.add_edge("reply", "audit")
g.add_edge("audit", END)

graph = g.compile()


def run_case(customer_id, message, image_path=None):
    """Run one complaint through the whole agent team."""
    start = {"customer_id": customer_id, "message": message, "steps": []}
    if image_path:
        start["image_path"] = image_path
    return graph.invoke(start)

# ======================= a_pages =======================
# ======================= THE STREAMLIT PAGES =======================
page = st.sidebar.radio("Go to", ["Home", "Submit a Dispute", "Agent Trace", "Human Review Queue", "Audit Log", "Evaluation"])
st.sidebar.info(DISCLAIMER)


def show_decision(result):
    decision = result["decision"]
    if decision == "approve":
        st.success("Decision: APPROVED")
    elif decision == "need_info":
        st.warning("Decision: MORE INFORMATION NEEDED")
    else:
        st.error("Decision: SENT TO A HUMAN REVIEWER")


if page == "Home":
    st.title("DisputeDesk")
    st.caption(DISCLAIMER)
    st.write("A team of AI agents that handles card dispute complaints.")
    st.markdown("""
1. **Supervisor Agent** reads the complaint and decides who works next
2. **Vision Agent** reads the proof image (if there is one)
3. **Investigator Agent** checks the bank database with tools
4. **Policy Agent** searches the policy documents (agentic RAG)
5. **Risk Agent** decides: approve, ask for more information, or send to a human
6. **Reply Agent** writes the reply, and every step is saved in the audit log
""")

elif page == "Submit a Dispute":
    st.title("Submit a Dispute")
    st.caption(DISCLAIMER)
    customers = query("SELECT customer_id, name FROM customers ORDER BY customer_id")
    choice = st.selectbox("Customer", [f"{c['customer_id']} - {c['name']}" for c in customers])
    message = st.text_area("Describe the problem")
    image = st.file_uploader("Proof image (optional)", type=["png", "jpg", "jpeg"])

    if st.button("Submit dispute"):
        if not message.strip():
            st.error("Please type your complaint first.")
        else:
            image_path = None
            if image is not None:
                os.makedirs("uploads", exist_ok=True)
                image_path = f"uploads/{image.name}"
                with open(image_path, "wb") as f:
                    f.write(image.getbuffer())
            try:
                with st.spinner("The agents are working..."):
                    st.session_state["result"] = run_case(choice.split(" - ")[0], message, image_path)
            except Exception as e:
                st.error(f"Something went wrong (maybe an API problem): {str(e)[:200]}")

    result = st.session_state.get("result")
    if result:
        show_decision(result)
        st.write(f"**Category:** {result['category']}   |   **Transaction:** {result.get('txn_id') or 'not identified'}")
        if result.get("image_details"):
            st.write("**Details read from the image:**")
            st.json(result["image_details"])
        st.write("**Reason:**", result["reason"])
        st.write("**Reply to the customer:**")
        st.info(result["reply"])
        st.caption(f"Saved as case {result['case_id']}. Open the Agent Trace page to see every step.")

elif page == "Agent Trace":
    st.title("Agent Trace")
    st.caption(DISCLAIMER)
    result = st.session_state.get("result")
    if not result:
        st.info("Submit a dispute first.")
    else:
        st.write("**What each agent did, in order:**")
        st.code("\n".join(result["steps"]))
        with st.expander("Policy text found by the Policy Agent"):
            st.write("Files:", ", ".join(result.get("policy_files", [])))
            st.text(result.get("policy_text", ""))
        with st.expander("Evidence from the Investigator Agent"):
            st.text(result.get("evidence", "No investigation was needed."))
        st.write(f"**Confidence:** {result['confidence']}")

elif page == "Human Review Queue":
    st.title("Human Review Queue")
    st.caption(DISCLAIMER)
    con = sqlite3.connect(AGENT_DB)
    waiting = pd.read_sql("SELECT * FROM cases WHERE review_status = 'waiting' ORDER BY case_id", con)
    con.close()
    if waiting.empty:
        st.info("No cases are waiting for review.")
    else:
        case_id = st.selectbox("Case", list(waiting["case_id"]))
        case = waiting[waiting["case_id"] == case_id].iloc[0]
        st.write(f"**Customer:** {case['customer_id']}   |   **Category:** {case['category']}   |   **Transaction:** {case['txn_id']}")
        st.write("**Complaint:**", case["message"])
        st.write("**Why it was sent to a human:**", case["reason"])
        with st.expander("All steps"):
            st.code("\n".join(json.loads(case["steps"])))
        col1, col2, col3 = st.columns(3)
        choice = None
        if col1.button("Approve"):
            choice = "approved"
        if col2.button("Reject"):
            choice = "rejected"
        if col3.button("Ask for more information"):
            choice = "need_info"
        if choice:
            with st.spinner("Writing the final reply..."):
                reply = finish_review(int(case_id), choice)
            st.success(f"Case {case_id} saved as: {choice}")
            st.info(reply)

elif page == "Audit Log":
    st.title("Audit Log")
    st.caption(DISCLAIMER)
    con = sqlite3.connect(AGENT_DB)
    cases = pd.read_sql("SELECT * FROM cases ORDER BY case_id DESC", con)
    con.close()
    if cases.empty:
        st.info("No cases yet.")
    else:
        col1, col2 = st.columns(2)
        category = col1.selectbox("Category", ["all"] + sorted(cases["category"].unique()))
        decision = col2.selectbox("Decision", ["all"] + sorted(cases["decision"].unique()))
        if category != "all":
            cases = cases[cases["category"] == category]
        if decision != "all":
            cases = cases[cases["decision"] == decision]
        st.dataframe(cases[["case_id", "created", "customer_id", "category", "txn_id", "decision", "review_status", "reason"]])
        if not cases.empty:
            pick = st.selectbox("Open the full trace of case", list(cases["case_id"]))
            row = cases[cases["case_id"] == pick].iloc[0]
            st.code("\n".join(json.loads(row["steps"])))
            st.write("**Reply:**", row["reply"])

elif page == "Evaluation":
    st.title("Evaluation")
    st.caption(DISCLAIMER)
    if not os.path.exists("eval_results.csv"):
        st.info("Run notebook 05 first. It saves eval_results.csv.")
    else:
        results = pd.read_csv("eval_results.csv").fillna("")
        st.write(f"Cases tested: {len(results)}")
        st.write(results[["category_ok", "decision_ok", "txn_ok", "file_ok"]].mean().rename("accuracy"))
        st.dataframe(results)
