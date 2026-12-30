# TicketSense: an LLM order desk for Kartly

**Kartikay Saini** · AI Forward Deployed Engineering, Capstone 1

TicketSense reads a customer message, labels its intent, resolves routine order tickets with a tool-using agent, and checks every reply against the order records before it is sent. When anything is uncertain, a person takes over.

**Live API:** [https://ticketsense-capstone1-m3gx.onrender.com/docs](https://ticketsense-capstone1-m3gx.onrender.com/docs) (free server: the first request after a quiet spell can take about a minute)

## Results

| Check | Target | Result |
|---|---|---|
| Intent accuracy on TEST (60 tickets) | ≥ 0.85 | 1.000 |
| Agent action accuracy (32 tickets) | ≥ 0.80 | 0.906 |
| Unverified facts sent | 0 | 0 |
| Policy violations | 0 | 0 |
| Cost per 1,000 tickets labelled | both models | $0.127 (20B) · $0.248 (120B) |
| API tests | 5 / 5 | 5 / 5 |

TEST comes from the same public dataset as the prompt examples, so real customer messages will be harder.

## How it works

```
message → classify intent → agent (looks up the order, acts) → verify reply → customer
                 └── unsure, invalid or out of scope ──┴── check failed ──→ human
```

- **Classifier:** `gpt-oss-20b` with a few-shot prompt and a strict Pydantic output contract.
- **Agent:** `gpt-oss-120b`, six tools, at most six steps. As an addition to the brief, `cancel_order` is refused unless the classified intent is a cancellation.
- **Verification:** order ids, tracking ids, dates and amounts must come from tool results; cancellations and refunds are checked against policy in code.
- **Known limit:** a wrong status word (such as "delivered" for a shipped order) is not detected.

## Run the notebook

Open `ReferenceNotebookForProject.ipynb` in Colab, add `GROQ_API_KEY` under Secrets with notebook access on, then choose **Run all**. The outputs of a live run are already saved in the file.

## Run the API locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export GROQ_API_KEY=your_key
uvicorn main:app --reload
```

Open http://127.0.0.1:8000/docs and try `POST /tickets`:

```json
{"ticket_id": "T-001", "text": "Where is my order KRT-135753? Please track it."}
```

`GET /healthz` returns `{"status": "ok"}`. The demo API restores the sample orders before each ticket and limits requests to protect the Groq quota.
