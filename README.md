# DisputeDesk: multi-agent, multimodal dispute resolution (educational)

Educational project. All data is synthetic. This is not real banking advice.

## Setup
1. `pip install -r requirements.txt`
2. Get a free key at https://console.groq.com/keys
3. Copy `.env.example` to `.env` and paste your key
4. Put the dataset folder here and rename it to `data`

```
project/
  data/              (database, policies, proof_images, test_complaints.csv, policy_questions.csv)
  00_explore_data.ipynb ... 05_evaluation.ipynb
  app.py
  .env
```

## Order
| Notebook | What you do |
|---|---|
| 00_explore_data | Look at the four datasets |
| 01_tools | Write the 5 tools and test them without an LLM |
| 02_vision_agent | Read images with Qwen on Groq |
| 03_policy_rag | Build and save the Chroma index, make the search agentic |
| 04_agent_team | Build all agents and connect them with LangGraph |
| 05_evaluation | Test the team on the 30 labelled complaints |

Then run the app: `streamlit run app.py`

## Models (Groq)
- Text and tool calling: `openai/gpt-oss-20b` (you can try `openai/gpt-oss-120b`)
- Images: `qwen/qwen3.8-27b`

Model names change. If a name stops working, check https://console.groq.com/docs/models

## Free API limits
Every case uses about 8 to 12 LLM calls. If you see rate limit errors, run fewer cases (change `N` in notebook 05) and wait a minute.

## Notes
- `agent.db` is the audit log. `chroma_db/` is the saved policy index. Both are created for you.
- When a human approves or rejects a case in the app, the outcome is added to the `disputes` table in `data/database/bank.db` (long-term memory).
