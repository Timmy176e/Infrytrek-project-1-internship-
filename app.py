import os
import json
import pickle
import asyncio

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import streamlit as st
import joblib
import requests

import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="Infyntrek Workflow Orchestrator", layout="wide")

# ----------------------------------------------------------------------
# Loaders
# ----------------------------------------------------------------------

@st.cache_data
def load_json(path):
    with open(path) as f:
        return json.load(f)

@st.cache_data
def load_tasks():
    return pd.DataFrame(load_json("tasks.json"))

@st.cache_data
def load_embeddings():
    return np.load("embeddings.npy")

@st.cache_resource
def load_sentence_model():
    return SentenceTransformer("all-distilroberta-v1")

class GCNEncoder(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels=64, out_channels=32):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        return x

@st.cache_resource
def load_gcn(in_dim):
    model = GCNEncoder(in_channels=in_dim)
    model.load_state_dict(torch.load("gcn_model.pt", map_location="cpu"))
    model.eval()
    return model

@st.cache_resource
def load_classifiers():
    pca = joblib.load("pca.joblib")
    type_clf = joblib.load("type_clf.joblib")
    priority_clf = joblib.load("priority_clf.joblib")
    return pca, type_clf, priority_clf

def extract_pair(e):
    if isinstance(e, dict):
        for a_key, b_key in [("source", "target"), ("from", "to"), ("u", "v"), ("a", "b")]:
            if a_key in e and b_key in e:
                return int(e[a_key]), int(e[b_key])
        vals = list(e.values())
        return int(vals[0]), int(vals[1])
    return int(e[0]), int(e[1])

def normalize_edges(raw_edges, n_tasks):
    pairs = [extract_pair(e) for e in raw_edges]
    if not pairs:
        return pairs
    max_val = max(max(p) for p in pairs)
    if max_val >= n_tasks:
        pairs = [(a - 1, b - 1) for a, b in pairs]
    return pairs
tasks_df = load_tasks()
embeddings = load_embeddings()
raw_edges = load_json("graph_edges.json")
edges = normalize_edges(raw_edges, len(tasks_df))
agent_conversation = load_json("agent_conversation.json")
rl_comparison = load_json("rl_comparison.json")
classifier_results = load_json("classifier_results.json")

sentence_model = load_sentence_model()
gcn_model = load_gcn(embeddings.shape[1])
pca, type_clf, priority_clf = load_classifiers()

EFFORT_MAP = {"High": 3, "Medium": 2, "Low": 1}
TYPE_TO_LABEL = {
    "Frontend": "review:frontend",
    "Backend": "review:backend",
    "QA": "review:qa",
    "DevOps": "review:devops",
    "Docs": "review:docs",
}
GITHUB_REPO = "Timmy176e/Infrytrek-project-1-internship-"

# ----------------------------------------------------------------------
# Header / static KPI row
# ----------------------------------------------------------------------

st.title("Autonomous AI Multi-Agent Workflow Orchestrator")
st.caption("Infyntrek Systems — Project 1 internship build")

c1, c2, c3, c4 = st.columns(4)
c1.markdown(f"**Tasks**\n\n### {len(tasks_df)}")
c2.markdown(f"**Dependency edges**\n\n### {len(edges)}")
c3.markdown(f"**Agent turns (saved run)**\n\n### {len(agent_conversation)}")
c4.markdown(f"**GitHub issues filed**\n\n### {len(tasks_df)}")

st.divider()

# ----------------------------------------------------------------------
# Dependency graph (static)
# ----------------------------------------------------------------------

st.subheader("Task dependency graph")
G = nx.DiGraph()
G.add_nodes_from(range(len(tasks_df)))
G.add_edges_from(edges)

fig, ax = plt.subplots(figsize=(8, 6))
pos = nx.spring_layout(G, seed=42)
labels = {i: f"{i+1}" for i in G.nodes}
nx.draw(G, pos, ax=ax, with_labels=True, labels=labels, node_color="#9ecae1",
        node_size=600, font_size=9, arrows=True, edge_color="#666")
st.pyplot(fig)

with st.expander("Task list"):
    st.dataframe(tasks_df[["task_id", "title", "type", "priority"]], use_container_width=True)

st.divider()

# ----------------------------------------------------------------------
# Saved agent conversation replay (static)
# ----------------------------------------------------------------------

st.subheader("Agent negotiation (saved run)")
for msg in agent_conversation:
    role = msg.get("source", "agent")
    with st.chat_message("assistant" if role != "user" else "user"):
        st.markdown(f"**{role}**")
        st.write(msg.get("content", ""))

st.divider()

# ----------------------------------------------------------------------
# RL comparison (static)
# ----------------------------------------------------------------------

def get_loads(entry):
    if isinstance(entry, dict):
        return entry.get("loads", list(entry.values())[0])
    return entry

st.subheader("Workload balancing: learned policy vs round-robin vs random")
rl_fig = go.Figure()
rl_rows = []
for name, entry in rl_comparison.items():
    loads = get_loads(entry)
    rl_fig.add_trace(go.Bar(name=name, x=[f"Worker {i+1}" for i in range(len(loads))], y=loads))
    variance = entry.get("variance") if isinstance(entry, dict) and "variance" in entry else float(np.var(loads))
    row = {"policy": name, "variance": variance}
    row.update({f"worker_{i+1}": l for i, l in enumerate(loads)})
    rl_rows.append(row)
rl_fig.update_layout(barmode="group")
st.plotly_chart(rl_fig, use_container_width=True)
st.table(pd.DataFrame(rl_rows).set_index("policy"))
st.divider()

# ----------------------------------------------------------------------
# Classifier accuracy (static)
# ----------------------------------------------------------------------

st.subheader("Classifier accuracy: task type vs priority")
clf_fig = go.Figure(data=[go.Bar(
    x=list(classifier_results.keys()),
    y=list(classifier_results.values()),
)])
st.plotly_chart(clf_fig, use_container_width=True)
st.caption("Priority sits at the majority-class baseline — an honest finding that priority isn't predictable from task text alone, not a bug.")

st.divider()

# ----------------------------------------------------------------------
# 🧪 Test It Yourself — the live section
# ----------------------------------------------------------------------

st.header("🧪 Test It Yourself")
st.caption("Type a brand-new task below. Everything after this point runs live, on the spot — nothing here is pre-computed.")

with st.form("new_task_form"):
    new_title = st.text_input("Task title", "Add password reset flow")
    new_desc = st.text_area(
        "Task description",
        "Allow users to reset their password via an emailed reset link with a 1-hour expiry.",
        height=100,
    )
    submitted = st.form_submit_button("Analyze Task")

if submitted:
    with st.spinner("Embedding, scoring dependencies, classifying, and balancing load..."):
        # 1. Live embedding
        new_emb = sentence_model.encode([f"{new_title}. {new_desc}"])[0]

        # 2. Cosine similarity vs existing tasks
        sims = embeddings @ new_emb / (
            np.linalg.norm(embeddings, axis=1) * np.linalg.norm(new_emb) + 1e-9
        )
        top_idx = np.argsort(-sims)[:3]

        # 3. Extend the graph with a 16th node, add similarity edges (threshold 0.45)
        new_node = len(tasks_df)
        extra_edges = [(new_node, int(i)) for i in range(len(tasks_df)) if sims[i] > 0.45]
        extended_edges = edges + extra_edges
        # both directions, for message passing
        edge_index_list = extended_edges + [(b, a) for a, b in extended_edges]
        edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
        if edge_index.numel() == 0:
            edge_index = torch.empty((2, 0), dtype=torch.long)

        x = torch.tensor(np.vstack([embeddings, new_emb]), dtype=torch.float)

        with torch.no_grad():
            z = gcn_model(x, edge_index)
            new_z = z[new_node]
            dep_scores = torch.sigmoid(new_z @ z[:new_node].T).numpy()

        predicted_deps = [
            (int(i), float(dep_scores[i])) for i in range(len(tasks_df)) if dep_scores[i] > 0.5
        ]
        predicted_deps.sort(key=lambda t: -t[1])

        # 4. Classification (PCA -> SVC)
        reduced = pca.transform(new_emb.reshape(1, -1))
        pred_type = type_clf.predict(reduced)[0]
        pred_priority = priority_clf.predict(reduced)[0]
        type_conf = float(max(type_clf.predict_proba(reduced)[0]))
        priority_conf = float(max(priority_clf.predict_proba(reduced)[0]))

        # 5. Live Q-learning retrain (15 existing + new task)
        efforts = [EFFORT_MAP.get(p, 2) for p in tasks_df["priority"]] + [EFFORT_MAP.get(pred_priority, 2)]

        def train_qtable(efforts, n_workers=3, episodes=1500, alpha=0.1, gamma=0.9,
                          eps_start=1.0, eps_floor=0.05, eps_decay=0.995):
            q = {}
            eps = eps_start
            for _ in range(episodes):
                loads = [0] * n_workers
                order = list(range(len(efforts)))
                np.random.shuffle(order)
                for idx in order:
                    state = tuple(loads)
                    if np.random.random() < eps:
                        action = np.random.randint(n_workers)
                    else:
                        qs = [q.get((state, a), 0.0) for a in range(n_workers)]
                        action = int(np.argmax(qs))
                    new_loads = loads.copy()
                    new_loads[action] += efforts[idx]
                    reward = -np.var(new_loads)
                    next_state = tuple(new_loads)
                    best_next = max(q.get((next_state, a), 0.0) for a in range(n_workers))
                    old_q = q.get((state, action), 0.0)
                    q[(state, action)] = old_q + alpha * (reward + gamma * best_next - old_q)
                    loads = new_loads
                eps = max(eps_floor, eps * eps_decay)
            return q

        def greedy_assign(efforts, q, n_workers=3):
            loads = [0] * n_workers
            assignment = []
            for e in efforts:
                state = tuple(loads)
                qs = [q.get((state, a), 0.0) for a in range(n_workers)]
                action = int(np.argmax(qs))
                loads[action] += e
                assignment.append(action)
            return assignment, loads

        q_live = train_qtable(efforts)
        assignment, final_loads = greedy_assign(efforts, q_live)
        new_task_worker = assignment[-1]

        st.session_state["analysis"] = {
            "title": new_title,
            "desc": new_desc,
            "top_similar": [(tasks_df.iloc[int(i)]["title"], float(sims[i])) for i in top_idx],
            "predicted_deps": [(tasks_df.iloc[i]["title"], score) for i, score in predicted_deps],
            "pred_type": pred_type,
            "type_conf": type_conf,
            "pred_priority": pred_priority,
            "priority_conf": priority_conf,
            "worker": new_task_worker + 1,
            "final_loads": final_loads,
        }
        # new analysis invalidates any previous live agent run / issue creation
        st.session_state.pop("live_conversation", None)
        st.session_state.pop("issue_created", None)

# Render persisted analysis (survives reruns from the buttons below)
if "analysis" in st.session_state:
    a = st.session_state["analysis"]
    st.success(f"Analysis for: **{a['title']}**")

    colA, colB = st.columns(2)
    with colA:
        st.markdown("**Most similar existing tasks**")
        for title, score in a["top_similar"]:
            st.write(f"- {title} (similarity {score:.2f})")

        st.markdown("**GNN-predicted dependencies** (score > 0.5)")
        if a["predicted_deps"]:
            for title, score in a["predicted_deps"]:
                st.write(f"- depends on: {title} (score {score:.2f})")
        else:
            st.write("- none flagged above threshold")

    with colB:
        st.markdown(f"**Predicted type:** {a['pred_type']} ({a['type_conf']*100:.0f}% confidence)")
        st.markdown(f"**Predicted priority:** {a['pred_priority']} ({a['priority_conf']*100:.0f}% confidence)")
        st.markdown(f"**Assigned to:** Worker {a['worker']}")
        st.markdown(f"**Resulting worker loads:** {a['final_loads']}")

    st.divider()
    st.markdown("### Run it through the real agents")
    st.warning("Uses your live Gemini quota (free tier: 20 requests/day per model). Each click costs ~3 calls.")

    if st.button("🤖 Run Live Agent Negotiation"):
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            st.error("GEMINI_API_KEY not found in the environment. Run the env-var cell in the notebook, then relaunch Streamlit.")
        else:
            with st.spinner("scoping_agent -> coding_agent -> qa_agent negotiating..."):
                from autogen_agentchat.agents import AssistantAgent
                from autogen_agentchat.teams import RoundRobinGroupChat
                from autogen_agentchat.conditions import TextMentionTermination, MaxMessageTermination
                from autogen_ext.models.openai import OpenAIChatCompletionClient

                model_client = OpenAIChatCompletionClient(
                    model="gemini-flash-lite-latest",
                    api_key=api_key,
                    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                    model_info={
                        "vision": True, "function_calling": True,
                        "json_output": True, "family": "unknown", "structured_output": True,
                    },
                    max_tokens=2048,
                )
                scoping_agent = AssistantAgent(
                    "scoping_agent", model_client=model_client,
                    system_message="You break a task into 3-5 short subtasks as bullet points. Under 100 words.",
                )
                coding_agent = AssistantAgent(
                    "coding_agent", model_client=model_client,
                    system_message="You outline a short implementation plan as bullet points. Under 120 words, no full code.",
                )
                qa_agent = AssistantAgent(
                    "qa_agent", model_client=model_client,
                    system_message=(
                        "You review the plan for gaps. If solid, reply briefly ending in APPROVE. "
                        "If not, list what's missing and end with REVISE. Under 100 words."
                    ),
                )
                team = RoundRobinGroupChat(
                    [scoping_agent, coding_agent, qa_agent],
                    termination_condition=TextMentionTermination("APPROVE") | MaxMessageTermination(max_messages=9),
                )
                task_text = f"{a['title']}: {a['desc']}"
                result = asyncio.run(team.run(task=task_text))
                st.session_state["live_conversation"] = [
                    {"source": m.source, "content": m.content} for m in result.messages
                ]

    if "live_conversation" in st.session_state:
        st.markdown("**Live negotiation result:**")
        for msg in st.session_state["live_conversation"]:
            with st.chat_message("assistant"):
                st.markdown(f"**{msg['source']}**")
                st.write(msg["content"])

    st.divider()
    st.markdown("### File it for review")
    if st.button("📬 Create GitHub Issue"):
        token = os.environ.get("GITHUB_TOKEN")
        if not token:
            st.error("GITHUB_TOKEN not found in the environment. Run the env-var cell in the notebook, then relaunch Streamlit.")
        else:
            label = TYPE_TO_LABEL.get(a["pred_type"], "review:general")
            url = f"https://api.github.com/repos/{GITHUB_REPO}/issues"
            headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
            payload = {
                "title": a["title"],
                "body": f"{a['desc']}\n\n_Auto-filed by the live dashboard. Predicted priority: {a['pred_priority']}._",
                "labels": [label],
            }
            r = requests.post(url, headers=headers, json=payload)
            if r.status_code == 201:
                issue = r.json()
                st.session_state["issue_created"] = issue["html_url"]
            else:
                st.error(f"GitHub API returned {r.status_code}: {r.text}")

    if "issue_created" in st.session_state:
        st.success(f"Issue created: {st.session_state['issue_created']}")
