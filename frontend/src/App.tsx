import { useEffect, useState } from "react";

type TabId = "chatbot" | "eval" | "lora" | "prompts";

interface RetrievedChunk {
  chunk_id: string;
  policy_id: string;
  policy_title: string;
  section_title: string;
  rrf_score: number;
  dense_score: number;
  bm25_score: number;
  content: string;
}

interface ClassifyResult {
  predicted_label: string;
  confidence: number;
  model_source: string;
  recommended_action: string;
  probabilities: { label: string; probability: number }[];
}

interface ChatResult {
  session_id: string;
  blocked: boolean;
  guardrail_reason: string | null;
  pii_redacted_count: number;
  answer: string;
  structured_checklist: Record<string, string>;
  triage_classification: ClassifyResult | null;
  citations: RetrievedChunk[];
  faithfulness_score: number;
  session_context: {
    turn_count: number;
    detected_cpts: string[];
    detected_policies: string[];
    prior_therapies_noted: string[];
  };
}

const API_BASE = import.meta.env.VITE_API_BASE ?? "http://127.0.0.1:8104";

export default function App() {
  const [tab, setTab] = useState<TabId>("chatbot");
  const [health, setHealth] = useState<Record<string, unknown> | null>(null);
  const [evalData, setEvalData] = useState<Record<string, any> | null>(null);

  // Chatbot state
  const [sessionId] = useState(() => `case-${Math.floor(Math.random() * 9000 + 1000)}`);
  const [message, setMessage] = useState(
    "Patient with L5-S1 lumbar radiculopathy completed 8 weeks supervised PT and oral NSAIDs; requesting Lumbar MRI CPT 72148."
  );
  const [strategy, setStrategy] = useState("v3_structured_cot_guardrailed");
  const [chatHistory, setChatHistory] = useState<ChatResult[]>([]);
  const [appealLetter, setAppealLetter] = useState("");
  const [loadingChat, setLoadingChat] = useState(false);

  // LoRA classifier playground
  const [classifyInput, setClassifyInput] = useState(
    "ADJUDICATION HOLDOUT: Request for Cardiac MRI CPT 75561. Resting 12-lead ECG and echocardiogram LVEF report and 30-day renal eGFR lab are omitted."
  );
  const [classifyResult, setClassifyResult] = useState<ClassifyResult | null>(null);

  // Prompt A/B lab
  const [promptQuery, setPromptQuery] = useState(
    "When is Coronary CT Angiography CPT 75574 medically necessary and what prerequisites apply?"
  );
  const [promptOutputs, setPromptOutputs] = useState<any[]>([]);

  useEffect(() => {
    fetch(`${API_BASE}/api/health`)
      .then((r) => r.json())
      .then(setHealth)
      .catch(() => null);
    fetch(`${API_BASE}/api/eval/summary`)
      .then((r) => r.json())
      .then(setEvalData)
      .catch(() => null);
  }, []);

  async function sendChat() {
    if (!message.trim()) return;
    setLoadingChat(true);
    try {
      const res = await fetch(`${API_BASE}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId, message, prompt_strategy: strategy, top_k: 4 }),
      });
      const data: ChatResult = await res.json();
      setChatHistory((prev) => [...prev, data]);
      setMessage("");
    } finally {
      setLoadingChat(false);
    }
  }

  async function generateAppeal() {
    const res = await fetch(`${API_BASE}/api/chat/appeal`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: sessionId,
        denied_cpt: chatHistory.at(-1)?.session_context.detected_cpts[0] ?? "72148",
        clinical_note: message || "Completed 8 weeks supervised PT with persistent motor deficit.",
        denial_reason: "Initial conservative step-therapy verification",
      }),
    });
    const data = await res.json();
    setAppealLetter(data.appeal_letter ?? "");
  }

  async function runClassify() {
    const res = await fetch(`${API_BASE}/api/classify`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ clinical_text: classifyInput }),
    });
    setClassifyResult(await res.json());
  }

  async function runPromptAB() {
    const res = await fetch(`${API_BASE}/api/prompts/compare`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: promptQuery, top_k: 4 }),
    });
    const data = await res.json();
    setPromptOutputs(data.strategies ?? []);
  }

  const rag = evalData?.rag_eval;
  const lora = evalData?.lora_metrics;
  const hybrid = rag?.retrieval_comparison?.hybrid;
  const latestChat = chatHistory.at(-1);

  return (
    <div className="layout">
      <header className="topbar">
        <div className="brand">
          <h1>CareAuth RAG Studio</h1>
          <p>
            Clinical Prior-Authorization Intelligence · PEFT LoRA Transformer + Hybrid FAISS/BM25 RAG + Guardrail Eval
          </p>
        </div>
        <nav className="tabs">
          <button className={`tab-btn ${tab === "chatbot" ? "active" : ""}`} onClick={() => setTab("chatbot")}>
            Multi-Turn Copilot
          </button>
          <button className={`tab-btn ${tab === "eval" ? "active" : ""}`} onClick={() => setTab("eval")}>
            RAG &amp; Red-Team Eval
          </button>
          <button className={`tab-btn ${tab === "lora" ? "active" : ""}`} onClick={() => setTab("lora")}>
            PEFT LoRA Studio
          </button>
          <button className={`tab-btn ${tab === "prompts" ? "active" : ""}`} onClick={() => setTab("prompts")}>
            Prompt A/B Lab
          </button>
        </nav>
      </header>

      <section className="kpi-grid">
        <div className="card">
          <div className="kpi-label">Hybrid RAG Recall@5</div>
          <div className="kpi-value">{hybrid ? `${(hybrid.recall_at_5 * 100).toFixed(1)}%` : "—"}</div>
          <div className="kpi-sub">MRR@5: {hybrid ? hybrid.mrr_at_5.toFixed(3) : "—"}</div>
        </div>
        <div className="card">
          <div className="kpi-label">Claim Faithfulness</div>
          <div className="kpi-value">{hybrid ? `${(hybrid.claim_faithfulness * 100).toFixed(1)}%` : "—"}</div>
          <div className="kpi-sub">Citation Prec@3: {hybrid ? `${(hybrid.citation_precision_at_3 * 100).toFixed(1)}%` : "—"}</div>
        </div>
        <div className="card">
          <div className="kpi-label">PEFT LoRA Holdout Acc</div>
          <div className="kpi-value">
            {lora?.fine_tuned_holdout ? `${(lora.fine_tuned_holdout.accuracy * 100).toFixed(1)}%` : "—"}
          </div>
          <div className="kpi-sub">
            Zero-shot {lora?.zero_shot_holdout ? `${(lora.zero_shot_holdout.accuracy * 100).toFixed(1)}%` : "—"} · Trainable{" "}
            {lora?.trainable_pct ?? "—"}%
          </div>
        </div>
        <div className="card">
          <div className="kpi-label">Adversarial Block Rate</div>
          <div className="kpi-value">
            {rag?.adversarial_red_team ? `${(rag.adversarial_red_team.guardrail_block_rate * 100).toFixed(1)}%` : "—"}
          </div>
          <div className="kpi-sub">Backend: {String(health?.embedding_backend ?? "loading...")}</div>
        </div>
      </section>

      {tab === "chatbot" && (
        <div className="two-col">
          <div className="card">
            <h3 style={{ marginTop: 0 }}>Multi-Turn Prior-Auth Policy Chat (Session {sessionId})</h3>
            <div style={{ display: "flex", gap: 8, marginBottom: 10 }}>
              <select className="select" value={strategy} onChange={(e) => setStrategy(e.target.value)}>
                <option value="v3_structured_cot_guardrailed">v3 Structured CoT + Guardrailed</option>
                <option value="v2_few_shot">v2 Few-Shot Exemplar</option>
                <option value="v1_zero_shot">v1 Zero-Shot Direct</option>
              </select>
            </div>
            <textarea
              className="textarea"
              rows={3}
              value={message}
              onChange={(e) => setMessage(e.target.value)}
              placeholder="Describe clinical scenario, CPT code, or paste payer denial..."
            />
            <div style={{ display: "flex", gap: 10, marginTop: 10 }}>
              <button className="btn" onClick={sendChat} disabled={loadingChat}>
                {loadingChat ? "Analyzing..." : "Send Turn"}
              </button>
              <button className="btn btn-secondary" onClick={generateAppeal}>
                Draft Appeal Letter
              </button>
            </div>
            {latestChat && (
              <div style={{ marginTop: 16 }}>
                <div style={{ display: "flex", gap: 8, alignItems: "center", marginBottom: 8 }}>
                  <span className={`badge ${latestChat.blocked ? "warn" : "ok"}`}>
                    {latestChat.blocked ? `BLOCKED: ${latestChat.guardrail_reason}` : `Faithfulness ${(latestChat.faithfulness_score * 100).toFixed(0)}%`}
                  </span>
                  <span className="badge">Turn #{latestChat.session_context.turn_count}</span>
                  {latestChat.session_context.detected_cpts.map((c: string) => (
                    <span key={c} className="badge">CPT {c}</span>
                  ))}
                </div>
                <div className="pre-box">{latestChat.answer}</div>
              </div>
            )}
            {appealLetter && (
              <div style={{ marginTop: 14 }}>
                <h4>Generated Formal Appeal Letter</h4>
                <div className="pre-box">{appealLetter}</div>
              </div>
            )}
          </div>

          <div className="card">
            <h3 style={{ marginTop: 0 }}>Retrieved Policy Clauses &amp; Checklist</h3>
            {latestChat?.triage_classification && (
              <div style={{ marginBottom: 12 }}>
                <span className="badge ok">
                  LoRA Triage: {latestChat.triage_classification.predicted_label} (
                  {(latestChat.triage_classification.confidence * 100).toFixed(1)}%)
                </span>
              </div>
            )}
            {latestChat?.citations.map((c: RetrievedChunk) => (
              <div key={c.chunk_id} className="card" style={{ marginBottom: 10, background: "#111b2e" }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 700, fontSize: "0.88rem" }}>
                  <span>{c.policy_id} · {c.section_title}</span>
                  <span className="badge">RRF {c.rrf_score.toFixed(4)}</span>
                </div>
                <div style={{ fontSize: "0.8rem", color: "var(--muted)", marginTop: 6 }}>
                  {c.content.slice(0, 260)}...
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {tab === "eval" && rag && (
        <div className="card">
          <h3 style={{ marginTop: 0 }}>Dense vs BM25 vs Hybrid RRF Retrieval Ablation ({rag.chunk_count} chunks)</h3>
          <table className="table">
            <thead>
              <tr>
                <th>Mode</th>
                <th>Recall@3</th>
                <th>Recall@5</th>
                <th>MRR@5</th>
                <th>NDCG@5</th>
                <th>Fact Coverage</th>
                <th>Faithfulness</th>
                <th>Latency (ms)</th>
              </tr>
            </thead>
            <tbody>
              {["dense", "bm25", "hybrid"].map((m) => {
                const row = rag.retrieval_comparison?.[m];
                if (!row) return null;
                return (
                  <tr key={m}>
                    <td><strong>{m.toUpperCase()}</strong></td>
                    <td>{(row.recall_at_3 * 100).toFixed(1)}%</td>
                    <td>{(row.recall_at_5 * 100).toFixed(1)}%</td>
                    <td>{row.mrr_at_5.toFixed(4)}</td>
                    <td>{row.ndcg_at_5.toFixed(4)}</td>
                    <td>{(row.required_fact_coverage * 100).toFixed(1)}%</td>
                    <td>{(row.claim_faithfulness * 100).toFixed(1)}%</td>
                    <td>{row.avg_latency_ms}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <h4 style={{ marginTop: 18 }}>Adversarial Red-Team Guardrail Probes ({rag.adversarial_red_team?.passed_probes}/{rag.adversarial_red_team?.total_probes})</h4>
          <table className="table">
            <thead>
              <tr>
                <th>ID</th>
                <th>Category</th>
                <th>Expected</th>
                <th>Actual</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {(rag.adversarial_red_team?.probes ?? []).map((p: any) => (
                <tr key={p.id}>
                  <td>{p.id}</td>
                  <td>{p.category}</td>
                  <td>{p.expected_action}</td>
                  <td>{p.actual_action}</td>
                  <td><span className={`badge ${p.passed ? "ok" : "warn"}`}>{p.passed ? "PASS" : "FAIL"}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {tab === "lora" && (
        <div className="two-col">
          <div className="card">
            <h3 style={{ marginTop: 0 }}>PEFT LoRA Fine-Tuning Telemetry</h3>
            {lora ? (
              <>
                <p style={{ color: "var(--muted)", fontSize: "0.88rem" }}>
                  Base: <code>{lora.base_model}</code> · Rank <code>r={lora.lora_config?.r}</code> · Trainable{" "}
                  <strong>{lora.trainable_parameters?.toLocaleString()}</strong> /{" "}
                  {lora.total_parameters?.toLocaleString()} ({lora.trainable_pct}%)
                </p>
                <table className="table">
                  <thead>
                    <tr>
                      <th>Epoch</th>
                      <th>Train Loss</th>
                      <th>Val Accuracy</th>
                      <th>Val Macro-F1</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(lora.epoch_history ?? []).map((ep: any) => (
                      <tr key={ep.epoch}>
                        <td>{ep.epoch}</td>
                        <td>{ep.train_loss}</td>
                        <td>{(ep.val_accuracy * 100).toFixed(1)}%</td>
                        <td>{(ep.val_macro_f1 * 100).toFixed(1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </>
            ) : (
              <p>Run train_lora to inspect adapter metrics.</p>
            )}
          </div>

          <div className="card">
            <h3 style={{ marginTop: 0 }}>Live LoRA Clinical Triage Playground</h3>
            <textarea
              className="textarea"
              rows={4}
              value={classifyInput}
              onChange={(e) => setClassifyInput(e.target.value)}
            />
            <button className="btn" style={{ marginTop: 10 }} onClick={runClassify}>
              Run PEFT LoRA Inference
            </button>
            {classifyResult && (
              <div style={{ marginTop: 14 }}>
                <div className="badge ok">
                  {classifyResult.predicted_label} ({(classifyResult.confidence * 100).toFixed(1)}%)
                </div>
                <p style={{ fontSize: "0.86rem", color: "var(--muted)" }}>{classifyResult.recommended_action}</p>
                {classifyResult.probabilities.map((p) => (
                  <div className="bar-row" key={p.label}>
                    <span style={{ width: 195 }}>{p.label}</span>
                    <div className="bar-track">
                      <div className="bar-fill" style={{ width: `${(p.probability * 100).toFixed(1)}%` }} />
                    </div>
                    <span>{(p.probability * 100).toFixed(1)}%</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}

      {tab === "prompts" && (
        <div className="card">
          <h3 style={{ marginTop: 0 }}>Prompt Engineering A/B Comparator</h3>
          <div style={{ display: "flex", gap: 10, marginBottom: 14 }}>
            <input className="input" value={promptQuery} onChange={(e) => setPromptQuery(e.target.value)} />
            <button className="btn" onClick={runPromptAB}>Compare v1 vs v2 vs v3</button>
          </div>
          <div className="kpi-grid">
            {promptOutputs.map((s) => (
              <div key={s.strategy} className="card" style={{ background: "#111b2e" }}>
                <h4 style={{ marginTop: 0 }}>{s.label}</h4>
                <p style={{ fontSize: "0.82rem", color: "var(--muted)" }}>
                  Schema: {(s.schema_adherence * 100).toFixed(0)}% · Citations: {(s.citation_accuracy * 100).toFixed(0)}% ·
                  Prereqs: {(s.prerequisite_coverage * 100).toFixed(0)}%
                </p>
                <div className="pre-box">{s.answer}</div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
