import { useState } from "react";

const API = "http://localhost:8000";

export default function Live({ onBack }: { onBack: () => void }) {
  const [q, setQ] = useState("");

  async function submit() {
    if (!q.trim()) return;
    await fetch(`${API}/api/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: q }),
    });
    setQ("");
  }

  return (
    <div style={styles.wrap}>
      <div style={styles.top}>
        <button style={styles.back} onClick={onBack}>Back</button>
        <div style={styles.h1}>Altnair SightQuery</div>
        <div style={styles.mode}>Live</div>
      </div>

      <div style={styles.stage}>
        <img style={styles.feed} src={`${API}/api/live/stream`} />
        <div style={styles.hud}>
          <input
            style={styles.input}
            value={q}
            placeholder="Ask: tell me what you see | what have you detected | track people | face tracking ..."
            onChange={(e) => setQ(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && submit()}
          />
          <button style={styles.go} onClick={submit}>Run</button>
        </div>
      </div>
    </div>
  );
}

const styles: Record<string, any> = {
  wrap: { minHeight: "100vh", background: "#0b0d10", color: "#fff", padding: 18, fontFamily: "system-ui" },
  top: { display: "flex", alignItems: "center", gap: 12, marginBottom: 12 },
  back: { background: "transparent", color: "#fff", border: "1px solid rgba(255,255,255,0.15)", borderRadius: 12, padding: "8px 12px", cursor: "pointer" },
  h1: { fontSize: 18, fontWeight: 700 },
  mode: { marginLeft: "auto", opacity: 0.75, fontSize: 14 },
  stage: { position: "relative", borderRadius: 18, overflow: "hidden", border: "1px solid rgba(255,255,255,0.12)" },
  feed: { width: "100%", display: "block" },
  hud: { position: "absolute", left: 14, right: 14, bottom: 14, display: "flex", gap: 10 },
  input: { flex: 1, borderRadius: 14, border: "1px solid rgba(255,255,255,0.14)", background: "rgba(0,0,0,0.45)", color: "#fff", padding: "12px 14px", outline: "none" },
  go: { borderRadius: 14, border: "1px solid rgba(255,255,255,0.14)", background: "rgba(255,255,255,0.10)", color: "#fff", padding: "12px 16px", cursor: "pointer" },
};