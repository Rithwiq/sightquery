import { useMemo, useState } from "react";

const API = "http://localhost:8000";

export default function Video({
  onBack,
  videoId,
  setVideoId,
}: {
  onBack: () => void;
  videoId: string | null;
  setVideoId: (id: string | null) => void;
}) {
  const [q, setQ] = useState("");
  const src = useMemo(() => (videoId ? `${API}/api/video/stream/${videoId}` : ""), [videoId]);

  async function upload(file: File) {
    const form = new FormData();
    form.append("file", file);
    const res = await fetch(`${API}/api/video/upload`, { method: "POST", body: form });
    const json = await res.json();
    if (json.ok) setVideoId(json.id);
  }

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
        <div style={styles.mode}>Run Video</div>
      </div>

      <div style={styles.panel}>
        <input
          type="file"
          accept="video/*"
          onChange={(e) => e.target.files?.[0] && upload(e.target.files[0])}
        />
      </div>

      {videoId && (
        <div style={styles.stage}>
          <img style={styles.feed} src={src} />
          <div style={styles.hud}>
            <input
              style={styles.input}
              value={q}
              placeholder="Ask: tell me what you see | show detections | track people | events ..."
              onChange={(e) => setQ(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && submit()}
            />
            <button style={styles.go} onClick={submit}>Run</button>
          </div>
        </div>
      )}

      {!videoId && <div style={styles.hint}>Upload a video to start processing.</div>}
    </div>
  );
}

const styles: Record<string, any> = {
  wrap: { minHeight: "100vh", background: "#0b0d10", color: "#fff", padding: 18, fontFamily: "system-ui" },
  top: { display: "flex", alignItems: "center", gap: 12, marginBottom: 12 },
  back: { background: "transparent", color: "#fff", border: "1px solid rgba(255,255,255,0.15)", borderRadius: 12, padding: "8px 12px", cursor: "pointer" },
  h1: { fontSize: 18, fontWeight: 700 },
  mode: { marginLeft: "auto", opacity: 0.75, fontSize: 14 },
  panel: { padding: 12, border: "1px solid rgba(255,255,255,0.12)", borderRadius: 16, background: "rgba(255,255,255,0.04)", marginBottom: 12 },
  stage: { position: "relative", borderRadius: 18, overflow: "hidden", border: "1px solid rgba(255,255,255,0.12)" },
  feed: { width: "100%", display: "block" },
  hud: { position: "absolute", left: 14, right: 14, bottom: 14, display: "flex", gap: 10 },
  input: { flex: 1, borderRadius: 14, border: "1px solid rgba(255,255,255,0.14)", background: "rgba(0,0,0,0.45)", color: "#fff", padding: "12px 14px", outline: "none" },
  go: { borderRadius: 14, border: "1px solid rgba(255,255,255,0.14)", background: "rgba(255,255,255,0.10)", color: "#fff", padding: "12px 16px", cursor: "pointer" },
  hint: { opacity: 0.7, marginTop: 10 },
};