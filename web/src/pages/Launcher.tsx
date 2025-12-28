export default function Launcher({ onLive, onVideo }: { onLive: () => void; onVideo: () => void }) {
    return (
      <div style={styles.wrap}>
        <div style={styles.card}>
          <div style={styles.brand}>Altnair</div>
          <div style={styles.title}>SightQuery</div>
          <div style={styles.sub}>Minimal vision inference. Local-first. Two modes.</div>
  
          <div style={styles.grid}>
            <button style={styles.tile} onClick={onLive}>
              <div style={styles.tileTitle}>Live</div>
              <div style={styles.tileSub}>Webcam / attached camera / relayed feed</div>
            </button>
  
            <button style={styles.tile} onClick={onVideo}>
              <div style={styles.tileTitle}>Run Video</div>
              <div style={styles.tileSub}>Upload a file and analyze frame-by-frame</div>
            </button>
          </div>
  
          <div style={styles.footer}>Local UI · FastAPI backend · YOLO + rules + tracking</div>
        </div>
      </div>
    );
  }
  
  const styles: Record<string, any> = {
    wrap: {
      minHeight: "100vh",
      display: "grid",
      placeItems: "center",
      background: "#0b0d10",
      color: "#fff",
      fontFamily: "ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial",
      padding: 24,
    },
    card: {
      width: "min(920px, 100%)",
      background: "rgba(255,255,255,0.04)",
      border: "1px solid rgba(255,255,255,0.10)",
      borderRadius: 24,
      padding: 28,
      boxShadow: "0 20px 60px rgba(0,0,0,0.50)",
    },
    brand: { opacity: 0.9, letterSpacing: 1.2, fontSize: 14, textTransform: "uppercase" },
    title: { fontSize: 42, fontWeight: 700, marginTop: 6 },
    sub: { opacity: 0.75, marginTop: 6, fontSize: 16 },
    grid: { display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16, marginTop: 22 },
    tile: {
      textAlign: "left",
      background: "rgba(255,255,255,0.06)",
      border: "1px solid rgba(255,255,255,0.10)",
      borderRadius: 18,
      padding: 18,
      cursor: "pointer",
    },
    tileTitle: { fontSize: 18, fontWeight: 650 },
    tileSub: { opacity: 0.75, marginTop: 6, lineHeight: 1.4 },
    footer: { opacity: 0.6, marginTop: 18, fontSize: 13 },
  };