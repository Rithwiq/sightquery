import { useState } from "react";
import Launcher from "./pages/Launcher";
import Live from "./pages/Live";
import Video from "./pages/Video";

type Page = "launcher" | "live" | "video";

export default function App() {
  const [page, setPage] = useState<Page>("launcher");
  const [videoId, setVideoId] = useState<string | null>(null);

  if (page === "live") return <Live onBack={() => setPage("launcher")} />;
  if (page === "video") return <Video onBack={() => setPage("launcher")} videoId={videoId} setVideoId={setVideoId} />;

  return (
    <Launcher
      onLive={() => setPage("live")}
      onVideo={() => setPage("video")}
    />
  );
}