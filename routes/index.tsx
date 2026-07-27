import { createFileRoute } from "@tanstack/react-router";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "Smart City — Traffic Intelligence VMS" },
      {
        name: "description",
        content:
          "Edge AI traffic control room: congestion monitoring, traffic-light abnormality detection, accident alerts, ANPR, traffic analysis, and rapid emergency dispatch.",
      },
      { property: "og:title", content: "Smart City — Traffic Intelligence VMS" },
      {
        property: "og:description",
        content:
          "Edge AI traffic control room: congestion, signals, accidents, ANPR, analytics, and emergency response.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: Index,
});

function Index() {
  return (
    <iframe
      src="/traffic.html"
      title="Smart City Traffic Intelligence VMS"
      style={{
        position: "fixed",
        inset: 0,
        width: "100%",
        height: "100%",
        border: "none",
      }}
    />
  );
}
