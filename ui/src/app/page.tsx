"use client";

import { FormEvent, useEffect, useRef, useState } from "react";

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type DemoUser = {
  username: string;
  displayName: string;
  role: string;
  matters: string[];
};

type MeResponse = {
  username: string;
  display_name: string;
  role: string;
  matters: string[];
  accessible_collections: string[];
  can_access_sql_rag: boolean;
  sql_accessible_tables: string[];
};

type Source = {
  source_document: string;
  section_title: string;
  collection: string;
};

type ChatResponse = {
  answer: string;
  sources: Source[];
  retrieval_type: "hybrid_rag" | "sql_rag";
  role: string;
  access_status: "ok" | "role_restricted" | "no_accessible_results";
};

type Message = {
  id: number;
  question: string;
  response: ChatResponse;
};

const DEMO_USERS: DemoUser[] = [
  { username: "gc.sharma", displayName: "General Counsel", role: "general_counsel", matters: ["*"] },
  { username: "adv.rao", displayName: "Corporate Counsel - Falcon", role: "corporate_counsel", matters: ["MTR-017"] },
  { username: "adv.nair", displayName: "Corporate Counsel - Meridian", role: "corporate_counsel", matters: ["MTR-031"] },
  { username: "adv.khan", displayName: "Litigation Counsel", role: "litigation_counsel", matters: ["MTR-031", "MTR-044"] },
  { username: "adv.iyer", displayName: "Litigation Counsel - NovaGen", role: "litigation_counsel", matters: ["MTR-044"] },
  { username: "comp.deshpande", displayName: "Compliance Officer - Harbor", role: "compliance_officer", matters: ["MTR-023"] },
  { username: "comp.bose", displayName: "Compliance Officer", role: "compliance_officer", matters: [] },
  { username: "para.sneha", displayName: "Paralegal - Falcon", role: "paralegal", matters: ["MTR-017"] },
];

function roleLabel(role: string) {
  return role.replaceAll("_", " ");
}

// One card per document, listing each cited section once.
function groupSources(sources: Source[]) {
  const groups = new Map<string, { source_document: string; collection: string; sections: string[] }>();
  for (const source of sources) {
    const group = groups.get(source.source_document) ?? {
      source_document: source.source_document,
      collection: source.collection,
      sections: [],
    };
    if (!group.sections.includes(source.section_title)) group.sections.push(source.section_title);
    groups.set(source.source_document, group);
  }
  return [...groups.values()];
}

export default function Home() {
  const [token, setToken] = useState("");
  const [me, setMe] = useState<MeResponse | null>(null);
  const [loggingIn, setLoggingIn] = useState(false);
  const [loginError, setLoginError] = useState("");
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [chatError, setChatError] = useState("");
  const [sending, setSending] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const savedToken = window.localStorage.getItem("counselbot_token");
    if (savedToken) setToken(savedToken);
  }, []);

  useEffect(() => {
    if (!token) {
      setMe(null);
      return;
    }

    fetch(`${API_URL}/me`, {
      headers: { Authorization: `Bearer ${token}` },
    })
      .then(async (response) => {
        if (!response.ok) throw new Error("Session expired");
        return response.json() as Promise<MeResponse>;
      })
      .then(setMe)
      .catch(() => {
        window.localStorage.removeItem("counselbot_token");
        setToken("");
      });
  }, [token]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, sending]);

  async function login(user: DemoUser) {
    setLoggingIn(true);
    setLoginError("");
    try {
      const response = await fetch(`${API_URL}/login`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: user.username, password: "demo@123" }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail ?? "Login failed");
      window.localStorage.setItem("counselbot_token", data.token);
      setToken(data.token);
      setMessages([]);
    } catch (error) {
      setLoginError(error instanceof Error ? error.message : "Login failed");
    } finally {
      setLoggingIn(false);
    }
  }

  function logout() {
    window.localStorage.removeItem("counselbot_token");
    setToken("");
    setMe(null);
    setMessages([]);
  }

  async function submitQuestion(event: FormEvent) {
    event.preventDefault();
    const cleanQuestion = question.trim();
    if (!cleanQuestion || sending) return;

    setSending(true);
    setChatError("");
    try {
      const response = await fetch(`${API_URL}/chat`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({ question: cleanQuestion }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail ?? "Request failed");
      setMessages((current) => [
        ...current,
        { id: Date.now(), question: cleanQuestion, response: data as ChatResponse },
      ]);
      setQuestion("");
    } catch (error) {
      setChatError(error instanceof Error ? error.message : "Request failed");
    } finally {
      setSending(false);
    }
  }

  if (!token || !me) {
    return (
      <main className="min-h-screen bg-[radial-gradient(circle_at_top_left,_#e8efff,_#f8fafc_45%,_#eef2ff)] px-4 py-10">
        <div className="mx-auto max-w-6xl">
          <div className="mb-8 text-center">
            <div className="mx-auto mb-4 flex h-12 w-12 items-center justify-center rounded-2xl bg-slate-950 text-xl font-bold text-white">V</div>
            <h1 className="text-3xl font-semibold text-slate-950">Veridian CounselBot</h1>
            <p className="mt-2 text-sm text-slate-500">Role- and matter-aware legal intelligence</p>
          </div>
          <div className="mx-auto max-w-4xl rounded-3xl border border-white/80 bg-white/90 p-5 shadow-xl shadow-slate-200/50">
            <div className="mb-4">
              <h2 className="text-lg font-semibold text-slate-900">Choose a demo account</h2>
              <p className="text-sm text-slate-500">Password for every account: <span className="font-mono">demo@123</span></p>
            </div>
            {loginError && <div className="mb-4 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">{loginError}</div>}
            <div className="grid gap-3 sm:grid-cols-2">
              {DEMO_USERS.map((user) => (
                <button
                  key={user.username}
                  type="button"
                  onClick={() => login(user)}
                  disabled={loggingIn}
                  className="rounded-2xl border border-slate-200 p-4 text-left transition hover:-translate-y-0.5 hover:border-slate-300 hover:shadow-md disabled:cursor-not-allowed disabled:opacity-60"
                >
                  <div className="flex items-start justify-between gap-3">
                    <div>
                      <p className="font-semibold text-slate-900">{user.displayName}</p>
                      <p className="mt-1 font-mono text-xs text-slate-500">{user.username}</p>
                    </div>
                    <span className="rounded-full bg-slate-100 px-2.5 py-1 text-[11px] font-semibold uppercase text-slate-600">{roleLabel(user.role)}</span>
                  </div>
                  <p className="mt-3 text-xs text-slate-500">Matters: {user.matters.length ? user.matters.join(", ") : "None"}</p>
                </button>
              ))}
            </div>
          </div>
        </div>
      </main>
    );
  }

  return (
    <main className="min-h-screen bg-slate-50">
      <header className="sticky top-0 z-10 border-b border-slate-200 bg-white/95 backdrop-blur">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-slate-950 font-bold text-white">V</div>
            <div>
              <p className="font-semibold text-slate-950">CounselBot</p>
              <p className="text-xs text-slate-500">
                {me.display_name} · <span className="font-mono">{me.username}</span>
              </p>
            </div>
          </div>
          <button type="button" onClick={logout} className="rounded-xl border border-slate-200 px-3 py-2 text-sm font-medium text-slate-700 hover:bg-slate-100">Sign out</button>
        </div>
      </header>

      <div className="mx-auto grid max-w-7xl lg:grid-cols-[260px_minmax(0,1fr)]">
        <aside className="hidden border-r border-slate-200 bg-white p-5 lg:block">
          <p className="text-xs font-semibold uppercase tracking-wider text-slate-400">Access profile</p>
          <div className="mt-4 space-y-5">
            <div>
              <p className="text-xs text-slate-500">Role</p>
              <span className="mt-1 inline-block rounded-full bg-indigo-50 px-3 py-1 text-xs font-semibold capitalize text-indigo-700">{roleLabel(me.role)}</span>
            </div>
            <div>
              <p className="text-xs text-slate-500">Matter assignments</p>
              <div className="mt-2 flex flex-wrap gap-2">
                {me.matters.length ? me.matters.map((matter) => (
                  <span key={matter} className="rounded-lg bg-slate-100 px-2 py-1 text-xs font-medium text-slate-700">{matter}</span>
                )) : <span className="text-xs text-slate-400">None</span>}
              </div>
            </div>
            <div>
              <p className="text-xs text-slate-500">Collections</p>
              <div className="mt-2 flex flex-wrap gap-2">
                {me.accessible_collections.map((collection) => (
                  <span key={collection} className="rounded-lg border border-slate-200 px-2 py-1 text-xs text-slate-700">{collection}</span>
                ))}
              </div>
            </div>
            {me.can_access_sql_rag && (
              <div>
                <p className="text-xs text-slate-500">SQL access</p>
                <div className="mt-2 flex flex-wrap gap-2">
                  {me.sql_accessible_tables.map((table) => (
                    <span key={table} className="rounded-lg bg-emerald-50 px-2 py-1 font-mono text-[11px] text-emerald-700">{table}</span>
                  ))}
                </div>
              </div>
            )}
          </div>
        </aside>

        <section className="flex h-[calc(100vh-65px)] flex-col">
          <div className="flex-1 overflow-y-auto px-4 py-6">
            <div className="mx-auto max-w-3xl space-y-6">
              {messages.length === 0 && (
                <div className="py-14 text-center">
                  <h2 className="text-2xl font-semibold text-slate-900">How can I help?</h2>
                  <p className="mt-2 text-sm text-slate-500">Ask about legal policies, contracts, litigation, compliance, or intellectual property.</p>
                </div>
              )}
              {messages.map((message) => (
                <article key={message.id} className="space-y-3">
                  <div className="flex justify-end">
                    <div className="max-w-[85%] rounded-2xl rounded-tr-sm bg-slate-950 px-4 py-3 text-sm text-white">{message.question}</div>
                  </div>
                  <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                    <div className="mb-3 flex flex-wrap gap-2">
                      <span className="rounded-full bg-indigo-50 px-2.5 py-1 text-xs font-semibold text-indigo-700">{message.response.retrieval_type.replaceAll("_", " ")}</span>
                      <span className="rounded-full bg-slate-100 px-2.5 py-1 text-xs font-semibold text-slate-700">{roleLabel(message.response.role)}</span>
                      {message.response.access_status !== "ok" && (
                        <span className="rounded-full bg-amber-50 px-2.5 py-1 text-xs font-semibold text-amber-700">{message.response.access_status.replaceAll("_", " ")}</span>
                      )}
                    </div>
                    <p className="whitespace-pre-wrap text-sm leading-7 text-slate-800">{message.response.answer}</p>
                    {message.response.sources.length > 0 && (
                      <div className="mt-5 border-t border-slate-100 pt-4">
                        <p className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">Sources</p>
                        <div className="grid gap-2">
                          {groupSources(message.response.sources).map((group) => (
                            <div key={group.source_document} className="rounded-xl bg-slate-50 px-3 py-2">
                              <p className="text-sm font-medium text-slate-800">{group.source_document}</p>
                              <p className="mt-1 text-xs text-slate-500">{group.collection}</p>
                              <ul className="mt-1 list-disc pl-5 text-xs text-slate-500">
                                {group.sections.map((section) => (
                                  <li key={section}>{section}</li>
                                ))}
                              </ul>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                </article>
              ))}
              {sending && <div className="flex items-center gap-2 text-sm text-slate-500"><span className="h-2 w-2 animate-pulse rounded-full bg-slate-400" />CounselBot is searching…</div>}
              {chatError && <div className="rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">{chatError}</div>}
              <div ref={bottomRef} />
            </div>
          </div>

          <form onSubmit={submitQuestion} className="border-t border-slate-200 bg-white px-4 py-4">
            <div className="mx-auto flex max-w-3xl gap-3">
              <input
                value={question}
                onChange={(event) => setQuestion(event.target.value)}
                placeholder="Ask a legal question…"
                maxLength={5000}
                className="min-w-0 flex-1 rounded-2xl border border-slate-200 bg-slate-50 px-4 py-3 text-sm text-slate-900 outline-none focus:border-indigo-400 focus:ring-2 focus:ring-indigo-100"
              />
              <button type="submit" disabled={sending || !question.trim()} className="rounded-2xl bg-slate-950 px-5 py-3 text-sm font-semibold text-white hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-50">Send</button>
            </div>
          </form>
        </section>
      </div>
    </main>
  );
}
