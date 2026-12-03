#!/usr/bin/env python3
"""
Warm up CPU-MoE expert placement after tabbyAPI loads Qwen3.8 Flash Next.

With the CPU expert split, which experts sit in VRAM is learned at runtime: routing hits
are counted (prefill and decode), and between requests a sweep promotes the hottest
CPU-resident experts into VRAM (at most EXL3_MOE_CPU_SWAP_MAX per sweep, about one sweep
per request). A fresh server starts with an arbitrary placement, so the first requests
decode slowly. This script sends a series of medium-sized requests in the user's actual
domains (shaders, Go, web, document processing, agentic tool use) so placement converges
before real use. Many requests beat a few long ones: each request allows one sweep.

Standard library only. Usage:
    python warmup_q38_next.py [--url http://127.0.0.1:5000] [--rounds 2] [--max-tokens 192]
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

# ---------------------------------------------------------------------------------------
# Shared tool schema for the agentic prompts (OpenAI function-calling format)

TOOLS = [
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a file from the workspace.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Workspace-relative path"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file", "description": "Create or overwrite a file in the workspace.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "run_command", "description": "Run a shell command and return stdout/stderr.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string"}, "timeout_s": {"type": "integer"}},
            "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "search_code", "description": "Regex search across the repository.",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string"}, "glob": {"type": "string"}},
            "required": ["pattern"]}}},
]

SYSTEM_AGENT = ("You are a coding agent working in the user's repository. Use the provided tools "
                "to inspect and modify files and run commands. Be concise.")

# ---------------------------------------------------------------------------------------
# Warm-up prompts. Each carries real code context so prefill also feeds the routing stats.

GLSL = """#version 450
layout(location = 0) in vec2 vUV;
layout(location = 0) out vec4 outColor;
layout(set = 0, binding = 0) uniform sampler2D uScene;
layout(set = 0, binding = 1) uniform Params { vec2 texel; float threshold; float intensity; } p;

vec3 sampleBloom(vec2 uv) {
    vec3 acc = vec3(0.0);
    for (int x = -2; x <= 2; ++x)
        for (int y = -2; y <= 2; ++y) {
            vec3 c = texture(uScene, uv + vec2(x, y) * p.texel).rgb;
            float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
            acc += c * step(p.threshold, l);
        }
    return acc / 25.0;
}

void main() {
    vec3 base = texture(uScene, vUV).rgb;
    outColor = vec4(base + sampleBloom(vUV) * p.intensity, 1.0);
}"""

HLSL = """RWTexture2D<float4> Output : register(u0);
Texture2D<float4> Input : register(t0);
cbuffer Blur : register(b0) { int Radius; float Sigma; uint2 Size; };
groupshared float4 cache[128 + 2 * 16];

[numthreads(128, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID)
{
    int x = (int)dtid.x;
    cache[tid.x + Radius] = Input[int2(min(x, Size.x - 1), dtid.y)];
    if (tid.x < Radius) {
        cache[tid.x] = Input[int2(max(x - Radius, 0), dtid.y)];
        cache[tid.x + 128 + Radius] = Input[int2(min(x + 128, Size.x - 1), dtid.y)];
    }
    GroupMemoryBarrierWithGroupSync();
    float4 sum = 0; float wsum = 0;
    for (int i = -Radius; i <= Radius; ++i) {
        float w = exp(-(i * i) / (2 * Sigma * Sigma));
        sum += cache[tid.x + Radius + i] * w; wsum += w;
    }
    Output[dtid.xy] = sum / wsum;
}"""

WGSL = """@group(0) @binding(0) var<storage, read> particlesIn : array<Particle>;
@group(0) @binding(1) var<storage, read_write> particlesOut : array<Particle>;
@group(0) @binding(2) var<uniform> sim : SimParams;

struct Particle { pos : vec2<f32>, vel : vec2<f32> };
struct SimParams { dt : f32, gravity : f32, damping : f32, count : u32 };

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id : vec3<u32>) {
    let i = id.x;
    if (i >= sim.count) { return; }
    var p = particlesIn[i];
    p.vel.y -= sim.gravity * sim.dt;
    p.pos += p.vel * sim.dt;
    if (p.pos.y < -1.0) { p.pos.y = -1.0; p.vel.y = -p.vel.y * sim.damping; }
    particlesOut[i] = p;
}"""

GO_WORKER = """package ingest

import (
\t"context"
\t"errors"
\t"sync"
)

type Job struct {
\tID   string
\tPath string
}

type Result struct {
\tJobID string
\tPages int
\tErr   error
}

func Run(ctx context.Context, jobs []Job, workers int, process func(context.Context, Job) (int, error)) []Result {
\tin := make(chan Job)
\tout := make(chan Result)
\tvar wg sync.WaitGroup
\tfor i := 0; i < workers; i++ {
\t\twg.Add(1)
\t\tgo func() {
\t\t\tdefer wg.Done()
\t\t\tfor j := range in {
\t\t\t\tn, err := process(ctx, j)
\t\t\t\tout <- Result{JobID: j.ID, Pages: n, Err: err}
\t\t\t}
\t\t}()
\t}
\tgo func() {
\t\tfor _, j := range jobs {
\t\t\tin <- j
\t\t}
\t\tclose(in)
\t}()
\tvar results []Result
\tfor r := range out {
\t\tresults = append(results, r)
\t\tif errors.Is(r.Err, context.Canceled) {
\t\t\tbreak
\t\t}
\t}
\twg.Wait()
\treturn results
}"""

GO_HTTP = """package api

import (
\t"encoding/json"
\t"net/http"
\t"strconv"
)

type Store interface {
\tList(offset, limit int) ([]Document, error)
\tGet(id string) (*Document, error)
}

type Document struct {
\tID      string `json:"id"`
\tTitle   string `json:"title"`
\tMime    string `json:"mime"`
\tSize    int64  `json:"size"`
}

func Routes(s Store) http.Handler {
\tmux := http.NewServeMux()
\tmux.HandleFunc("GET /documents", func(w http.ResponseWriter, r *http.Request) {
\t\toffset, _ := strconv.Atoi(r.URL.Query().Get("offset"))
\t\tlimit, _ := strconv.Atoi(r.URL.Query().Get("limit"))
\t\tdocs, err := s.List(offset, limit)
\t\tif err != nil {
\t\t\thttp.Error(w, err.Error(), 500)
\t\t\treturn
\t\t}
\t\tjson.NewEncoder(w).Encode(docs)
\t})
\tmux.HandleFunc("GET /documents/{id}", func(w http.ResponseWriter, r *http.Request) {
\t\tdoc, err := s.Get(r.PathValue("id"))
\t\tif err != nil {
\t\t\thttp.Error(w, "not found", 404)
\t\t\treturn
\t\t}
\t\tjson.NewEncoder(w).Encode(doc)
\t})
\treturn mux
}"""

TSX = """import { useEffect, useRef, useState } from "react";

type Doc = { id: string; title: string; mime: string; size: number };

export function DocumentList({ apiBase }: { apiBase: string }) {
  const [docs, setDocs] = useState<Doc[]>([]);
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const controller = useRef<AbortController | null>(null);

  useEffect(() => {
    controller.current?.abort();
    controller.current = new AbortController();
    setLoading(true);
    fetch(`${apiBase}/documents?q=${query}`, { signal: controller.current.signal })
      .then((r) => r.json())
      .then(setDocs)
      .finally(() => setLoading(false));
  }, [apiBase, query]);

  return (
    <div className="doc-list">
      <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search" />
      {loading ? <p>Loading...</p> : docs.map((d) => <DocRow key={d.id} doc={d} />)}
    </div>
  );
}"""

DOC_PY = """import re
from dataclasses import dataclass, field

@dataclass
class Section:
    level: int
    title: str
    body: list[str] = field(default_factory=list)

HEADING = re.compile(r"^(#{1,6})\\s+(.*)$")

def split_markdown(text: str) -> list[Section]:
    sections, cur = [], Section(0, "preamble")
    for line in text.splitlines():
        m = HEADING.match(line)
        if m:
            sections.append(cur)
            cur = Section(len(m.group(1)), m.group(2).strip())
        else:
            cur.body.append(line)
    sections.append(cur)
    return [s for s in sections if s.title != "preamble" or any(l.strip() for l in s.body)]

def chunk(sections: list[Section], max_chars: int = 2000) -> list[str]:
    out, buf = [], ""
    for s in sections:
        block = "#" * s.level + " " + s.title + "\\n" + "\\n".join(s.body)
        if len(buf) + len(block) > max_chars and buf:
            out.append(buf)
            buf = ""
        buf += block + "\\n"
    if buf:
        out.append(buf)
    return out"""


def user(text):
    return [{"role": "user", "content": text}]


def agent(task, tool_trace=None):
    """Agentic conversation: system + task, optionally with a prior tool call and result."""
    msgs = [{"role": "system", "content": SYSTEM_AGENT}, {"role": "user", "content": task}]
    if tool_trace:
        name, args, result = tool_trace
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{
            "id": "call_0", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}]})
        msgs.append({"role": "tool", "tool_call_id": "call_0", "content": result})
    return msgs


PROMPTS = [
    ("glsl-review", user(f"Review this GLSL bloom fragment shader for performance and correctness, "
                         f"then rewrite it as a separable two-pass blur:\n\n```glsl\n{GLSL}\n```"), False),
    ("hlsl-explain", user(f"Explain how this HLSL compute shader uses groupshared memory and find the "
                          f"bug at the image edges:\n\n```hlsl\n{HLSL}\n```"), False),
    ("wgsl-extend", user(f"Extend this WGSL particle simulation with particle-particle repulsion using a "
                         f"uniform grid. Show the new compute passes:\n\n```wgsl\n{WGSL}\n```"), False),
    ("go-race", user(f"This Go worker pool deadlocks or leaks goroutines in some cases. Find every bug "
                     f"and give a corrected version with context cancellation:\n\n```go\n{GO_WORKER}\n```"), False),
    ("go-http-test", user(f"Write table-driven Go tests with httptest for these handlers, including a "
                          f"fake Store and error cases:\n\n```go\n{GO_HTTP}\n```"), False),
    ("tsx-refactor", user(f"Refactor this React component: debounce the search, fix the URL encoding "
                          f"bug, handle fetch errors, and add pagination:\n\n```tsx\n{TSX}\n```"), False),
    ("css-layout", user("Write a responsive CSS grid layout for a document viewer: sidebar with a file "
                        "tree, main pane with a PDF canvas, and a collapsible metadata panel. Include "
                        "dark mode via prefers-color-scheme and container queries."), False),
    ("doc-chunker", user(f"Improve this Markdown chunker for a RAG pipeline: keep code blocks intact, "
                         f"carry heading breadcrumbs into each chunk, and add token-based limits:\n\n"
                         f"```python\n{DOC_PY}\n```"), False),
    ("go-pdf", user("In Go, design a document-processing service that extracts text and tables from PDFs "
                    "and DOCX files, normalizes them to Markdown, and stores chunks with embeddings. "
                    "Outline packages, interfaces, and the main pipeline code."), False),
    ("agent-shader", agent(
        "The bloom pass in shaders/bloom.frag looks blocky on 4K displays. Investigate and fix it.",
        ("read_file", {"path": "shaders/bloom.frag"}, GLSL)), True),
    ("agent-go", agent(
        "Tests in internal/ingest are flaky under -race. Find the cause and fix it.",
        ("run_command", {"command": "go test -race ./internal/ingest/..."},
         "==================\nWARNING: DATA RACE\nWrite at 0x00c0001a4018 by goroutine 9:\n"
         "  ingest.Run.func1()\n      internal/ingest/run.go:31 +0x1a4\nPrevious read at "
         "0x00c0001a4018 by goroutine 7:\n  ingest.Run()\n      internal/ingest/run.go:44 +0x2f1\n"
         "==================\n--- FAIL: TestRunCancel (0.02s)\n    testing.go:1465: race detected\nFAIL")), True),
    ("agent-web", agent(
        "Add an /api/documents/{id}/download endpoint that streams the original file with the right "
        "Content-Type and Content-Disposition, and wire a download button into the React list.",
        ("search_code", {"pattern": "HandleFunc\\(\"GET /documents", "glob": "**/*.go"},
         "internal/api/routes.go:27:\tmux.HandleFunc(\"GET /documents\", func(w http.ResponseWriter, r *http.Request) {\n"
         "internal/api/routes.go:37:\tmux.HandleFunc(\"GET /documents/{id}\", func(w http.ResponseWriter, r *http.Request) {")), True),
    ("agent-docs", agent(
        "Batch-convert every PDF in ./inbox to Markdown, split them into sections, and write a JSON index "
        "with titles and page counts to ./out/index.json.",
        ("run_command", {"command": "ls -la inbox"},
         "total 48210\n-rw-r--r-- 1 user user 10485760 Oct  3 report-q3.pdf\n"
         "-rw-r--r-- 1 user user  2097152 Oct  4 spec-v2.pdf\n-rw-r--r-- 1 user user 31457280 Oct  5 "
         "manual.pdf\n-rw-r--r-- 1 user user   524288 Oct  6 invoice-0193.pdf")), True),
    ("agent-fresh", agent("Set up a new Go module with a CLI (cobra) that watches a folder and converts "
                          "new .docx files to Markdown. Create the files."), True),
]


def post(url, payload, timeout):
    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def wait_ready(base, timeout_s):
    """Wait until the model can actually generate (/health answers before loading finishes)."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            post(f"{base}/v1/completions", {"prompt": "Hi", "max_tokens": 1}, 30)
            return True
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            time.sleep(3)
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:5000")
    ap.add_argument("--rounds", type=int, default=2, help="passes over the prompt set (default 2)")
    ap.add_argument("--max-tokens", type=int, default=192, help="tokens generated per request")
    ap.add_argument("--wait", type=int, default=900, help="seconds to wait for the model to load")
    args = ap.parse_args()
    base = args.url.rstrip("/")

    print("[warmup] waiting for model...", flush=True)
    if not wait_ready(base, args.wait):
        print("[warmup] model not ready, skipping warm-up", file=sys.stderr)
        return 1

    t_start = time.time()
    n = len(PROMPTS) * args.rounds
    i = 0
    for rnd in range(args.rounds):
        for name, messages, use_tools in PROMPTS:
            i += 1
            payload = {"messages": messages, "max_tokens": args.max_tokens, "temperature": 0.6,
                       "top_p": 0.95}
            if use_tools:
                payload["tools"] = TOOLS
            t0 = time.time()
            try:
                out = post(f"{base}/v1/chat/completions", payload, 600)
                gen = out.get("usage", {}).get("completion_tokens", 0)
                dt = time.time() - t0
                print(f"[warmup] {i:2d}/{n} {name:13s} {gen:4d} tok in {dt:5.1f} s "
                      f"({gen / dt if dt else 0:5.1f} T/s incl. prefill)", flush=True)
            except Exception as e:  # keep warming even if one request fails
                print(f"[warmup] {i:2d}/{n} {name:13s} failed: {e}", file=sys.stderr, flush=True)
    print(f"[warmup] done in {time.time() - t_start:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
