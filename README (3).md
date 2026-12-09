# 🎓 AI Study Assistant (NotebookLM-style)

Turn your own material into a complete study kit. Upload PDFs, Word documents and text files, or paste website and
YouTube links, and the app builds study guides, quizzes, cited answers, narrated video overviews and PowerPoint decks —
all grounded in **your** sources.

Built with **Python + Streamlit** (UI) and **Google Gemini** (text, embeddings, speech).

## Features

| Area | What you get |
|---|---|
| **Sources** | Multiple PDFs, DOCX, TXT/MD, website links, YouTube links. Tick/untick or remove sources at any time. Scanned PDFs are OCR'd with Gemini. YouTube videos without an accessible transcript fall back to Gemini's video understanding. |
| **Study Guide** | Chapter-wise explanation, detailed notes, key points, definitions, examples, summary and review questions (with reveal-answer). 3–12 chapters, three detail levels. Download as Markdown. |
| **Quiz** | 5–30 AI-written MCQs (easy/medium/hard/mixed, optional focus topic), answer positions shuffled, **automatic scoring**, per-question explanations with source, weak-topic summary, retake, download. |
| **Ask Sources (RAG)** | Gemini embeddings + vector search fused with BM25 keyword search, conversation memory, answers with `[n]` **citations**, expandable cited passages with page / section / timestamp. |
| **Video Overview** | AI script → AI narration (**Gemini TTS**, automatic **gTTS** fallback, or silent) → slides with **burned-in subtitles** and progress bar → **MP4** + downloadable **.srt**. |
| **Presentation** | Professional 16:9 **PPTX**: title, agenda, section dividers, content slides, takeaways, closing; 4 themes; **speaker notes on every slide**. |

## Quick start (local)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export GEMINI_API_KEY="your-key"                        # or use the sidebar / secrets file (see below)
streamlit run app.py
```

Get a free key at <https://aistudio.google.com/apikey>.

## Run in Google Colab (development)

1. Upload `app.py` and `requirements.txt` to the Colab file panel (or clone your repo).
2. Open **🔑 Secrets** (left sidebar), add a secret named `GEMINI_API_KEY`, and enable *Notebook access*.
3. Run these cells:

```python
# Cell 1 — install
!pip install -q -r requirements.txt
```

```python
# Cell 2 — load the key from Colab Secrets into the environment (never print it)
import os
from google.colab import userdata
os.environ["GEMINI_API_KEY"] = userdata.get("GEMINI_API_KEY")
```

```python
# Cell 3 — start Streamlit in the background
# (CORS/XSRF are disabled ONLY because Colab tunnels break file uploads otherwise; do not do this in production)
!nohup streamlit run app.py --server.port 8501 --server.headless true \
    --server.enableCORS false --server.enableXsrfProtection false > streamlit.log 2>&1 &
```

```python
# Cell 4a — public URL with Cloudflare quick tunnel (no account needed)
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared
!chmod +x cloudflared
!nohup ./cloudflared tunnel --url http://localhost:8501 > cf.log 2>&1 &
import time, re; time.sleep(6)
print(re.findall(r"https://[-\w]+\.trycloudflare\.com", open("cf.log").read())[:1])
```

```python
# Cell 4b — alternative: localtunnel (the "tunnel password" is the IP printed by the curl command)
!npm install -q -g localtunnel
!curl -s ipv4.icanhazip.com
!npx localtunnel --port 8501
```

Open the printed URL. Anyone with the link can reach your app (and your key's quota), so stop the tunnel when you are done.

## Configuring the API key securely

The key is **never hard-coded and never written to disk** by the app. It is resolved in this order:

1. **Streamlit secrets** — create `.streamlit/secrets.toml` (and add it to `.gitignore`):
   ```toml
   GEMINI_API_KEY = "your-key"
   ```
2. **Environment variable** — `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), e.g. from Colab Secrets or your host's secret manager.
3. **Sidebar password field** — held only in the browser session's memory.

Other safeguards: error messages and technical details are scrubbed of anything that looks like a key; website
fetching blocks private/loopback addresses (SSRF protection) and re-checks every redirect; uploads are size-limited
(50 MB per file); source text is treated as untrusted data in prompts (prompt-injection hardening).
**Never commit your key.** If you ever expose one, revoke it in Google AI Studio.

## Models

Defaults (editable in the sidebar under *Advanced: models*, or via environment variables
`GEMINI_TEXT_MODEL`, `GEMINI_EMBED_MODEL`, `GEMINI_TTS_MODEL`):

| Purpose | Default |
|---|---|
| Text / JSON generation, OCR, YouTube understanding | `gemini-2.5-flash` |
| Embeddings (768-dim, query/document task types) | `gemini-embedding-001` |
| Narration | `gemini-2.5-flash-preview-tts` (fallback: gTTS) |

Gemini model names change over time. If you see a "model not found" message, put a currently available model name in
the sidebar — no code changes are needed. Use *Verify key & model* to check a configuration.

## How it works

```
Sources ─► loaders (pypdf / python-docx / web / YouTube) ─► units with locators (page, section, timestamp)
        ─► chunks (≈1200 chars, 200 overlap) ─► Gemini embeddings (cached per session) + BM25
Study guide : outline over the whole material ─► per-chapter generation (retrieval-focused for large inputs)
Quiz        : JSON questions ─► validated, de-duplicated, options shuffled ─► graded locally
Ask Sources : hybrid retrieval (reciprocal-rank fusion) ─► numbered passages ─► cited answer
Video       : script ─► TTS per scene ─► Pillow frames + subtitles ─► ffmpeg (H.264 + AAC) ─► MP4 + SRT
Presentation: JSON outline + speaker notes ─► python-pptx (themed layouts)
```

Reliability features: automatic retries with back-off for rate limits/overloads; JSON repair and one automatic
re-ask for malformed model output; keyword-only search if embeddings are unavailable; chapter-level fault tolerance
(one failed chapter doesn't lose the rest); TTS fallback chain Gemini → gTTS → silent; friendly, actionable errors.

## Usage tips

* Add several sources, then untick the ones you don't want for a given task.
* Use **Focus topic** (quiz, video, slides) to base the output on the most relevant passages instead of everything.
* Free-tier quotas are small. A 6-chapter guide uses ~7 requests; each video scene uses one TTS request.
  If you hit a limit, wait a minute or enable billing — the app retries automatically.
* Output language is selectable. Narration works in many languages; **on-screen video text uses Latin-friendly fonts**,
  so for Arabic-script or CJK languages install a matching font (e.g. `apt install fonts-noto`) for best results.

## Limits & known constraints

* Legacy `.doc` is not supported (save as `.docx`). Password-protected PDFs must be unlocked first.
* Scanned-PDF OCR is limited to files under ~19 MB; very long scans may be truncated by the model's output limit.
* Websites that need JavaScript or a login can't be read; YouTube may block cloud IPs (Colab) from its transcript
  endpoint — the app then asks Gemini to process the video directly (public videos only).
* Video rendering takes a few minutes for longer videos; content is held in memory for the session.
* State lives in the browser session; refreshing the page clears sources and results (download what you need).

## Troubleshooting

| Problem | Fix |
|---|---|
| "API key was rejected" | Re-copy the key; make sure it's a Gemini API key from AI Studio. |
| "quota … is 0" / rate-limit messages | Use another model, wait, or enable billing for the API project. |
| "model … not found" | Update the model names in *Advanced: models*. |
| Video narration is silent | Check the warning shown above the video (TTS quota or gTTS network). Retry later or choose gTTS. |
| Uploads fail (403) in Colab | Start Streamlit with the `--server.enableXsrfProtection false --server.enableCORS false` flags shown above. |
| `ffmpeg not found` | `pip install imageio-ffmpeg` (bundled binary) or `apt install ffmpeg`. |

## Project files

```
app.py            # the entire application
requirements.txt  # Python dependencies
README.md         # this file
```
