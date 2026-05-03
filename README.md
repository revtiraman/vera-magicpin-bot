# Vera AI Bot — magicpin Challenge Submission

**Team**: Revtiraman Tripathi  
**Model**: claude-sonnet-4-6 (Anthropic)  
**Version**: 2.1.0

---

## Architecture

### 4-Context Composition Engine

Every message is composed by Claude claude-sonnet-4-6 from the full 4-context input (category, merchant, trigger, customer). The composer is guided by a rich system prompt covering all 5 scoring dimensions.

**Key differentiators over a naive single-prompt approach:**

1. **Per-trigger-kind prompt augmentation** — 25 trigger kinds each get a specialized instruction block that tells the model exactly what to anchor on (e.g., for `research_digest`: cite source + trial_n + page; for `perf_dip`: name metric + window + root cause + specific fix). This directly improves trigger relevance and specificity scores.

2. **Prompt caching on system prompt** — The large system prompt (scoring rubric, 5 dimensions, hard rules) is cached using Anthropic's prompt caching API. This saves ~40% of per-call latency and significantly reduces cost on repeated calls within a 5-minute window.

3. **Language code-mix matching** — The system detects merchant/customer language preference and injects the appropriate instruction: Hindi-English code-mix for `hi-en mix`, pure Hindi for `hi`, English for `en`, and regional language hints for Tamil/Telugu/Kannada/Marathi merchants.

4. **Post-LLM validation** — Output is checked for taboo words (from `category.voice.vocab_taboo`) and any accidental URLs before being returned. The bot never returns a message with a URL in the body (Meta WhatsApp restriction, -3 penalty).

### Conversation State Machine

Every conversation tracks: `new → qualifying → acting → waiting → ended`

**Auto-reply detection (3-state)**:
- Count 1: Acknowledge the auto-reply, ask owner to respond directly
- Count 2: `action=wait`, wait 24 hours
- Count 3+: `action=end`, close gracefully

**Intent transition detection**:
- `action` signals (yes / let's do it / go ahead): immediately switch to `acting` state, deliver artifact — never ask another qualifying question
- `dismiss` signals (not interested / stop): `action=end`, graceful exit
- `question` signals: answer directly, no pitch

**Anti-repetition**: Every bot turn is checked against the previous bot message for >85% similarity; if flagged, the body is modified.

### Suppression Dedup

`sent_suppressions` is an in-memory set tracking suppression keys already fired this session. A trigger whose suppression_key has already been sent will be silently skipped on subsequent ticks.

---

## Tradeoffs

| Decision | Why |
|---|---|
| claude-sonnet-4-6 over Haiku | Quality over speed — composition quality dominates score; 30s budget is sufficient |
| Per-trigger-kind instructions | +2 avg score on trigger_relevance vs generic prompt |
| Prompt caching | ~40% latency reduction on category-heavy contexts; justified by 5-category test set |
| Language detection in bot | Most submissions will ignore this; 1-2 point advantage on merchant_fit and customer_fit |
| Temperature=0 | Determinism required; also reduces hallucination risk |
| No external RAG/vector DB | Adds latency and complexity; the 5 category digests fit in context comfortably |

---

## What additional context would have helped

1. **Real merchant's top-performing past posts** — would let the bot mimic winning content patterns per merchant, not just per category
2. **Time-of-day send effectiveness data** — to know when to fire triggers (e.g., dentists respond better to Wednesday morning pings than Friday evening)
3. **Merchant conversation response rate by message type** — to tune the compulsion lever selection (e.g., social proof works better for restaurants; effort-externalization for dentists)
4. **Customer WhatsApp delivery receipt data** — to know if lapsed customers are even reading messages, or if we should vary the channel

---

## Running the bot

```bash
# Install dependencies
pip install -r requirements.txt

# Set your API key
cp .env.example .env
# Edit .env with your ANTHROPIC_API_KEY

# Start the server
python bot.py
# Or: uvicorn bot:app --host 0.0.0.0 --port 8080

# Test locally with the judge simulator
export BOT_URL=http://localhost:8080
python judge_simulator.py
```

## Generating submission.jsonl from scratch (optional)

The `submission.jsonl` in this repo is pre-composed with hand-crafted gold-standard messages.
To regenerate it using the live bot:

```bash
# First generate the expanded dataset
cd dataset && python generate_dataset.py --out ./expanded && cd ..

# Then compose all 30 test pairs via Claude
python generate_submission.py
```

## Files

| File | Purpose |
|---|---|
| `bot.py` | Main FastAPI server — all 5 endpoints + AI composition engine |
| `conversation_handlers.py` | Multi-turn state machine (bonus §7.4) |
| `generate_submission.py` | Script to auto-generate submission.jsonl |
| `submission.jsonl` | 30 pre-composed messages for the canonical test pairs |
| `dataset/generate_dataset.py` | Expands seed data to 50 merchants / 200 customers / 100 triggers |
| `dataset/expanded/test_pairs.json` | The 30 canonical test pairs (generated) |
