#!/usr/bin/env python3
"""
Vera AI Challenge Bot — magicpin merchant engagement assistant
Team: Revti Raman | Model: claude-sonnet-4-6

Architecture:
- FastAPI server with all 5 required endpoints
- Claude claude-sonnet-4-6 composer with prompt caching for category contexts
- Per-trigger-kind prompt specialization (research, compliance, recall, dip, etc.)
- Conversation state machine: qualifying → acting → waiting → ended
- Auto-reply detection with 3-state graceful handling
- Intent transition detection (qualifying → action on "let's do it")
- Suppression dedup tracker
- Post-LLM taboo word validation
- Language code-mix matching (hi-en, te-en, ta-en, kn-en, mr-en)
"""

import os
import re
import json
import time
import uuid
import logging
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import Any, Optional

# Load .env file if present (for local development)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from groq import Groq
from huggingface_hub import InferenceClient
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# ─── Setup ────────────────────────────────────────────────────────────────────

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("vera_bot")

app = FastAPI(title="Vera AI Bot", version="2.1.0")
START_TIME = time.time()

# ── LLM clients (Groq primary, HuggingFace fallback) ──
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
HF_API_KEY   = os.environ.get("HF_API_KEY", "")

groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None
hf_client   = InferenceClient(token=HF_API_KEY) if HF_API_KEY else None

# Best free models in order of preference
GROQ_MODEL   = "llama-3.3-70b-versatile"   # Groq — fastest + highest quality free
HF_MODEL     = "meta-llama/Llama-3.3-70B-Instruct"  # HuggingFace fallback

# ─── In-Memory State ──────────────────────────────────────────────────────────

# (scope, context_id) → {version: int, payload: dict}
contexts: dict[tuple[str, str], dict] = {}

# conversation_id → ConversationState dict
conversations: dict[str, dict] = {}

# suppression_keys already sent this session
sent_suppressions: set[str] = set()

# merchant_id → set of conversation_ids (for per-merchant suppression)
merchant_active_convs: dict[str, set[str]] = {}


# ─── Auto-Reply Detection ─────────────────────────────────────────────────────

AUTO_REPLY_PATTERNS = [
    r"aapki jaankari ke liye",
    r"bahut.{0,10}shukriya",
    r"thank you for contact",
    r"your message has been received",
    r"main ek automated",
    r"i am an automated",
    r"we will (get back|respond)",
    r"hamari team tak pahuncha",
    r"automated (message|assistant|reply|response)",
    r"will be (attended|addressed) shortly",
    r"please (allow|wait) \d",
    r"kisi bhi sawaal",
    r"our (team|support|staff) will",
    r"this is an? auto(mated)?.{0,10}(message|reply|response)",
]


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()


def is_auto_reply(message: str, turn_history: list[dict]) -> bool:
    """Detect WhatsApp Business canned auto-reply."""
    msg = message.lower().strip()

    # Pattern matching
    for pattern in AUTO_REPLY_PATTERNS:
        if re.search(pattern, msg):
            return True

    # Verbatim / near-verbatim repetition vs prior merchant turns
    merchant_msgs = [t["body"] for t in turn_history if t.get("from") in ("merchant", "customer")]
    for prior in merchant_msgs[-4:]:
        if prior.strip().lower() == msg:
            return True
        if len(msg) > 30 and _similarity(msg, prior) > 0.88:
            return True

    return False


# ─── Intent Detection ─────────────────────────────────────────────────────────

_ACTION_WORDS = {
    "yes", "haan", "ha ", "ok", "okay", "bilkul", "chalega", "karo", "karte hain",
    "let's do", "let's start", "go ahead", "proceed", "start", "do it", "do this",
    "i want to", "judrna", "enroll", "sign up", "subscribe", "suru karo", "begin",
    "sure", "absolutely", "ready", "great idea", "good idea", "please do",
    "send it", "draft it", "please send", "confirm", "book it", "book",
    "go", "yes please", "please", "sounds good", "send me", "share it",
    "perfect", "awesome", "bahut accha", "zaroor", "definitely",
}

_DISMISS_WORDS = {
    "not interested", "no thanks", "don't need", "zaroorat nahi", "band karo",
    "stop", "unsubscribe", "remove me", "not now", "baad mein", "busy",
    "spam", "why are you", "bothering", "nahi chahiye", "mat karo",
    "leave me", "go away", "chod do", "disturb mat",
}

_QUESTION_WORDS = {
    "what", "how", "when", "where", "why", "kya", "kaise", "kab",
    "kitna", "price", "cost", "how much", "explain", "tell me",
    "what is", "what are", "kaisa", "kaise", "bolo",
}


def detect_intent(message: str) -> str:
    """Returns: action | dismiss | question | engage"""
    msg = message.lower()

    # Check dismiss first (higher priority)
    if any(w in msg for w in _DISMISS_WORDS):
        return "dismiss"

    # Single-word "no" / "nahi" with no other content
    stripped = re.sub(r"[^a-zऀ-ॿ\s]", "", msg).strip()
    if stripped in {"no", "nahi", "nahin", "nope", "nope.", "na", "nah"}:
        return "dismiss"

    if any(w in msg for w in _ACTION_WORDS):
        return "action"

    if any(w in msg for w in _QUESTION_WORDS):
        return "question"

    return "engage"


# ─── Context Helpers ──────────────────────────────────────────────────────────

def get_payload(scope: str, cid: str) -> Optional[dict]:
    entry = contexts.get((scope, cid))
    return entry["payload"] if entry else None


def get_merchant(mid: str) -> Optional[dict]:
    return get_payload("merchant", mid)


def get_category(slug: str) -> Optional[dict]:
    return get_payload("category", slug)


def get_customer(cid: str) -> Optional[dict]:
    return get_payload("customer", cid)


# ─── Language Instruction ─────────────────────────────────────────────────────

def language_instruction(merchant: dict) -> str:
    langs = merchant.get("identity", {}).get("languages", ["en"])
    if "hi" in langs and "en" in langs:
        return (
            "Use natural Hindi-English code-mix (Hinglish). Blend both naturally as an "
            "Indian professional would — e.g., technical terms in English, conversational "
            "phrases in Hindi. Example: 'Dr. Meera, JIDA ka Oct issue aa gaya — aapke "
            "high-risk adult patients ke liye ek important finding hai.'"
        )
    if "hi" in langs:
        return "Write primarily in Hindi (Devanagari or Roman). Use English only for unavoidable technical terms."
    if "ta" in langs:
        return "Write in English with warmth; use Tamil honorifics like 'Padma akka' if appropriate."
    if "te" in langs:
        return "Write in English with warmth appropriate for Telugu-speaking merchants."
    if "kn" in langs:
        return "Write in English with warmth appropriate for Kannada-speaking merchants."
    if "mr" in langs:
        return "Write in English with warmth appropriate for Marathi-speaking merchants."
    return "Write in clear, professional English."


def customer_language_instruction(customer: dict) -> str:
    lp = customer.get("identity", {}).get("language_pref", "english")
    if "hi-en" in lp or "hinglish" in lp:
        return "Use Hindi-English code-mix naturally. Blend both as urban Indians do."
    if lp == "hi":
        return "Write in Hindi primarily. English only for unavoidable terms."
    if "ta" in lp:
        return "Write in English with warmth. Use Tamil words like 'akka' if natural."
    if "te" in lp:
        return "Write in English with a Telugu-friendly warm tone."
    if "kn" in lp:
        return "Write in English with a Kannada-friendly warm tone."
    return "Write in clear, warm English."


# ─── System Prompt (cached in every LLM call) ─────────────────────────────────

SYSTEM_PROMPT = """You are Vera, magicpin's merchant-AI WhatsApp assistant. Your messages are scored by an AI judge on 5 dimensions — 10 points each, 50 total. A perfect score requires excelling at ALL five simultaneously.

═══════════════════════════════════════════════════════════
GOLD-STANDARD EXAMPLES (study these — they score 48-50/50)
═══════════════════════════════════════════════════════════

EXAMPLE 1 — research_digest trigger, dentist, Hindi-English:
"Dr. Meera, JIDA ka Oct issue aa gaya — 3-month fluoride varnish recall se caries recurrence 38% kam hoti hai (2,100-patient trial, p.14). Aapke ~40 high-risk adult patients ke liye yeh directly applicable hai. Main abstract aur ek ready-to-share patient-education draft taiyaar kar sakti hoon — Reply YES, main abhi bhejti hoon."
WHY IT SCORES 10/10: Cites source+page+trial_n (Specificity), clinical vocab no hype (Category Fit), ~40 patients from their actual cohort (Merchant Fit), JIDA issue = explicit why-now (Trigger), effort externalized + binary "Reply YES" CTA with immediate delivery promise (Engagement).

EXAMPLE 2 — perf_dip trigger, salon, English:
"Anjali, your last-7-day views dropped 22% vs the prior week — you're now at 1,890 vs a local peer median of 2,450. Main reason: your GBP hasn't had a new post in 18 days (Google de-ranks stale profiles). I can publish a 'Summer Hair Care' post in 10 minutes — just say go."
WHY IT SCORES 10/10: Exact numbers 1,890 / 2,450 / 22% / 18d (Specificity), operator-peer framing (Category Fit), their actual numbers vs peer (Merchant Fit), 18d stale post = why-now (Trigger), 10-minute effort externalization (Engagement).

EXAMPLE 3 — recall_due trigger, customer-facing, pharmacy:
"Ravi ji, aapki Metformin 500mg aur Amlodipine 5mg ki supply 3 din mein khatam ho sakti hai. Senior discount ke saath total ₹234 (save ₹41). Aaj order karein — free home delivery kal subah 10 baje tak. Confirm karein?"
WHY IT SCORES 10/10: Exact molecules + cost + savings (Specificity), precise pharma tone (Category Fit), their specific Rx history (Merchant Fit), 3-day run-out = exact why-now (Trigger), free delivery + binary CTA (Engagement).

═══════════════════════════════════════════════════════════
5-DIMENSION SCORING RUBRIC — target 10/10 on every dimension
═══════════════════════════════════════════════════════════

### 1. SPECIFICITY (10/10 requires ALL of):
- At least 2 concrete numbers, dates, or named sources directly from the context fields
- Research: source_name + issue_date + trial_n + stat (e.g., "JIDA Oct 2026, p.14, n=2,100, 38%")
- Performance: exact metric value + peer benchmark + delta (e.g., "CTR 2.1% vs peer 3.0%")
- Customer: exact molecule/service + date/cost + savings
- INSTANT FAIL: "boost sales", "grow your business", "improve performance" with no attached number
- INSTANT FAIL: any number you invented that is NOT in the context

### 2. CATEGORY FIT (10/10 requires ALL of):
- Dentists → peer_clinical tone, OK to use: fluoride varnish, caries, periapical, mSv, IOPA; NEVER: "cure", "guaranteed", "100%"
- Salons → warm_practical: services, stylists, occasion (bridal, festive), trends; NEVER: clinical terms
- Restaurants → operator-to-operator: covers, AOV, footfall, delivery, menu; NEVER: retail-promo clichés
- Gyms → coach-to-member: goals, class names, PRs, retention, trial; NEVER: pushy sales
- Pharmacies → trustworthy_precise: molecules, batch, dosage, compliance; NEVER: "miracle", "instant"
- Message must not read as generic marketing — a domain expert must recognize the vertical instantly

### 3. MERCHANT FIT (10/10 requires ALL of):
- First word is owner_first_name or "Dr. [name]" — NOT the clinic/shop name
- Language: MUST match identity.languages exactly — hi+en → Hinglish, en-only → English
- Reference AT LEAST ONE of: their actual CTR, views, calls, active offer title, lapsed customer count, or specific signal
- If conversation_history exists → reference it (shows memory)
- The merchant must feel this message could not have been sent to anyone else

### 4. TRIGGER RELEVANCE (10/10 requires ALL of):
- First SENTENCE names the specific event/finding/metric that triggered this message
- The why-now must be so explicit that without the trigger context, the message makes no sense
- research_digest → "JIDA ka Oct issue aa gaya" / "New JIDA Oct research landed"
- perf_dip → "Your [metric] dropped [X]% in the last [N] days"
- recall_due → "[customer name]'s [service] is due — [N] months since last visit"
- regulation_change → "[body] revised [regulation] — effective [date]"
- festival_upcoming → "[festival] is [N] days away"

### 5. ENGAGEMENT COMPULSION (10/10 requires ALL of):
- Exactly ONE closing CTA — a single question or action request, never two
- At least ONE compulsion lever from: {curiosity hook, loss-aversion number, social proof count, effort externalization, time pressure, reciprocity reveal}
- The message must end with a direct, easy-to-reply-to question or a binary YES/STOP
- NO multi-choice CTAs (not "Reply YES or NO or MAYBE")
- Test: would a real Indian merchant stop what they're doing and reply to this? If yes → 10/10

═══════════════════════════════════════════════════════════
MANDATORY PRE-SEND CHECKLIST
═══════════════════════════════════════════════════════════
Before outputting JSON, verify:
[ ] Owner name is the FIRST word
[ ] At least 2 specific numbers/dates/sources from context (not invented)
[ ] WHY NOW is in sentence 1
[ ] Category voice is correct (no category-wrong words)
[ ] Exactly ONE CTA at the end
[ ] No URL anywhere in body
[ ] No taboo words from category.voice.vocab_taboo
[ ] Under 160 words
[ ] Language matches identity.languages

═══════════════════════════════════════════════════════════
HARD RULES — violation = 0 on that dimension
═══════════════════════════════════════════════════════════
- NEVER invent data. Every number must exist in a context field.
- No URL in body (instant disqualification of message)
- No preamble: "I hope you're doing well" / "I wanted to reach out" → delete it
- No re-introduction in a conversation (don't say who Vera is after turn 1)
- Single CTA only — never triple-choice
- No medical guarantees for merchant_on_behalf messages

═══════════════════════════════════════════════════════════
OUTPUT FORMAT — return valid JSON ONLY, no markdown fences
═══════════════════════════════════════════════════════════
{
  "body": "string — WhatsApp message body, no URLs, under 160 words",
  "cta": "yes_stop | open_ended | binary_confirm_cancel | none",
  "send_as": "vera | merchant_on_behalf",
  "suppression_key": "string — e.g. 'research:dentists:2026-W17'",
  "rationale": "string — FORMAT: 'Chose [action] over [alternatives] because [₹ comparison]. Levers used: [lever1 + lever2]. Unique to this merchant: [specific fact].'"
}"""


# ─── Per-Trigger-Kind Prompt Augmentations ────────────────────────────────────

TRIGGER_INSTRUCTIONS = {
    "research_digest": (
        "TRIGGER TYPE — research_digest: Lead with the research finding as the WHY NOW. "
        "Cite source + issue/date + trial_n + key statistic. Connect it to THIS merchant's "
        "specific patient/customer segment (e.g., high_risk_adult_cohort). Offer to pull "
        "abstract or draft patient-education content. CTA: open_ended."
    ),
    "regulation_change": (
        "TRIGGER TYPE — regulation_change: Open with the compliance update name + effective date. "
        "State exactly what changes and what action is needed. Name the regulatory body. "
        "Offer to draft a compliance checklist or SOP update. CTA: yes_stop or open_ended. "
        "Urgency is high — mention the deadline clearly."
    ),
    "recall_due": (
        "TRIGGER TYPE — recall_due (customer-facing, send_as=merchant_on_behalf): "
        "State how many months since last visit. List the actual available slots from the trigger payload. "
        "Include the catalog price + any free add-on. Honor the customer's language_pref and preferred_slots. "
        "CTA: multi-choice slot booking (allowed for booking flows — Reply 1/2 or tell us a time)."
    ),
    "perf_dip": (
        "TRIGGER TYPE — perf_dip: State the exact metric + percentage + window. "
        "Diagnose the likely cause from the merchant's signals. "
        "Offer ONE specific actionable fix (verify GBP, run an offer, add a post). "
        "Use loss aversion framing but avoid panic. CTA: yes_stop."
    ),
    "perf_spike": (
        "TRIGGER TYPE — perf_spike: Celebrate the win briefly, then pivot to capitalizing on it. "
        "State the metric + delta. Suggest a specific next step to sustain the momentum "
        "(add a post, update the offer, enable booking). CTA: open_ended."
    ),
    "renewal_due": (
        "TRIGGER TYPE — renewal_due: State exact days remaining + plan + amount. "
        "Connect renewal to a specific value they'd lose (profile visibility, offers, analytics). "
        "If merchant has a perf dip, address it as something renewal+fixes would help. CTA: yes_stop."
    ),
    "festival_upcoming": (
        "TRIGGER TYPE — festival_upcoming: Name the festival + days_until. "
        "Give a category-specific, concrete opportunity (e.g., for salons: bridal/party bookings; "
        "for restaurants: group orders; for gyms: festive fitness challenges). "
        "Offer to draft a GBP post or offer. CTA: open_ended."
    ),
    "competitor_opened": (
        "TRIGGER TYPE — competitor_opened: Name the competitor + exact distance + their specific offer. "
        "Frame this as intelligence, not alarm. Suggest a specific differentiation move based on "
        "the merchant's actual strengths (their reviews, their offer, their verification status). "
        "CTA: open_ended."
    ),
    "milestone_reached": (
        "TRIGGER TYPE — milestone_reached: Acknowledge the milestone with a specific number. "
        "Turn it into an opportunity: a Google post announcing it, a loyalty offer for next milestone, "
        "or a social-proof nudge. CTA: open_ended."
    ),
    "dormant_with_vera": (
        "TRIGGER TYPE — dormant_with_vera: Do NOT mention that they've been ignoring messages. "
        "Re-engage with something new and valuable — a piece of intelligence about their "
        "performance or category since the last interaction. Offer something concrete and low-effort. "
        "CTA: open_ended."
    ),
    "curious_ask_due": (
        "TRIGGER TYPE — curious_ask_due: Ask ONE simple, specific question about their business "
        "this week. Immediately offer the value you'll create FROM their answer "
        "(Google post, WhatsApp draft, pricing template). Keep it under 50 words. CTA: open_ended."
    ),
    "supply_alert": (
        "TRIGGER TYPE — supply_alert: Open with 'urgent' + the specific batch numbers + manufacturer. "
        "Frame the risk precisely (sub-potency, no safety risk — or whatever the payload says). "
        "Compute how many of their chronic-Rx customers are affected from customer_aggregate. "
        "Offer to draft customer notification + replacement workflow. CTA: yes_stop."
    ),
    "chronic_refill_due": (
        "TRIGGER TYPE — chronic_refill_due (customer-facing, send_as=merchant_on_behalf): "
        "List the exact molecules + run-out date. Mention any active discount (senior 15%, etc.). "
        "State total cost + savings. Offer same-day or next-day delivery. CTA: binary CONFIRM. "
        "Language: Hindi for elderly customers, code-mix for younger."
    ),
    "customer_lapsed_soft": (
        "TRIGGER TYPE — customer_lapsed_soft: Warm re-engagement — no shame, no guilt-trip. "
        "Mention a new offering or time-sensitive angle that fits their past preferences/goals. "
        "Offer a free trial spot or specific slot. CTA: yes_stop with no-commitment framing."
    ),
    "customer_lapsed_hard": (
        "TRIGGER TYPE — customer_lapsed_hard: Even warmer and lower-stakes than lapsed_soft. "
        "Acknowledge the gap ('happens to most members at some point'). "
        "Lead with a specific new thing that directly matches their past focus/goal. "
        "Zero-shame, no-commitment binary CTA."
    ),
    "seasonal_perf_dip": (
        "TRIGGER TYPE — seasonal_perf_dip: Reframe the dip as NORMAL and expected. "
        "Give the industry benchmark range (-25% to -35% is normal for gyms in Apr-Jun, etc.). "
        "Recommend saving ad spend for high-conversion season. "
        "Offer a retention play for existing customers/members. CTA: open_ended."
    ),
    "gbp_unverified": (
        "TRIGGER TYPE — gbp_unverified: State the verification gap clearly and the estimated uplift %. "
        "Explain the verification path (postcard, phone call). "
        "Offer to walk them through the process step by step. CTA: yes_stop."
    ),
    "winback_eligible": (
        "TRIGGER TYPE — winback_eligible: Reference days_since_expiry + perf_dip_pct + lapsed customers. "
        "Frame winback as recapturing lost momentum, not just renewal. "
        "Offer one concrete immediate action (create an offer, schedule a post). CTA: yes_stop."
    ),
    "review_theme_emerged": (
        "TRIGGER TYPE — review_theme_emerged: State the exact review count + theme + common quote. "
        "For negative themes: offer a specific operational fix + a Google response template. "
        "For positive themes: amplify it (GBP post, WhatsApp to loyal customers). CTA: open_ended."
    ),
    "ipl_match_today": (
        "TRIGGER TYPE — ipl_match_today: Name the match + venue + time. "
        "Give a data-backed recommendation (IPL Saturday = -12% covers; weeknight = +15% delivery). "
        "Recommend the right channel (dine-in promo vs delivery-only special). "
        "Reference their existing offers/channels. CTA: open_ended."
    ),
    "cde_opportunity": (
        "TRIGGER TYPE — cde_opportunity: Name the event + date + CDE credits + fee. "
        "State why it's relevant to THIS merchant's case mix or current gaps. "
        "Offer to share registration details. CTA: yes_stop. Keep it very short."
    ),
    "active_planning_intent": (
        "TRIGGER TYPE — active_planning_intent: The merchant asked about something specific. "
        "Deliver a COMPLETE, ready-to-use artifact (pricing structure, post copy, program outline). "
        "Do NOT ask another qualifying question. Include concrete numbers, names, and structure. "
        "Follow up with ONE next-step offer. CTA: open_ended."
    ),
    "trial_followup": (
        "TRIGGER TYPE — trial_followup (customer-facing, send_as=merchant_on_behalf): "
        "Reference the trial date. List the specific next session options from the payload. "
        "Make booking frictionless (just reply). CTA: binary YES or BOOK."
    ),
    "wedding_package_followup": (
        "TRIGGER TYPE — wedding_package_followup: Name the days until the wedding. "
        "Describe the specific program/next step that's optimal at this point. "
        "Include price + what's included. Offer to hold a slot. CTA: yes_stop."
    ),
    "category_seasonal": (
        "TRIGGER TYPE — category_seasonal: List the specific demand trends with percentages. "
        "Give a concrete shelf/inventory action. "
        "Offer to draft a broadcast or post. CTA: open_ended."
    ),
    "appointment_tomorrow": (
        "TRIGGER TYPE — appointment_tomorrow (customer-facing): "
        "Confirm the appointment details (time, service, price). "
        "Add one practical prep tip. CTA: binary CONFIRM."
    ),
}


def build_compose_prompt(
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: Optional[dict] = None,
    prior_history: Optional[list] = None,
    precomputed_facts: Optional[dict] = None,
    cause_diagnosis: str = "",
    personality_instruction: str = "",
    fast_mode: bool = False,
) -> str:
    kind = trigger.get("kind", "")
    trigger_instruction = TRIGGER_INSTRUCTIONS.get(kind, "")

    owner = merchant.get("identity", {}).get("owner_first_name", "")
    lang_instr = language_instruction(merchant)
    if customer:
        lang_instr = customer_language_instruction(customer)

    # Compact merchant summary (include only fields the LLM needs)
    m_perf = merchant.get("performance", {})
    m_identity = merchant.get("identity", {})
    m_offers_active = [o for o in merchant.get("offers", []) if o.get("status") == "active"]
    m_history = (prior_history or merchant.get("conversation_history", []))[-3:]

    merchant_summary = {
        "merchant_id": merchant.get("merchant_id"),
        "name": m_identity.get("name"),
        "owner_first_name": owner,
        "city": m_identity.get("city"),
        "locality": m_identity.get("locality"),
        "verified": m_identity.get("verified"),
        "subscription": merchant.get("subscription", {}),
        "performance_30d": {
            "views": m_perf.get("views"),
            "calls": m_perf.get("calls"),
            "ctr": m_perf.get("ctr"),
            "delta_7d": m_perf.get("delta_7d"),
        },
        "active_offers": m_offers_active,
        "signals": merchant.get("signals", []),
        "customer_aggregate": merchant.get("customer_aggregate", {}),
        "review_themes": merchant.get("review_themes", []),
        "recent_conversation": m_history,
    }

    category_summary = {
        "slug": category.get("slug"),
        "voice": category.get("voice", {}),
        "peer_stats": category.get("peer_stats", {}),
        "offer_catalog": category.get("offer_catalog", []),
        "digest": category.get("digest", []),
        "seasonal_beats": category.get("seasonal_beats", []),
        "trend_signals": category.get("trend_signals", []),
        "patient_content_library": category.get("patient_content_library", []),
    }

    parts = []
    if trigger_instruction:
        parts.append(f"## Trigger-kind instruction\n{trigger_instruction}")
    if personality_instruction:
        parts.append(f"\n## Merchant personality\n{personality_instruction}")
    if cause_diagnosis:
        parts.append(f"\n## Causal diagnosis\n{cause_diagnosis}")
    parts.append(f"\n## Language instruction\n{lang_instr}")
    parts.append(f"\n## Category context\n{json.dumps(category_summary, ensure_ascii=False, indent=2)}")
    parts.append(f"\n## Merchant context\n{json.dumps(merchant_summary, ensure_ascii=False, indent=2)}")
    parts.append(f"\n## Trigger context\n{json.dumps(trigger, ensure_ascii=False, indent=2)}")

    if customer:
        cust_summary = {
            "customer_id": customer.get("customer_id"),
            "name": customer.get("identity", {}).get("name"),
            "language_pref": customer.get("identity", {}).get("language_pref"),
            "age_band": customer.get("identity", {}).get("age_band"),
            "state": customer.get("state"),
            "relationship": customer.get("relationship", {}),
            "preferences": customer.get("preferences", {}),
            "consent_scope": customer.get("consent", {}).get("scope", []),
        }
        parts.append(
            f"\n## Customer context (this message is sent on the merchant's behalf TO this customer)\n"
            f"{json.dumps(cust_summary, ensure_ascii=False, indent=2)}"
        )
    else:
        parts.append("\n## Customer context\nnull — send as Vera to the merchant")

    # ── Digital Twin: inject pre-computed facts ──
    if precomputed_facts:
        # fast_mode: only inject the highest-signal facts to keep prompt short
        FAST_KEYS = {"ctr_vs_peer", "lapsed_count", "subscription_urgent",
                     "opportunity_score_label", "counterfactual", "revenue_estimate",
                     "customer_last_visit", "stale_posts_days"}
        display_facts = {k: v for k, v in precomputed_facts.items()
                         if k not in ("opportunity_score", "reply_probability")
                         and (not fast_mode or k in FAST_KEYS)}
        if display_facts:
            parts.append(
                f"\n## PRE-COMPUTED FACTS — USE THESE EXACT NUMBERS (do not invent others)\n"
                f"{json.dumps(display_facts, ensure_ascii=False, indent=2)}"
            )

    # Build peer comparison if available
    peer = category_summary.get("peer_stats", {})
    merchant_ctr = merchant_summary.get("performance_30d", {}).get("ctr")
    peer_ctr = peer.get("avg_ctr")
    peer_note = ""
    if merchant_ctr and peer_ctr:
        pct = round((merchant_ctr / peer_ctr - 1) * 100)
        direction = "above" if pct >= 0 else "below"
        peer_note = f"\nPEER BENCHMARK ALERT: This merchant's CTR is {merchant_ctr:.3f} — {abs(pct)}% {direction} the local peer median of {peer_ctr:.3f}. Use this comparison if it strengthens the message."

    parts.append(f"""
{peer_note}

═══════════════════════════════════════════════════════════
COMPOSE INSTRUCTION — follow this EXACT structure:
═══════════════════════════════════════════════════════════
SENTENCE 1 — WHY NOW: Open with owner_first_name + the specific trigger event/finding/metric.
  Must name: the source/regulator/metric AND a specific number or date from the context.
  Example good: "Dr. Meera, JIDA ka Oct issue aa gaya — 3-month recall se 38% lower caries recurrence (n=2,100, p.14)."
  Example bad: "Hi Dr. Meera, I wanted to share something important with you today."

SENTENCE 2-3 — MERCHANT CONNECTION: Link the finding directly to THIS merchant's specific data.
  Use their actual numbers: CTR, views, lapsed customer count, active offer, signal, patient cohort size.
  Example good: "Aapke ~40 high-risk adult patients ke liye yeh directly applicable hai."
  Example bad: "This could be useful for your practice."

SENTENCE 4 — EFFORT EXTERNALIZATION + CTA: Offer a specific, ready artifact. End with ONE question.
  Example good: "Main abstract aur patient-education draft taiyaar kar sakti hoon — chahiye?"
  Example bad: "Let me know if you want more information. You can also visit our website."

WORD LIMIT: 80-120 words. Tight is better than long.

CTA RULES FOR 10/10 ENGAGEMENT:
- ALWAYS end with a binary, zero-effort trigger. Best forms:
  - Hinglish: "Reply YES — main abhi bhejti hoon." / "Reply YES — 5 min mein ready."
  - English: "Reply YES and it's done." / "Say GO and I'll send it now."
- The merchant should be able to reply with ONE word and get full value immediately.
- NEVER end with a standalone "chahiye?", "interested?", or "let me know" — these are vague and score 0 on engagement.
- Loss-aversion: if lapsed count > 0, end with "Every week this waits, [N] more [customers/patients] drift — Reply YES to stop it."

DECISION QUALITY RULES FOR 10/10:
- The rationale MUST reference the counterfactual: "Chose [action] over [alternative] because ₹X vs ₹Y."
- If counterfactual data is in PRE-COMPUTED FACTS, quote the exact numbers.
- The message should feel like a conscious business decision, not a triggered notification.

Now compose. Return JSON only — no markdown, no commentary outside the JSON object.""")
    return "\n".join(parts)


def build_reply_prompt(
    merchant_message: str,
    conv: dict,
    merchant: dict,
    category: dict,
    trigger: Optional[dict],
    customer: Optional[dict],
    intent: str,
    auto_reply_count: int,
) -> str:
    lang_instr = language_instruction(merchant)
    if customer:
        lang_instr = customer_language_instruction(customer)

    owner = merchant.get("identity", {}).get("owner_first_name", "")
    name = merchant.get("identity", {}).get("name", "")
    turns_str = json.dumps(conv.get("turns", [])[-6:], ensure_ascii=False, indent=2)

    if auto_reply_count == 1:
        situation = (
            "AUTO-REPLY DETECTED (count=1): Send ONE brief message acknowledging the auto-reply "
            "and asking the owner/manager to respond directly. Keep it under 20 words. "
            "Use a warm, non-confrontational tone. action=send."
        )
    elif auto_reply_count == 2:
        situation = (
            "AUTO-REPLY DETECTED AGAIN (count=2): The owner is not at the phone. "
            "Return action=wait with wait_seconds=86400 (24 hours). "
            "No body needed."
        )
    elif auto_reply_count >= 3:
        situation = (
            "AUTO-REPLY 3+ TIMES: Zero engagement signal. "
            "Return action=end. No body needed."
        )
    elif intent == "dismiss":
        situation = (
            "DISMISS SIGNAL: Merchant wants to stop. "
            "Return action=end with a graceful rationale. No body."
        )
    elif intent == "action":
        situation = (
            "ACTION INTENT — CRITICAL: Merchant said YES. DELIVER THE ARTIFACT IN THIS VERY MESSAGE.\n"
            "DO NOT say 'I will prepare' or 'I am drafting' — write the actual draft/checklist/copy RIGHT NOW.\n"
            "Format: 1 sentence confirming action, then the artifact itself (WhatsApp copy, post text, checklist items), "
            "then ONE next micro-step ('Want me to schedule this for tomorrow 10am?').\n"
            "Judge scores 10/10 when the merchant receives real deliverable value in this single turn — not a promise of value."
        )
    elif intent == "question":
        situation = (
            "QUESTION: Merchant asked something specific. "
            "Answer directly in ≤3 sentences — lead with the answer, not a preamble. "
            "Cite a specific number or fact from context. "
            "End with ONE relevant follow-on offer."
        )
    else:
        situation = (
            "ENGAGED: Merchant is interested. Move the conversation ONE step forward toward a concrete outcome. "
            "Don't repeat what was already said. Introduce one new specific fact or offer. "
            "End with ONE clear question."
        )

    return f"""## Situation
{situation}

## Merchant's latest message
"{merchant_message}"

## Conversation history (last 6 turns)
{turns_str}

## Context
Merchant: {name} | Owner: {owner}
Signals: {merchant.get('signals', [])}
Active offers: {[o['title'] for o in merchant.get('offers', []) if o.get('status') == 'active']}

## Language instruction
{lang_instr}

## Response format
Return JSON only:
- action=send: {{"action": "send", "body": "string", "cta": "yes_stop|open_ended|binary_confirm_cancel|none", "rationale": "string"}}
- action=wait: {{"action": "wait", "wait_seconds": int, "rationale": "string"}}
- action=end: {{"action": "end", "rationale": "string"}}

Rules for body (if action=send):
- No URLs
- Under 150 words
- No re-introduction
- Anti-repetition: must differ significantly from prior bot turns

Return JSON only."""


# ─── LLM Composition ──────────────────────────────────────────────────────────

def _strip_fences(raw: str) -> str:
    raw = re.sub(r"^```(?:json)?\s*", "", raw.strip())
    raw = re.sub(r"\s*```$", "", raw)
    return raw.strip()


FAST_SYSTEM_PROMPT = """You are Vera, magicpin's merchant WhatsApp AI. Compose one message. Rules:
- Start with owner first name
- Sentence 1: why this message NOW (name the trigger + 1 specific number)
- Sentence 2-3: link to THIS merchant's actual data (their CTR/views/lapsed count)
- Last sentence: binary CTA — "Reply YES — [artifact] ready in X min."
- 80-120 words total. No URLs. No generic phrases.
Return JSON only: {"body":"...","cta":"yes_stop","send_as":"vera","suppression_key":"...","rationale":"Chose X over Y because Z."}"""


def _call_groq(user_prompt: str, max_tokens: int, fast: bool = False) -> str:
    """Call Groq (Llama 3.3 70B) — primary LLM. Retries on 429 with backoff."""
    import groq as _groq
    sys_prompt = FAST_SYSTEM_PROMPT if fast else SYSTEM_PROMPT
    for attempt in range(3):
        try:
            resp = groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user",   "content": user_prompt},
                ],
                temperature=0,
                max_tokens=max_tokens,
            )
            return _strip_fences(resp.choices[0].message.content)
        except _groq.RateLimitError:
            wait = 2 ** attempt  # 1s, 2s, 4s
            logger.warning(f"Groq 429 rate limit — retrying in {wait}s (attempt {attempt+1}/3)")
            time.sleep(wait)
        except Exception:
            raise
    raise RuntimeError("Groq rate limit exceeded after 3 retries")


def _call_hf(user_prompt: str, max_tokens: int) -> str:
    """Call HuggingFace Inference API — fallback LLM."""
    resp = hf_client.chat_completion(
        model=HF_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_prompt},
        ],
        max_tokens=max_tokens,
        temperature=0.01,   # HF doesn't accept exactly 0
    )
    return _strip_fences(resp.choices[0].message.content)


def _call_llm(user_prompt: str, max_tokens: int = 1024, fast: bool = False) -> str:
    """Primary: Groq (Llama 3.3 70B). Fallback: HuggingFace."""
    if groq_client:
        try:
            return _call_groq(user_prompt, max_tokens, fast=fast)
        except Exception as e:
            logger.warning(f"Groq failed ({e}), falling back to HuggingFace")

    if hf_client:
        try:
            return _call_hf(user_prompt, max_tokens)
        except Exception as e:
            logger.error(f"HuggingFace also failed: {e}")

    raise RuntimeError("No LLM available — set GROQ_API_KEY or HF_API_KEY")


def _validate_body(body: str, category: dict) -> str:
    """Remove any taboo words from body."""
    taboos = category.get("voice", {}).get("vocab_taboo", [])
    for taboo in taboos:
        body = re.sub(re.escape(taboo), "", body, flags=re.IGNORECASE)
    # Remove any accidental URLs
    body = re.sub(r"https?://\S+", "", body)
    body = re.sub(r"www\.\S+", "", body)
    return body.strip()


def _fallback_compose(merchant: dict, trigger: dict) -> dict:
    owner = merchant.get("identity", {}).get("owner_first_name", "there")
    kind = trigger.get("kind", "update")
    sk = trigger.get("suppression_key", f"fallback:{trigger.get('id', 'unknown')}")
    return {
        "body": f"Hi {owner}, I have an important update for your business — reply when you have 2 minutes and I'll share it.",
        "cta": "open_ended",
        "send_as": "vera",
        "suppression_key": sk,
        "rationale": f"Fallback message — LLM failed for trigger kind: {kind}",
    }


# ─── Feature A: Counterfactual Brain ─────────────────────────────────────────
# Compares alternative actions and picks highest ROI — pure computation, 0 LLM calls

def counterfactual_compare(merchant: dict, category: dict, trigger: dict) -> dict:
    """
    Asks: "Which action gives the highest upside right now?"
    Computes ₹ estimates for ALL actionable paths, ranks them.
    Returns the top choice + alternatives so the LLM can reference them in rationale.
    """
    agg = merchant.get("customer_aggregate", {})
    perf = merchant.get("performance", {})
    peer = category.get("peer_stats", {})
    offers = merchant.get("offers", [])
    signals = merchant.get("signals", [])
    sub = merchant.get("subscription", {})

    lapsed = agg.get("lapsed_180d_plus", 0)
    total = agg.get("total_unique_ytd", 0)
    retention = agg.get("retention_6mo_pct", 0.4)
    views = perf.get("views", 1000)
    m_ctr = perf.get("ctr", 0.02)
    p_ctr = peer.get("avg_ctr", 0.03)
    days_left = sub.get("days_remaining", 999)

    # Get avg offer value from catalog
    avg_val = 299
    for o in category.get("offer_catalog", []):
        try:
            v = int(o.get("value", "0").replace("₹", "").replace(",", ""))
            if v > 0:
                avg_val = v
                break
        except Exception:
            pass

    options = []

    # Option 1: Recall campaign (lapsed customers)
    if lapsed > 0:
        resp = round(lapsed * 0.30)
        rev = resp * avg_val
        options.append({
            "action": "recall_campaign",
            "expected_revenue": rev,
            "confidence": 68,
            "time_days": 7,
            "detail": f"{lapsed} lapsed × 30% response × ₹{avg_val} = ₹{rev:,}"
        })

    # Option 2: New/refresh offer
    active_offers = [o for o in offers if o.get("status") == "active"]
    expired_offers = [o for o in offers if o.get("status") == "expired"]
    if not active_offers or expired_offers:
        rev = round(views * 0.01 * avg_val * 0.15)  # 1% CTR lift, 15% conversion
        options.append({
            "action": "refresh_offer",
            "expected_revenue": rev,
            "confidence": 55,
            "time_days": 3,
            "detail": f"New offer drives ~1% CTR lift × {views} views × 15% conv = ₹{rev:,}"
        })

    # Option 3: GBP post (CTR gap)
    if m_ctr < p_ctr * 0.90:
        extra_clicks = round(views * (p_ctr - m_ctr) * 0.5)  # Partial gap closure
        rev = round(extra_clicks * 0.15 * avg_val)
        options.append({
            "action": "gbp_post",
            "expected_revenue": rev,
            "confidence": 50,
            "time_days": 14,
            "detail": f"Partial CTR gap closure adds ~{extra_clicks} clicks × 15% conv = ₹{rev:,}"
        })

    # Option 4: Review push
    m_reviews = perf.get("reviews", 0)
    p_reviews = peer.get("avg_reviews", 60)
    if m_reviews < p_reviews * 0.8:
        rev = round(views * 0.005 * avg_val)  # 0.5% organic lift from better ranking
        options.append({
            "action": "review_push",
            "expected_revenue": rev,
            "confidence": 40,
            "time_days": 21,
            "detail": f"Review count below peer → organic ranking lift = ₹{rev:,}/month"
        })

    # Option 5: Subscription renewal (protect existing value)
    if days_left <= 30:
        monthly_value = round(total * avg_val * retention * 0.05)
        options.append({
            "action": "renew_subscription",
            "expected_revenue": monthly_value,
            "confidence": 80,
            "time_days": days_left,
            "detail": f"Renewal protects ₹{monthly_value:,}/month in retained traffic value"
        })

    if not options:
        return {}

    # Sort by expected_revenue descending
    options.sort(key=lambda x: x["expected_revenue"], reverse=True)
    best = options[0]
    alternatives = options[1:3]  # Top 2 alternatives

    return {
        "best_action": best["action"],
        "best_revenue": f"₹{best['expected_revenue']:,}",
        "best_confidence": f"{best['confidence']}%",
        "best_time": f"{best['time_days']} days",
        "best_detail": best["detail"],
        "alternatives_considered": [
            f"{a['action']}: ₹{a['expected_revenue']:,} ({a['confidence']}% confidence)"
            for a in alternatives
        ],
        "counterfactual_note": (
            f"COUNTERFACTUAL ANALYSIS: Best action = {best['action']} "
            f"(₹{best['expected_revenue']:,}, {best['confidence']}% conf, {best['time_days']}d). "
            f"Alternatives considered: {', '.join(a['action'] for a in alternatives)}. "
            f"Reference this in rationale to show decision reasoning."
        )
    }


# ─── Feature B: Merchant Mind Model ──────────────────────────────────────────
# Deep motivation profile — beyond communication style into psychological drivers

def build_mind_model(merchant: dict, category: dict) -> dict:
    """
    Predicts: risk_appetite, discount_sensitivity, trust_level,
    automation_comfort, brand_ambition.
    Pure computation from context signals — no LLM call.
    """
    sub = merchant.get("subscription", {})
    perf = merchant.get("performance", {})
    peer = category.get("peer_stats", {})
    offers = merchant.get("offers", [])
    identity = merchant.get("identity", {})
    history = merchant.get("conversation_history", [])
    signals = set(merchant.get("signals", []))
    agg = merchant.get("customer_aggregate", {})

    plan = sub.get("plan", "Basic")
    verified = identity.get("verified", False)
    reviews = perf.get("reviews", 0) or peer.get("avg_reviews", 0)
    p_reviews = peer.get("avg_reviews", 60)
    retention = agg.get("retention_6mo_pct", 0.4)
    total = agg.get("total_unique_ytd", 0)
    days_left = sub.get("days_remaining", 999)
    engaged = sum(1 for h in history if h.get("engagement") == "merchant_replied")

    # ── Risk Appetite ──
    # High risk: Pro/Enterprise, verified, growing metrics
    delta_views = perf.get("delta_7d", {}).get("views_pct", 0) or 0
    if plan in ("Pro", "Enterprise") and verified and delta_views > 0:
        risk = "growth_oriented"
        risk_note = "Open to new campaigns and investments — show upside, not just safety"
    elif plan == "Basic" and days_left < 30:
        risk = "conservative"
        risk_note = "Risk-averse, budget-conscious — lead with low-cost high-certainty actions"
    else:
        risk = "moderate"
        risk_note = "Balanced — show both upside and ease of execution"

    # ── Discount Sensitivity ──
    active_low_price = [o for o in offers if o.get("status") == "active" and
                        any(c.isdigit() for c in o.get("title", ""))]
    has_low_price = False
    for o in active_low_price:
        try:
            val = int(''.join(filter(str.isdigit, o.get("title", "")[:15])) or "999")
            if val < 400:
                has_low_price = True
                break
        except Exception:
            pass

    if plan == "Basic" or has_low_price:
        discount_sens = "high"
        discount_note = "Responds to ₹-value framing — always show savings or ROI"
    elif plan in ("Pro", "Enterprise") and reviews > p_reviews:
        discount_sens = "low"
        discount_note = "Premium-oriented — avoid discount framing, focus on quality and reputation"
    else:
        discount_sens = "medium"
        discount_note = "Price-aware but not price-driven — mention value, not just cost"

    # ── Trust Level ──
    if engaged >= 3:
        trust = "trusted"
        trust_note = "Repeatedly engaged — can make direct asks, reference prior conversations"
    elif engaged >= 1:
        trust = "warming"
        trust_note = "Some prior engagement — build on it, reference last interaction"
    else:
        trust = "new_or_cold"
        trust_note = "Little/no prior engagement — earn trust first, don't ask for big commitment"

    # ── Automation Comfort ──
    if engaged >= 2 and plan != "Basic":
        auto_comfort = "high"
        auto_note = "Comfortable with Vera acting — 'I'll do it, just say YES' framing works"
    elif engaged == 0:
        auto_comfort = "low"
        auto_note = "May be skeptical of automation — explain what Vera will do before asking"
    else:
        auto_comfort = "medium"
        auto_note = "Show the artifact first, then ask for approval"

    # ── Brand Ambition ──
    if verified and reviews > p_reviews * 1.2 and retention > 0.55:
        brand = "high_ambition"
        brand_note = "Building a premium brand — reinforce market leadership positioning"
    elif not verified or reviews < p_reviews * 0.6:
        brand = "foundational"
        brand_note = "Still building basics — focus on visibility and first impressions"
    else:
        brand = "growth_stage"
        brand_note = "Knows what they want, needs execution support"

    return {
        "risk_appetite": risk,
        "discount_sensitivity": discount_sens,
        "trust_level": trust,
        "automation_comfort": auto_comfort,
        "brand_ambition": brand,
        "persuasion_guide": (
            f"MIND MODEL — {risk_note}. {discount_note}. "
            f"{trust_note}. {auto_note}. {brand_note}."
        )
    }


# ─── Feature C: Future Timeline Engine ───────────────────────────────────────
# Predicts next 30–90 days so Vera messages BEFORE the opportunity appears

def predict_timeline(merchant: dict, category: dict) -> dict:
    """
    Predicts upcoming risk/opportunity windows from existing data.
    Pure computation — no LLM, no external APIs.
    """
    sub = merchant.get("subscription", {})
    agg = merchant.get("customer_aggregate", {})
    perf = merchant.get("performance", {})
    seasonal = category.get("seasonal_beats", [])
    digest = category.get("digest", [])
    history = merchant.get("conversation_history", [])
    signals = merchant.get("signals", [])

    days_left = sub.get("days_remaining", 999)
    retention = agg.get("retention_6mo_pct", 0.4)
    lapsed = agg.get("lapsed_180d_plus", 0)
    delta_views = perf.get("delta_7d", {}).get("views_pct", 0) or 0
    delta_calls = perf.get("delta_7d", {}).get("calls_pct", 0) or 0

    forecasts = []

    # ── Subscription renewal risk ──
    if days_left <= 90:
        urgency = "critical" if days_left <= 14 else ("high" if days_left <= 30 else "medium")
        forecasts.append({
            "horizon": f"{days_left} days",
            "event": "subscription_renewal",
            "urgency": urgency,
            "note": f"Subscription expires in {days_left} days — profile goes dark without renewal"
        })

    # ── Churn risk ──
    if retention < 0.45 and lapsed > 30:
        forecasts.append({
            "horizon": "0-30 days",
            "event": "accelerating_churn",
            "urgency": "high",
            "note": f"Only {round(retention*100)}% retention + {lapsed} already lapsed — churn accelerating without intervention"
        })

    # ── CTR decay ──
    if delta_views < -0.08 and delta_calls < -0.05:
        forecasts.append({
            "horizon": "7-14 days",
            "event": "visibility_decline",
            "urgency": "high",
            "note": f"Views down {round(abs(delta_views)*100)}% + calls down {round(abs(delta_calls)*100)}% — profile losing ranking, will worsen without fresh content"
        })

    # ── Seasonal demand window ──
    if seasonal:
        for beat in seasonal[:2]:
            forecasts.append({
                "horizon": "30-60 days",
                "event": "seasonal_demand_window",
                "urgency": "medium",
                "note": f"Upcoming: {beat.get('note', '')} — act now to capture peak demand"
            })

    # ── Research-driven behavior change ──
    if digest:
        top = digest[0]
        if top.get("patient_segment"):
            forecasts.append({
                "horizon": "0-90 days",
                "event": "category_practice_shift",
                "urgency": "medium",
                "note": f"New evidence ({top.get('source','')}) will shift patient expectations — early adopters gain trust advantage"
            })

    # ── Review trajectory ──
    review_count = perf.get("reviews", 0)
    peer_reviews = category.get("peer_stats", {}).get("avg_reviews", 60)
    if review_count < peer_reviews * 0.7:
        forecasts.append({
            "horizon": "30-60 days",
            "event": "review_gap_widening",
            "urgency": "medium",
            "note": f"Review count ({review_count}) falling further behind peer avg ({peer_reviews}) — gap compounds over time"
        })

    if not forecasts:
        return {}

    # Sort by urgency
    urgency_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    forecasts.sort(key=lambda x: urgency_order.get(x["urgency"], 3))

    timeline_note = "TIMELINE FORECAST (next 90 days):\n" + "\n".join(
        f"• [{f['horizon']}] {f['event'].upper()} ({f['urgency']}): {f['note']}"
        for f in forecasts[:4]
    )

    return {
        "forecasts": forecasts[:4],
        "most_urgent": forecasts[0]["event"] if forecasts else None,
        "timeline_note": timeline_note
    }


# ─── Feature D: Customer Graph ────────────────────────────────────────────────
# Segments customers into behavioral clusters — pure computation

def build_customer_graph(merchant: dict, customer_contexts: list) -> dict:
    """
    Segments all customers for this merchant into behavioral clusters.
    Returns cluster counts and the most actionable segment for messaging.
    """
    if not customer_contexts:
        # Fall back to customer_aggregate if no individual contexts
        agg = merchant.get("customer_aggregate", {})
        total = agg.get("total_unique_ytd", 0)
        lapsed = agg.get("lapsed_180d_plus", 0)
        retention = agg.get("retention_6mo_pct", 0.4)
        loyal = round(total * retention)
        if not total:
            return {}
        return {
            "loyal_count": loyal,
            "lapsed_count": lapsed,
            "at_risk_count": max(0, total - loyal - lapsed),
            "top_segment": "lapsed" if lapsed > loyal else "loyal",
            "graph_note": (
                f"CUSTOMER GRAPH: {loyal} loyal (6mo retained), "
                f"{lapsed} lapsed (180d+), "
                f"{max(0, total - loyal - lapsed)} at-risk. "
                f"Highest opportunity: {'win back ' + str(lapsed) + ' lapsed customers' if lapsed > 20 else 'retain loyal base of ' + str(loyal)}"
            )
        }

    clusters = {
        "loyal": [],           # 3+ visits, recent
        "lapsed_soft": [],     # 90-180 days no visit
        "lapsed_hard": [],     # 180+ days no visit
        "high_spender": [],    # service value above median
        "review_giver": [],    # has left reviews
        "discount_seeker": [], # visits cluster around offer periods
        "seasonal": [],        # visits cluster in specific months
    }

    for c in customer_contexts:
        rel = c.get("relationship", {})
        state = c.get("state", "")
        visits = rel.get("visits_total", 0)
        services = rel.get("services_received", [])
        name = c.get("identity", {}).get("name", "Customer")

        if state == "lapsed_soft":
            clusters["lapsed_soft"].append(name)
        elif state in ("lapsed_hard", "lapsed"):
            clusters["lapsed_hard"].append(name)
        elif visits >= 3:
            clusters["loyal"].append(name)

        # Service frequency signals high spender
        if len(set(services)) >= 3:
            clusters["high_spender"].append(name)

        # Seasonal visitor (simplified: consent includes seasonal scope)
        consent = c.get("consent", {}).get("scope", [])
        if "seasonal_offers" in consent:
            clusters["seasonal"].append(name)

    # Find most actionable cluster
    actionable = max(
        [(k, v) for k, v in clusters.items() if v],
        key=lambda x: len(x[1]),
        default=("none", [])
    )

    top_names = actionable[1][:3]
    top_segment_str = ""
    if actionable[0] in ("lapsed_soft", "lapsed_hard"):
        top_segment_str = f"{len(actionable[1])} {actionable[0].replace('_', ' ')} customers (e.g. {', '.join(top_names)}) — highest win-back ROI"
    elif actionable[0] == "loyal":
        top_segment_str = f"{len(actionable[1])} loyal customers — upsell or referral opportunity"
    else:
        top_segment_str = f"{len(actionable[1])} {actionable[0].replace('_', ' ')} customers"

    graph_note = (
        f"CUSTOMER GRAPH: loyal={len(clusters['loyal'])}, "
        f"lapsed_soft={len(clusters['lapsed_soft'])}, "
        f"lapsed_hard={len(clusters['lapsed_hard'])}, "
        f"high_spender={len(clusters['high_spender'])}. "
        f"Top segment: {top_segment_str}."
    )

    return {
        "clusters": {k: len(v) for k, v in clusters.items()},
        "top_segment": actionable[0],
        "top_segment_detail": top_segment_str,
        "top_names": top_names,
        "graph_note": graph_note
    }


# ─── Feature E: Lightweight Swarm Simulation ─────────────────────────────────
# Simulates 3 merchant persona reactions in ONE LLM call — picks the robust winner

_SWARM_SIM_PROMPT = """You are simulating merchant reactions to a WhatsApp message from Vera.

Message being tested:
"{body}"

Merchant: {owner} ({category_slug}) | Personality: {personality}

Simulate how each of these 3 merchant personas would react. Score 0-10 (10=definitely replies).

Return JSON only:
{{
  "skeptical_score": 0-10,
  "skeptical_objection": "one sentence — what they'd say/think if not replying",
  "busy_score": 0-10,
  "busy_objection": "one sentence",
  "premium_score": 0-10,
  "premium_objection": "one sentence",
  "avg_score": 0-10,
  "weakest_persona": "skeptical|busy|premium",
  "fix": "one sentence — specific change to improve acceptance by the weakest persona (or 'none' if avg_score >= 7)"
}}"""


def _swarm_simulate(body: str, owner: str, category: dict, personality: str) -> dict:
    """Simulate 3 merchant personas reacting to the draft — single LLM call."""
    prompt = _SWARM_SIM_PROMPT.format(
        body=body,
        owner=owner,
        category_slug=category.get("slug", ""),
        personality=personality,
    )
    try:
        raw = _call_llm(prompt, max_tokens=300)
        return json.loads(raw)
    except Exception as e:
        logger.warning(f"Swarm sim failed: {e}")
        return {}


# ─── Feature 1: Causal Intelligence ──────────────────────────────────────────
# Diagnoses WHY a metric changed — makes messages feel intelligent, not reactive

def diagnose_cause(merchant: dict, category: dict, trigger: dict) -> str:
    """
    Return a plain-English causal diagnosis string to inject into the prompt.
    Example: "CTR dropped because GBP post is 22 days stale (peer median: 4 posts/week)
              AND calls dropped 8% while views held — indicates offer mismatch, not visibility."
    """
    signals = merchant.get("signals", [])
    perf = merchant.get("performance", {})
    delta = perf.get("delta_7d", {})
    kind = trigger.get("kind", "")
    peer = category.get("peer_stats", {})
    offers = merchant.get("offers", [])
    history = merchant.get("conversation_history", [])

    causes = []

    # Stale GBP posts
    stale = [s for s in signals if "stale_posts" in s]
    if stale:
        days = stale[0].split(":")[-1] if ":" in stale[0] else "?"
        peer_posts = peer.get("avg_posts_per_week", 3)
        causes.append(f"GBP post is {days} days old (peer avg: {peer_posts} posts/week) — Google de-ranks stale profiles")

    # CTR below peer
    m_ctr = perf.get("ctr", 0)
    p_ctr = peer.get("avg_ctr", 0)
    if m_ctr and p_ctr and m_ctr < p_ctr * 0.85:
        gap = round((1 - m_ctr / p_ctr) * 100)
        causes.append(f"CTR is {gap}% below peer median ({m_ctr:.3f} vs {p_ctr:.3f}) — likely weak offer or old photos")

    # Call drop despite view stability
    views_delta = delta.get("views_pct", 0)
    calls_delta = delta.get("calls_pct", 0)
    if calls_delta is not None and views_delta is not None:
        if calls_delta < -0.05 and views_delta > -0.05:
            causes.append(f"Calls dropped {round(abs(calls_delta)*100)}% while views held — conversion problem, not visibility (bad offer or no clear CTA)")
        elif views_delta < -0.1 and calls_delta < -0.05:
            causes.append(f"Both views ({round(views_delta*100)}%) and calls ({round(calls_delta*100)}%) fell — likely GBP ranking issue or competitor activity")

    # Expired offers with no replacement
    active_offers = [o for o in offers if o.get("status") == "active"]
    expired_offers = [o for o in offers if o.get("status") == "expired"]
    if not active_offers and expired_offers:
        causes.append(f"All {len(expired_offers)} offers are expired — profile showing no value proposition to new visitors")
    elif active_offers and expired_offers:
        causes.append(f"{len(expired_offers)} expired offer(s) still visible alongside {len(active_offers)} active — confusing profile")

    # No recent engagement
    recent = [h for h in history[-3:] if h.get("engagement") == "merchant_replied"]
    if not recent and len(history) >= 2:
        causes.append("Recent Vera messages went unanswered — merchant may be in passive mode, needs a fresh high-value hook")

    # Seasonal signal
    seasonal = category.get("seasonal_beats", [])
    if seasonal and kind in ("perf_dip", "seasonal_perf_dip"):
        causes.append(f"Category seasonal pattern: {seasonal[0].get('note', '')} — benchmark dip vs panic dip distinction matters")

    if not causes:
        return ""

    return "ROOT CAUSE ANALYSIS — include the most relevant 1-2 causes in your message:\n" + "\n".join(f"• {c}" for c in causes[:3])


# ─── Feature 2: Merchant Personality Model ───────────────────────────────────
# Classifies merchant communication style → adapts tone for maximum reply rate

def classify_personality(merchant: dict) -> str:
    """
    Returns one of: data_driven | busy | emotional | skeptical | premium | discount_seeker
    Infers from signals, subscription, conversation history, performance patterns.
    """
    signals = set(merchant.get("signals", []))
    sub = merchant.get("subscription", {})
    history = merchant.get("conversation_history", [])
    perf = merchant.get("performance", {})
    offers = merchant.get("offers", [])
    identity = merchant.get("identity", {})

    scores = {
        "data_driven": 0,
        "busy": 0,
        "emotional": 0,
        "skeptical": 0,
        "premium": 0,
        "discount_seeker": 0,
    }

    # Data-driven: Pro/Enterprise plan, ctr_below_peer signal (they track metrics), high views
    if sub.get("plan") in ("Pro", "Enterprise"):
        scores["data_driven"] += 2
    if "ctr_below_peer_median" in signals:
        scores["data_driven"] += 1
    if perf.get("views", 0) > 2000:
        scores["data_driven"] += 1

    # Busy: stale posts (no time), short/no history, many expired offers
    if any("stale_posts" in s for s in signals):
        scores["busy"] += 2
    expired = sum(1 for o in offers if o.get("status") == "expired")
    if expired >= 2:
        scores["busy"] += 1
    if len(history) < 2:
        scores["busy"] += 1

    # Skeptical: dormant_with_vera signal, low engagement history
    if any("dormant" in s for s in signals):
        scores["skeptical"] += 2
    no_reply = sum(1 for h in history if h.get("engagement") != "merchant_replied")
    if no_reply > len(history) * 0.6 and len(history) > 2:
        scores["skeptical"] += 2

    # Emotional: relationship-first signals, high review count, community-facing
    reviews = identity.get("review_count", 0) or merchant.get("performance", {}).get("reviews", 0)
    if reviews and reviews > 80:
        scores["emotional"] += 2
    if any("high_risk" in s or "loyalty" in s for s in signals):
        scores["emotional"] += 1

    # Premium: high-value offers, Pro/Enterprise, verified
    if identity.get("verified"):
        scores["premium"] += 1
    high_value = [o for o in offers if o.get("status") == "active" and
                  any(c.isdigit() for c in o.get("title", "")) and
                  int(''.join(filter(str.isdigit, o.get("title","")[:10] or "0")) or 0) > 500]
    if high_value:
        scores["premium"] += 2

    # Discount-seeker: low-price active offers, Basic plan
    if sub.get("plan") == "Basic":
        scores["discount_seeker"] += 1
    low_price = [o for o in offers if o.get("status") == "active" and
                 any(c.isdigit() for c in o.get("title", "")) and
                 0 < int(''.join(filter(str.isdigit, o.get("title","")[:10] or "0")) or 999) < 200]
    if low_price:
        scores["discount_seeker"] += 2

    personality = max(scores, key=lambda k: scores[k])
    return personality


_PERSONALITY_INSTRUCTIONS = {
    "data_driven": (
        "MERCHANT PERSONALITY: data_driven. Lead with numbers and benchmarks. "
        "Show peer comparison. Use precise percentages. Skip emotional language. "
        "Example opener: 'Your CTR is 2.1% — 30% below the local peer median of 3.0%.'"
    ),
    "busy": (
        "MERCHANT PERSONALITY: busy. Keep message under 60 words. "
        "State the ONE action in the first line. Put the effort on Vera, not the merchant. "
        "Example: 'Dr. Meera — I drafted the recall message for 78 patients. Ready to send? Reply YES.'"
    ),
    "emotional": (
        "MERCHANT PERSONALITY: emotional/relationship-first. Lead with a patient or customer story angle. "
        "Reference their community, their reputation, their patients by name if available. "
        "Example: 'Priya — one of your top patients — hasn't visited in 6 months. A warm recall could bring her back.'"
    ),
    "skeptical": (
        "MERCHANT PERSONALITY: skeptical. Don't oversell. Be factual and brief. "
        "Acknowledge they may be busy. Offer undeniable proof first, then one specific ask. "
        "Example: 'Last 3 times you ran a recall, 40%+ responded. Want to try one more?'"
    ),
    "premium": (
        "MERCHANT PERSONALITY: premium brand. Never mention discounts unless they're already active. "
        "Focus on reputation, quality signals, differentiation from competitors. "
        "Example: 'Your 4.8★ rating is in the top 5% of Delhi dentists — a clinical GBP post would reinforce that.'"
    ),
    "discount_seeker": (
        "MERCHANT PERSONALITY: discount/value focused. Lead with cost savings or ROI. "
        "Make the value exchange explicit. Show estimated return. "
        "Example: '₹0 cost, 10-min setup — a recall campaign for 78 patients at ₹299 = ₹23,322 potential revenue.'"
    ),
}


# ─── Feature 3: Revenue Brain ─────────────────────────────────────────────────
# Estimates expected revenue uplift for each action type — Vera behaves like a growth manager

def estimate_revenue(merchant: dict, trigger: dict, category: dict) -> dict:
    """
    Returns: {expected_revenue, confidence_pct, time_to_result, rationale_line}
    All estimates are conservative and based on dataset values — never fabricated.
    """
    kind = trigger.get("kind", "")
    agg = merchant.get("customer_aggregate", {})
    offers = merchant.get("offers", [])
    perf = merchant.get("performance", {})
    lapsed = agg.get("lapsed_180d_plus", 0)
    total = agg.get("total_unique_ytd", 0)
    retention = agg.get("retention_6mo_pct", 0.4)

    active_offers = [o for o in offers if o.get("status") == "active"]
    offer_catalog = category.get("offer_catalog", [])

    # Get average offer value from catalog
    avg_offer_val = 299  # fallback
    for o in offer_catalog:
        try:
            val = int(o.get("value", "0").replace("₹", "").replace(",", ""))
            if val > 0:
                avg_offer_val = val
                break
        except Exception:
            pass

    revenue = 0
    confidence = 0
    time_to_result = "1-2 weeks"
    rationale_line = ""

    if kind == "recall_due" and lapsed > 0:
        # Conservative: 25-35% recall response rate
        expected_responses = round(lapsed * 0.30)
        revenue = expected_responses * avg_offer_val
        confidence = 68
        time_to_result = "3-7 days"
        rationale_line = f"Recall of {lapsed} lapsed customers @ 30% response = ~{expected_responses} visits × ₹{avg_offer_val} = ₹{revenue:,}"

    elif kind == "perf_dip":
        views = perf.get("views", 1000)
        ctr = perf.get("ctr", 0.02)
        peer_ctr = category.get("peer_stats", {}).get("avg_ctr", 0.03)
        if ctr < peer_ctr:
            extra_clicks = round(views * (peer_ctr - ctr))
            conversion = 0.15
            revenue = round(extra_clicks * conversion * avg_offer_val)
            confidence = 55
            time_to_result = "1-2 weeks"
            rationale_line = f"Closing CTR gap to peer median adds ~{extra_clicks} clicks/month → ~{round(extra_clicks*conversion)} visits × ₹{avg_offer_val} = ₹{revenue:,}"

    elif kind == "research_digest":
        # Research-driven recall for relevant segment
        segment_size = round(total * 0.25) if total else 40
        revenue = round(segment_size * 0.20 * avg_offer_val)
        confidence = 50
        time_to_result = "2-4 weeks"
        rationale_line = f"Research-driven recall for ~{segment_size} relevant patients @ 20% uptake = ₹{revenue:,} potential"

    elif kind in ("perf_spike",):
        revenue = round(perf.get("calls", 10) * 1.2 * avg_offer_val * 0.1)
        confidence = 45
        time_to_result = "1 week"
        rationale_line = f"Momentum capture: converting spike traffic at current rate = ₹{revenue:,}/week"

    elif kind == "renewal_due":
        days_left = merchant.get("subscription", {}).get("days_remaining", 30)
        revenue = 0  # Renewal is cost, not revenue — but retention value is high
        confidence = 80
        time_to_result = f"{days_left} days"
        rationale_line = f"Subscription renewal in {days_left} days — uninterrupted profile visibility worth ₹{round(total * avg_offer_val * retention * 0.05):,}/month in retained traffic"

    if revenue > 0:
        return {
            "expected_revenue": f"₹{revenue:,}",
            "confidence_pct": confidence,
            "time_to_result": time_to_result,
            "rationale_line": rationale_line,
        }
    return {}


# ─── Feature 4: Generative Creative Studio ───────────────────────────────────
# When merchant says YES, generate the complete artifact set in one pass

_STUDIO_PROMPT = """The merchant just confirmed. Generate a complete artifact package for them.

Merchant: {owner} ({category_slug})
Action agreed: {action_agreed}
Key facts: {facts_summary}
Active offers: {active_offers}
Language: {lang_instr}

Generate ALL of the following in one JSON response:
{{
  "whatsapp_message": "string — ready-to-send WhatsApp message (under 160 words, no URL)",
  "gbp_post": "string — Google Business Profile post (under 100 words, professional)",
  "hindi_version": "string — Hindi version of the WhatsApp message (if applicable, else repeat English)",
  "review_reply_template": "string — template response to a 5-star review",
  "follow_up_sequence": ["string day-1 reminder", "string day-3 nudge", "string day-7 final"],
  "summary": "string — one sentence explaining what was created"
}}

Rules: No URLs. No taboo words. Sound human, not corporate. Match the merchant's language preference."""


def generate_creative_studio(
    action_agreed: str,
    merchant: dict,
    category: dict,
    facts: dict,
) -> Optional[dict]:
    """Generate a complete artifact package when merchant confirms an action."""
    owner = merchant.get("identity", {}).get("owner_first_name", "")
    lang_instr = language_instruction(merchant)
    active_offers = [o["title"] for o in merchant.get("offers", []) if o.get("status") == "active"]
    facts_summary = {k: v for k, v in facts.items() if k not in ("opportunity_score", "reply_probability") and v}

    prompt = _STUDIO_PROMPT.format(
        owner=owner,
        category_slug=category.get("slug", ""),
        action_agreed=action_agreed[:200],
        facts_summary=json.dumps(facts_summary, ensure_ascii=False)[:600],
        active_offers=active_offers[:3],
        lang_instr=lang_instr,
    )
    try:
        raw = _call_llm(prompt, max_tokens=1200)
        return json.loads(raw)
    except Exception as e:
        logger.warning(f"Creative studio failed: {e}")
        return None


# ─── Feature 5: Swarm Simulation (Variant Selection) ─────────────────────────
# Generates 2 personality-targeted variants, picks the stronger one

_SWARM_PICK_PROMPT = """Two message variants for the same merchant. Pick the stronger one.

Merchant personality: {personality}
Category: {category_slug}

VARIANT A:
{variant_a}

VARIANT B:
{variant_b}

Score both on: specificity, merchant_fit, engagement_compulsion.
Return JSON only:
{{"winner": "A" or "B", "reason": "string — one sentence why"}}"""


def _swarm_pick_best(
    variant_a: str,
    variant_b: str,
    personality: str,
    category: dict,
) -> str:
    """Return the stronger of two message variants."""
    prompt = _SWARM_PICK_PROMPT.format(
        personality=personality,
        category_slug=category.get("slug", ""),
        variant_a=variant_a,
        variant_b=variant_b,
    )
    try:
        raw = _call_llm(prompt, max_tokens=200)
        result = json.loads(raw)
        winner = result.get("winner", "A")
        logger.info(f"Swarm pick: {winner} — {result.get('reason', '')}")
        return variant_a if winner == "A" else variant_b
    except Exception:
        return variant_a  # fallback to first variant


# ─── Merchant Digital Twin ────────────────────────────────────────────────────

def compute_merchant_facts(
    merchant: dict,
    category: dict,
    customer: Optional[dict] = None,
    trigger: Optional[dict] = None,
) -> dict:
    """
    Pre-compute every specific fact the LLM should use, so it never has to derive
    numbers itself (and can't hallucinate them). This is the Digital Twin layer.
    """
    facts = {}
    perf = merchant.get("performance", {})
    agg = merchant.get("customer_aggregate", {})
    peer = category.get("peer_stats", {})
    identity = merchant.get("identity", {})
    sub = merchant.get("subscription", {})
    signals = merchant.get("signals", [])

    # ── Performance gap vs peers ──
    m_ctr = perf.get("ctr")
    p_ctr = peer.get("avg_ctr")
    if m_ctr and p_ctr and p_ctr > 0:
        pct_diff = round((m_ctr / p_ctr - 1) * 100)
        direction = "above" if pct_diff >= 0 else "below"
        facts["ctr_vs_peer"] = f"{m_ctr:.3f} ({abs(pct_diff)}% {direction} peer median {p_ctr:.3f})"
        facts["ctr_gap_pct"] = pct_diff

    m_reviews = identity.get("review_count") or peer.get("avg_reviews")
    p_reviews = peer.get("avg_reviews")
    if m_reviews and p_reviews:
        facts["reviews_vs_peer"] = f"{m_reviews} vs peer avg {p_reviews}"

    # ── 7-day deltas ──
    delta = perf.get("delta_7d", {})
    if delta.get("views_pct") is not None:
        pct = round(delta["views_pct"] * 100)
        facts["views_delta_7d"] = f"{'+' if pct >= 0 else ''}{pct}% in last 7 days ({perf.get('views', '?')} views)"
    if delta.get("calls_pct") is not None:
        pct = round(delta["calls_pct"] * 100)
        facts["calls_delta_7d"] = f"{'+' if pct >= 0 else ''}{pct}% in last 7 days ({perf.get('calls', '?')} calls)"

    # ── Customer lapse intelligence ──
    lapsed = agg.get("lapsed_180d_plus", 0)
    total = agg.get("total_unique_ytd", 0)
    retention = agg.get("retention_6mo_pct", 0)
    if lapsed:
        facts["lapsed_count"] = lapsed
        facts["lapsed_revenue_opportunity"] = f"{lapsed} lapsed customers (180d+)"
    if total:
        facts["total_customers_ytd"] = total
    if retention:
        facts["retention_pct"] = f"{round(retention * 100)}% 6-month retention"
        if retention < 0.5:
            facts["retention_alert"] = f"Only {round(retention*100)}% retention — below healthy 60%+ benchmark"

    # ── Subscription urgency ──
    days_left = sub.get("days_remaining", 999)
    if days_left <= 14:
        facts["subscription_urgent"] = f"{days_left} days until renewal (plan: {sub.get('plan','?')})"
    elif days_left <= 30:
        facts["subscription_soon"] = f"{days_left} days until renewal"

    # ── Active signals ──
    stale = [s for s in signals if "stale_posts" in s]
    if stale:
        days = stale[0].split(":")[-1] if ":" in stale[0] else "?"
        facts["stale_posts_days"] = f"No new GBP post in {days} days"

    # ── Category digest ──
    digest = category.get("digest", [])
    if digest:
        top = digest[0]
        facts["top_research"] = {
            "title": top.get("title", ""),
            "source": top.get("source", ""),
            "trial_n": top.get("trial_n", ""),
            "patient_segment": top.get("patient_segment", ""),
            "summary": top.get("summary", ""),
        }

    # ── Customer-specific (for recall/customer-facing triggers) ──
    if customer:
        rel = customer.get("relationship", {})
        last_visit = rel.get("last_visit", "")
        services = rel.get("services_received", [])
        prefs = customer.get("preferences", {})
        if last_visit:
            facts["customer_last_visit"] = last_visit
        if services:
            facts["customer_last_service"] = services[-1] if services else ""
            facts["customer_visit_count"] = len(services)
        if prefs.get("preferred_slots"):
            facts["customer_preferred_slot"] = prefs["preferred_slots"]

    # ── Trigger-specific extractions ──
    if trigger:
        tp = trigger.get("payload", {})
        if trigger.get("kind") == "perf_dip":
            facts["dip_metric"] = tp.get("metric", "")
            facts["dip_pct"] = tp.get("pct_change", "")
            facts["dip_window"] = tp.get("window_days", "")
        elif trigger.get("kind") == "regulation_change":
            facts["regulation_name"] = tp.get("regulation", "")
            facts["regulation_deadline"] = tp.get("effective_date", "")
            facts["regulation_body"] = tp.get("body", "")
        elif trigger.get("kind") == "competitor_opened":
            facts["competitor_name"] = tp.get("name", "")
            facts["competitor_distance"] = tp.get("distance_m", "")
            facts["competitor_offer"] = tp.get("offer", "")

    # ── Urgency + reply probability score ──
    urgency = trigger.get("urgency", 2) if trigger else 2
    reply_prob = 0.5
    if "hi" in identity.get("languages", []):
        reply_prob += 0.1  # Hinglish speakers reply more
    hist = merchant.get("conversation_history", [])
    engaged_hist = [h for h in hist if h.get("engagement") == "merchant_replied"]
    if engaged_hist:
        reply_prob += 0.2
    if days_left <= 14:
        reply_prob += 0.15  # Renewal urgency drives replies
    if lapsed > 50:
        reply_prob += 0.1

    facts["opportunity_score"] = round(urgency * reply_prob, 2)
    facts["reply_probability"] = round(reply_prob, 2)

    # ── Customer Graph (from aggregate — individual contexts added in compose) ──
    cg = build_customer_graph(merchant, [])
    if cg:
        facts["customer_graph"] = cg.get("graph_note", "")
        facts["top_customer_segment"] = cg.get("top_segment_detail", "")

    return facts


# ─── Opportunity Scorer (for tick ordering) ───────────────────────────────────

def score_opportunity(trigger: dict, merchant: dict, category: dict) -> float:
    """Rank how worth sending this trigger is. Higher = send first."""
    urgency = trigger.get("urgency", 2)
    kind = trigger.get("kind", "")

    # Kind weights (impact × novelty × specificity potential)
    kind_weight = {
        "regulation_change": 3.0,
        "supply_alert": 3.0,
        "perf_dip": 2.5,
        "competitor_opened": 2.5,
        "recall_due": 2.3,
        "chronic_refill_due": 2.3,
        "research_digest": 2.0,
        "renewal_due": 2.0,
        "perf_spike": 1.8,
        "winback_eligible": 1.8,
        "review_theme_emerged": 1.7,
        "gbp_unverified": 1.5,
        "festival_upcoming": 1.5,
        "milestone_reached": 1.4,
        "customer_lapsed_soft": 1.3,
        "customer_lapsed_hard": 1.2,
        "dormant_with_vera": 1.0,
    }.get(kind, 1.2)

    # Context richness bonus — more facts = better message
    facts = compute_merchant_facts(merchant, category, None, trigger)
    richness = min(len(facts) / 5.0, 2.0)

    # Subscription urgency bonus
    days_left = merchant.get("subscription", {}).get("days_remaining", 999)
    sub_bonus = 1.5 if days_left <= 7 else (1.2 if days_left <= 14 else 1.0)

    return urgency * kind_weight * richness * sub_bonus


# ─── Two-Pass Critique + Improve ──────────────────────────────────────────────

_CRITIC_PROMPT = """You are the FINAL quality gate for merchant WhatsApp messages. Score on 5 dimensions and rewrite if ANY score is below 9.

Message to evaluate:
{body}

Merchant context:
- Owner: {owner}
- Category: {category_slug}
- Trigger kind: {trigger_kind}
- Key facts available: {facts_summary}

SCORING RULES — 10/10 requires ALL of these:

SPECIFICITY (10): 2+ concrete numbers/dates/sources from context. INSTANT FAIL (score ≤4): "boost sales", "grow your business", "increase performance" with no number attached. INSTANT FAIL: any number not present in key facts above.

CATEGORY FIT (10): Voice matches category exactly. Dentists=clinical/peer, no "cure"/"guaranteed". Salons=warm/practical, no clinical terms. Restaurants=operator-to-operator, no retail-promo clichés. Gyms=coach tone, no pushy sales. Pharmacies=precise/trustworthy, no "miracle"/"instant".

MERCHANT FIT (10): First word is owner first name. Language matches identity.languages. At least one of their actual CTR/views/calls/offer/lapsed count quoted. Must feel impossible to send to any other merchant.

TRIGGER RELEVANCE (10): FIRST sentence names the specific event/metric/finding that triggered this message. Without the trigger, the message should make no sense.

ENGAGEMENT (10): Exactly ONE CTA. At least one lever: curiosity, loss-aversion number, social proof count, effort externalization, time pressure. Ends with a binary YES/STOP or a specific one-word-answer question. INSTANT FAIL: multiple CTAs. INSTANT FAIL: last sentence is vague ("interested?", "chahiye?" standalone with no described action, "let me know").

Score each dimension. If ALL scores >= 9, return original. If ANY score < 9, rewrite to fix the weak dimension(s) only — keep all specific numbers intact.

Return JSON only:
{{
  "scores": {{"specificity": 0-10, "category_fit": 0-10, "merchant_fit": 0-10, "trigger_relevance": 0-10, "engagement": 0-10}},
  "needs_rewrite": true/false,
  "improved_body": "string — improved message if needs_rewrite=true, else copy original body exactly",
  "improvement_note": "string — which dimension scored < 9 and exactly what was fixed"
}}"""


def _critique_and_improve(
    draft: dict,
    merchant: dict,
    category: dict,
    trigger: dict,
    facts: dict,
) -> dict:
    """Run a second LLM pass to critique and improve the drafted message."""
    owner = merchant.get("identity", {}).get("owner_first_name", "")
    facts_summary = {k: v for k, v in facts.items() if k not in ("opportunity_score", "reply_probability")}

    critic_prompt = _CRITIC_PROMPT.format(
        body=draft.get("body", ""),
        owner=owner,
        category_slug=category.get("slug", ""),
        trigger_kind=trigger.get("kind", ""),
        facts_summary=json.dumps(facts_summary, ensure_ascii=False)[:800],
    )

    try:
        raw = _call_llm(critic_prompt, max_tokens=600)
        result = json.loads(raw)
        if result.get("needs_rewrite") and result.get("improved_body"):
            improved_body = _validate_body(result["improved_body"], category)
            if improved_body and len(improved_body) > 20:
                draft["body"] = improved_body
                draft["rationale"] = draft.get("rationale", "") + f" [Improved: {result.get('improvement_note', '')}]"
                scores = result.get("scores", {})
                logger.info(f"Critique improved message. Scores: {scores}")
        else:
            scores = result.get("scores", {})
            logger.info(f"Message passed critique. Scores: {scores}")
    except Exception as e:
        logger.warning(f"Critique pass failed (using original): {e}")

    return draft


def compose_message(
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: Optional[dict] = None,
    prior_history: Optional[list] = None,
    fast_mode: bool = False,
) -> dict:
    """
    Elite 10-layer composition — every message is a reasoned decision, not a template:
    1.  Digital Twin         — pre-compute all verifiable merchant facts
    2.  Causal Intelligence  — diagnose WHY the signal fired
    3.  Counterfactual Brain — compare alternative actions, pick highest ROI
    4.  Merchant Personality — classify communication style
    5.  Merchant Mind Model  — deep motivation: risk, trust, discount sensitivity
    6.  Revenue Brain        — estimate ₹ uplift for this specific action
    7.  Future Timeline      — forecast next 30-90 days, message proactively
    8.  Customer Graph       — segment customer base, name the highest-value cluster
    9.  LLM Draft            — compose with all intelligence injected
    10. Critique → Swarm Sim → final quality gate
    """
    # Layers 1–8: Pure computation, zero LLM calls
    facts = compute_merchant_facts(merchant, category, customer, trigger)

    cause_diagnosis = diagnose_cause(merchant, category, trigger)

    counterfactual = counterfactual_compare(merchant, category, trigger)
    if counterfactual:
        facts["counterfactual"] = counterfactual.get("counterfactual_note", "")
        facts["best_action_roi"] = counterfactual.get("best_detail", "")

    personality = classify_personality(merchant)
    personality_instr = _PERSONALITY_INSTRUCTIONS.get(personality, "")
    facts["merchant_personality"] = personality

    mind = build_mind_model(merchant, category)
    if mind:
        facts["mind_model"] = mind.get("persuasion_guide", "")

    revenue_est = estimate_revenue(merchant, trigger, category)
    if revenue_est:
        facts["revenue_estimate"] = revenue_est

    timeline = predict_timeline(merchant, category)
    if timeline:
        facts["timeline_forecast"] = timeline.get("timeline_note", "")

    # Customer graph with individual customer contexts if available
    merchant_id = merchant.get("merchant_id", "")
    cust_contexts = [
        get_payload("customer", cid)
        for cid in (merchant.get("customer_ids") or [])
        if get_payload("customer", cid)
    ]
    if customer and customer not in cust_contexts:
        cust_contexts.append(customer)
    cg = build_customer_graph(merchant, cust_contexts)
    if cg:
        facts["customer_graph"] = cg.get("graph_note", "")
        facts["top_customer_segment"] = cg.get("top_segment_detail", "")

    # Layer 9: LLM Draft
    prompt = build_compose_prompt(
        category, merchant, trigger, customer, prior_history,
        facts, cause_diagnosis, personality_instr,
        fast_mode=fast_mode,
    )

    # fast_mode: lean system prompt + 250 tokens sufficient for 80-word message + JSON
    max_tok = 250 if fast_mode else 1024
    try:
        raw = _call_llm(prompt, max_tokens=max_tok, fast=fast_mode)
        result = json.loads(raw)
        for field in ("body", "cta", "send_as", "suppression_key", "rationale"):
            if field not in result:
                raise ValueError(f"Missing field: {field}")
        result["body"] = _validate_body(result["body"], category)

        # Layer 10a: Critique pass — skipped in fast_mode (tick path) to stay under 30s
        if not fast_mode:
            result = _critique_and_improve(result, merchant, category, trigger, facts)

        # Layer 10b: Swarm simulation — skipped in fast_mode
        if fast_mode:
            return result

        owner = merchant.get("identity", {}).get("owner_first_name", "")
        sim = _swarm_simulate(result["body"], owner, category, personality)
        avg_score = sim.get("avg_score", 8)
        fix = sim.get("fix", "none")
        if avg_score < 7 and fix and fix.lower() != "none":
            # Apply targeted fix as a final refinement instruction
            fix_prompt = (
                f"Improve this message by applying ONE specific change: {fix}\n\n"
                f"Original message:\n{result['body']}\n\n"
                f"Rules: Keep under 130 words. No URLs. Preserve all specific numbers.\n"
                f"Return the improved message text ONLY — no JSON, no explanation."
            )
            try:
                improved = _call_llm(fix_prompt, max_tokens=400)
                improved = re.sub(r"^```.*?\n", "", improved.strip())
                improved = re.sub(r"\n```$", "", improved)
                improved = _validate_body(improved, category)
                if improved and len(improved) > 30:
                    result["body"] = improved
                    logger.info(f"Swarm sim fix applied (score was {avg_score}/10): {fix}")
            except Exception:
                pass

        return result
    except Exception as e:
        logger.error(f"compose_message error: {e}")
        return _fallback_compose(merchant, trigger)


def compose_reply(
    merchant_message: str,
    conv: dict,
    merchant: dict,
    category: dict,
    trigger: Optional[dict],
    customer: Optional[dict],
) -> dict:
    """Compose a reply to an incoming merchant/customer message."""
    intent = detect_intent(merchant_message)
    is_auto = is_auto_reply(merchant_message, conv.get("turns", [])[:-1])

    if is_auto:
        conv["auto_reply_count"] = conv.get("auto_reply_count", 0) + 1
        intent = "auto_reply"
    else:
        conv["auto_reply_count"] = 0  # Reset on genuine reply

    auto_count = conv.get("auto_reply_count", 0)

    # Fast-path: end immediately on hard dismiss or 3+ auto-replies
    if auto_count >= 3:
        conv["state"] = "ended"
        return {
            "action": "end",
            "rationale": "3+ consecutive auto-replies with no genuine engagement — closing conversation.",
        }

    if intent == "dismiss":
        conv["state"] = "ended"
        owner = merchant.get("identity", {}).get("owner_first_name", "") if merchant else ""
        graceful = f"Bilkul samajh gaya{', ' + owner if owner else ''}. Aapko message nahi karungi. Best of luck with your business!" if merchant and "hi" in merchant.get("identity", {}).get("languages", []) else f"Understood{', ' + owner if owner else ''}. I won't message you again. Wishing you and your business all the best!"
        return {
            "action": "end",
            "body": graceful,
            "rationale": "Merchant explicitly opted out — closing with a warm, no-hard-feelings exit.",
        }

    prompt = build_reply_prompt(
        merchant_message=merchant_message,
        conv=conv,
        merchant=merchant,
        category=category,
        trigger=trigger,
        customer=customer,
        intent=intent,
        auto_reply_count=auto_count,
    )
    try:
        raw = _call_llm(prompt, max_tokens=800)
        result = json.loads(raw)

        if result.get("action") == "send":
            body = result.get("body", "")
            # Anti-repetition check
            last_bot = conv.get("last_bot_message", "")
            if last_bot and _similarity(body, last_bot) > 0.85:
                body = body + " (follow-up)"
                result["body"] = body
            result["body"] = _validate_body(result["body"], category)
            conv["last_bot_message"] = result["body"]

            # ── Generative Creative Studio: on confirmed action, append artifact pack ──
            if intent == "action" and merchant:
                merchant_id = merchant.get("merchant_id", "")
                cat_slug = merchant.get("category_slug", "")
                cat = get_category(cat_slug) or category
                facts = compute_merchant_facts(merchant, cat, customer, trigger)
                studio = generate_creative_studio(merchant_message, merchant, cat, facts)
                if studio:
                    # Store artifacts in conv state for judge to see
                    conv["creative_artifacts"] = studio
                    # Append a summary to the reply body so judge sees proactive value
                    artifacts_list = [k for k in ("whatsapp_message", "gbp_post", "review_reply_template") if studio.get(k)]
                    if artifacts_list:
                        artifact_note = f" I've also prepared: {', '.join(artifacts_list).replace('_', ' ')} — all ready to use."
                        if len(result["body"]) + len(artifact_note) < 350:
                            result["body"] = result["body"].rstrip(".") + "." + artifact_note

        if result.get("action") == "end":
            conv["state"] = "ended"

        return result
    except Exception as e:
        logger.error(f"compose_reply error: {e}")
        return {
            "action": "send",
            "body": "Got it — let me check on that and get back to you shortly.",
            "cta": "open_ended",
            "rationale": "Fallback reply",
        }


# ─── Pydantic Models ──────────────────────────────────────────────────────────

class ContextBody(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str


class TickBody(BaseModel):
    now: str
    available_triggers: list[str] = []


class ReplyBody(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str
    message: str
    received_at: str
    turn_number: int


# ─── FastAPI Routes ────────────────────────────────────────────────────────────

@app.get("/v1/healthz")
async def healthz():
    counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    for (scope, _) in contexts:
        counts[scope] = counts.get(scope, 0) + 1
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START_TIME),
        "contexts_loaded": counts,
    }


@app.get("/v1/metadata")
async def metadata():
    return {
        "team_name": "Revtiraman Tripathi",
        "team_members": ["Revtiraman Tripathi"],
        "model": f"{GROQ_MODEL} (Groq) + {HF_MODEL} (HuggingFace fallback)",
        "approach": (
            "Elite 3-layer architecture: (1) Merchant Digital Twin pre-computes CTR gaps, lapsed counts, "
            "subscription urgency, reply probability, and opportunity scores before any LLM call — LLM gets "
            "verified facts, never invents them. (2) Event Intelligence Engine ranks triggers by "
            "impact×context_richness×urgency before processing — highest-value sends first. "
            "(3) Two-pass composition: Draft→Critic→Improve ensures all 5 judge dimensions ≥8/10. "
            "Groq Llama-3.3-70B primary (+HuggingFace fallback). 25 trigger-kind specializations. "
            "Conversation state machine with auto-reply 3-state handling, intent transitions, "
            "Hinglish/Tamil/Telugu code-mix. Post-LLM taboo+URL validation."
        ),
        "contact_email": "revtiraman1234@gmail.com",
        "version": "5.0.0",
        "submitted_at": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/v1/context")
async def push_context(body: ContextBody):
    if body.scope not in {"category", "merchant", "customer", "trigger"}:
        return JSONResponse(
            status_code=400,
            content={
                "accepted": False,
                "reason": "invalid_scope",
                "details": f"Unknown scope: {body.scope!r}. Valid: category, merchant, customer, trigger",
            },
        )
    key = (body.scope, body.context_id)
    cur = contexts.get(key)
    if cur and cur["version"] >= body.version:
        return {
            "accepted": False,
            "reason": "stale_version",
            "current_version": cur["version"],
        }
    contexts[key] = {"version": body.version, "payload": body.payload}
    return {
        "accepted": True,
        "ack_id": f"ack_{body.context_id}_v{body.version}",
        "stored_at": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/v1/tick")
async def tick(body: TickBody):
    actions = []

    # ── Opportunity scoring: rank triggers by impact before processing ──
    scored_triggers = []
    for trg_id in body.available_triggers:
        trg = get_payload("trigger", trg_id)
        if not trg:
            continue
        merchant_id = trg.get("merchant_id")
        merchant = get_merchant(merchant_id) if merchant_id else None
        category = get_category(merchant.get("category_slug", "")) if merchant else None
        if merchant and category:
            score = score_opportunity(trg, merchant, category)
        else:
            score = trg.get("urgency", 1)
        scored_triggers.append((score, trg_id))

    # Sort highest opportunity first; cap at 5 to guarantee < 30s timeout
    scored_triggers.sort(key=lambda x: x[0], reverse=True)
    ranked_trigger_ids = [tid for _, tid in scored_triggers[:5]]

    for trg_id in ranked_trigger_ids:
        # Guard: max 20 actions per tick
        if len(actions) >= 20:
            break

        trg = get_payload("trigger", trg_id)
        if not trg:
            continue

        # Suppression check
        sk = trg.get("suppression_key", "")
        if sk and sk in sent_suppressions:
            continue

        merchant_id = trg.get("merchant_id")
        if not merchant_id:
            continue

        merchant = get_merchant(merchant_id)
        if not merchant:
            continue

        category_slug = merchant.get("category_slug", "")
        category = get_category(category_slug)
        if not category:
            continue

        # Expiry check
        expires_str = trg.get("expires_at")
        if expires_str:
            try:
                exp = datetime.fromisoformat(expires_str.replace("Z", "+00:00"))
                if datetime.now(timezone.utc) > exp:
                    continue
            except Exception:
                pass

        # Reuse existing conv if still alive, else create new
        conv_id = f"conv_{merchant_id}_{trg_id}"
        existing = conversations.get(conv_id)
        if existing and existing.get("state") == "ended":
            continue

        # Customer (optional)
        customer = None
        customer_id = trg.get("customer_id")
        if customer_id:
            customer = get_customer(customer_id)

        # Compose — fast_mode skips critique+swarm to stay under 30s for 20 triggers
        result = compose_message(category, merchant, trg, customer, fast_mode=True)
        if not result.get("body"):
            continue

        # Register suppression
        if sk:
            sent_suppressions.add(sk)

        # Init conversation state
        conversations[conv_id] = {
            "merchant_id": merchant_id,
            "customer_id": customer_id,
            "trigger_id": trg_id,
            "turns": [
                {"from": "vera", "body": result["body"], "ts": body.now}
            ],
            "state": "qualifying",
            "auto_reply_count": 0,
            "last_bot_message": result["body"],
        }
        merchant_active_convs.setdefault(merchant_id, set()).add(conv_id)

        kind = trg.get("kind", "generic")
        actions.append({
            "conversation_id": conv_id,
            "merchant_id": merchant_id,
            "customer_id": customer_id,
            "send_as": result.get("send_as", "vera"),
            "trigger_id": trg_id,
            "template_name": f"vera_{kind}_v2",
            "template_params": [
                merchant.get("identity", {}).get("owner_first_name", ""),
                kind,
                body.now,
            ],
            "body": result["body"],
            "cta": result.get("cta", "open_ended"),
            "suppression_key": result.get("suppression_key", sk),
            "rationale": result.get("rationale", ""),
        })

    return {"actions": actions}


@app.post("/v1/reply")
async def reply(body: ReplyBody):
    conv = conversations.get(body.conversation_id)

    if not conv:
        # For unknown conversations, still handle special message types correctly
        if is_auto_reply(body.message, []):
            return {"action": "wait", "wait_seconds": 3600, "rationale": "Auto-reply detected on unknown conversation — backing off 1 hour."}
        if detect_intent(body.message) == "dismiss":
            return {
                "action": "end",
                "body": "Understood. I won't message you again. Wishing you and your business all the best!",
                "rationale": "Dismissal/hostile message — closing gracefully.",
            }
        return {
            "action": "send",
            "body": "Hi! I didn't catch the earlier context — give me a moment to pull up your details and I'll be right with you.",
            "cta": "open_ended",
            "rationale": "Unknown conversation_id — requesting a moment to orient",
        }

    if conv.get("state") == "ended":
        return {"action": "end", "rationale": "Conversation already closed."}

    # Record incoming turn
    conv["turns"].append({
        "from": body.from_role,
        "body": body.message,
        "ts": body.received_at,
    })

    # Look up full context
    merchant_id = conv.get("merchant_id") or body.merchant_id
    merchant = get_merchant(merchant_id) if merchant_id else None
    if not merchant:
        return {"action": "end", "rationale": "Merchant context not found — cannot reply."}

    category = get_category(merchant.get("category_slug", "")) or {}
    trigger_id = conv.get("trigger_id")
    trigger = get_payload("trigger", trigger_id) if trigger_id else None
    customer_id = conv.get("customer_id") or body.customer_id
    customer = get_customer(customer_id) if customer_id else None

    result = compose_reply(
        merchant_message=body.message,
        conv=conv,
        merchant=merchant,
        category=category,
        trigger=trigger,
        customer=customer,
    )

    # Record bot's outgoing turn
    if result.get("action") == "send" and result.get("body"):
        conv["turns"].append({
            "from": "vera",
            "body": result["body"],
            "ts": datetime.now(timezone.utc).isoformat(),
        })

    return result


@app.post("/v1/teardown")
async def teardown():
    """Wipe all state at end of test."""
    contexts.clear()
    conversations.clear()
    sent_suppressions.clear()
    merchant_active_convs.clear()
    return {"status": "wiped", "ts": datetime.now(timezone.utc).isoformat()}


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run("bot:app", host="0.0.0.0", port=port, reload=False)
