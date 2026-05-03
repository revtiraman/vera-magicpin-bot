#!/usr/bin/env python3
"""
conversation_handlers.py — Multi-turn conversation handling for the Vera AI Bot.

Implements the respond() function for the optional multi-turn bonus (§7.4 of challenge-brief.md).
This module is imported by bot.py but can also be used standalone.

The state machine tracks:
  new → qualifying → acting → waiting → ended

Transition rules:
  qualifying → acting   when merchant signals explicit intent (action intent)
  qualifying → ended    when 3+ auto-replies or dismiss signal
  acting    → waiting   after delivering a complete artifact
  waiting   → ended     when merchant says done / not interested
  any       → ended     when merchant opts out
"""

from __future__ import annotations

import os
import re
import json
import logging
from typing import Optional
from difflib import SequenceMatcher

logger = logging.getLogger("vera_conversation")

# ─── Standalone LLM (used when respond() is called outside bot.py) ───────────

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

_GROQ_KEY = os.environ.get("GROQ_API_KEY", "")
_groq_client = None

def _get_groq():
    global _groq_client
    if _groq_client is None and _GROQ_KEY:
        try:
            from groq import Groq
            _groq_client = Groq(api_key=_GROQ_KEY)
        except Exception:
            pass
    return _groq_client

_REPLY_SYSTEM = """You are Vera, magicpin's merchant WhatsApp AI assistant.
Produce the next reply in an ongoing conversation with a merchant.
Rules:
- Under 80 words
- Match the language already used in the conversation (Hinglish if Hindi+English, else English)
- If merchant said YES/let's do it: deliver the actual artifact NOW, not a promise
- If merchant asked a question: answer it directly, then one follow-up
- If auto-reply detected: acknowledge briefly, ask owner to reply personally
- End with exactly one clear CTA or question
- No URLs, no generic marketing, no preamble
Output plain text only — no JSON, no markdown."""


def _compose_reply_standalone(compose_context: str, turn_history: list) -> str:
    """Fallback LLM composition for standalone conversation_handlers usage."""
    client = _get_groq()
    if not client:
        return "Samajh gaya. Main aapke liye isko taiyaar karti hoon — ek minute."

    history_text = ""
    for t in turn_history[-6:]:
        speaker = "Vera" if t.get("from") == "vera" else "Merchant"
        history_text += f"{speaker}: {t.get('body', '')}\n"

    user_prompt = (
        f"CONVERSATION SO FAR:\n{history_text}\n"
        f"SITUATION: {compose_context}\n\n"
        f"Write Vera's next reply:"
    )
    try:
        resp = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": _REPLY_SYSTEM},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
            max_tokens=256,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        logger.error(f"standalone LLM error: {e}")
        return "Bilkul, main abhi karr deti hoon. Ek minute please."


# ─── State Definitions ────────────────────────────────────────────────────────

class ConversationState:
    """Tracks the full state of a single conversation thread."""

    def __init__(
        self,
        conversation_id: str,
        merchant_id: str,
        trigger_id: Optional[str] = None,
        customer_id: Optional[str] = None,
    ):
        self.conversation_id = conversation_id
        self.merchant_id = merchant_id
        self.trigger_id = trigger_id
        self.customer_id = customer_id
        self.turns: list[dict] = []          # {"from": "vera"|"merchant", "body": str, "ts": str}
        self.state: str = "new"              # new | qualifying | acting | waiting | ended
        self.auto_reply_count: int = 0
        self.last_bot_message: str = ""
        self.intent_history: list[str] = []  # recent detected intents
        self.artifacts_delivered: list[str] = []  # track what we've already given them

    def to_dict(self) -> dict:
        return {
            "conversation_id": self.conversation_id,
            "merchant_id": self.merchant_id,
            "trigger_id": self.trigger_id,
            "customer_id": self.customer_id,
            "turns": self.turns,
            "state": self.state,
            "auto_reply_count": self.auto_reply_count,
            "last_bot_message": self.last_bot_message,
            "intent_history": self.intent_history,
            "artifacts_delivered": self.artifacts_delivered,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ConversationState":
        cs = cls(d["conversation_id"], d["merchant_id"], d.get("trigger_id"), d.get("customer_id"))
        cs.turns = d.get("turns", [])
        cs.state = d.get("state", "new")
        cs.auto_reply_count = d.get("auto_reply_count", 0)
        cs.last_bot_message = d.get("last_bot_message", "")
        cs.intent_history = d.get("intent_history", [])
        cs.artifacts_delivered = d.get("artifacts_delivered", [])
        return cs


# ─── Auto-Reply Detection ─────────────────────────────────────────────────────

_AUTO_REPLY_PATTERNS = [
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
    r"our (team|support|staff) will",
    r"this is an? auto(mated)?.{0,10}(message|reply|response)",
]


def detect_auto_reply(message: str, prior_merchant_messages: list[str]) -> bool:
    """Returns True if message looks like a WhatsApp Business auto-reply."""
    msg = message.lower().strip()

    for pattern in _AUTO_REPLY_PATTERNS:
        if re.search(pattern, msg):
            return True

    # Verbatim or near-verbatim repetition
    for prior in prior_merchant_messages[-4:]:
        if prior.strip().lower() == msg:
            return True
        if len(msg) > 30:
            ratio = SequenceMatcher(None, msg, prior.lower().strip()).ratio()
            if ratio > 0.88:
                return True

    return False


# ─── Intent Detection ─────────────────────────────────────────────────────────

_ACTION_SIGNALS = [
    "yes", "haan", "ok", "okay", "bilkul", "chalega", "karo",
    "let's do", "go ahead", "proceed", "start", "sure", "absolutely",
    "please send", "please do", "send it", "draft it", "confirm",
    "book", "book it", "sounds good", "perfect", "zaroor",
    "please proceed", "let's start", "do it", "do this", "go",
]

_DISMISS_SIGNALS = [
    "not interested", "no thanks", "don't need", "zaroorat nahi",
    "band karo", "stop", "unsubscribe", "remove me", "not now",
    "baad mein", "spam", "why are you", "bothering", "nahi chahiye",
    "leave me", "mat karo", "chod do",
]

_QUESTION_SIGNALS = [
    "what", "how", "when", "where", "why", "kya", "kaise", "kab",
    "price", "cost", "how much", "explain", "tell me", "what is",
]


def classify_intent(message: str) -> str:
    """Classify merchant message intent: action | dismiss | question | engage"""
    msg = message.lower()
    stripped = re.sub(r"[^a-zऀ-ॿ\s]", "", msg).strip()

    # Hard dismiss
    if any(w in msg for w in _DISMISS_SIGNALS):
        return "dismiss"
    if stripped in {"no", "nahi", "nahin", "nope", "na", "nah", "band"}:
        return "dismiss"

    # Action signal
    if any(sig in msg for sig in _ACTION_SIGNALS):
        return "action"

    # Question
    if any(w in msg for w in _QUESTION_SIGNALS):
        return "question"

    return "engage"


# ─── Conversation Router ──────────────────────────────────────────────────────

def route_conversation(
    state: ConversationState,
    merchant_message: str,
) -> dict:
    """
    Given the current conversation state + the merchant's latest message,
    return a routing decision dict:
      {
        "action": "send" | "wait" | "end",
        "intent": "action" | "dismiss" | "question" | "auto_reply" | "engage",
        "new_state": "qualifying" | "acting" | "waiting" | "ended",
        "auto_reply_count": int,
        "context": str  # human-readable explanation for the compose prompt
      }
    """
    prior_merchant_msgs = [t["body"] for t in state.turns if t.get("from") in ("merchant", "customer")]
    is_auto = detect_auto_reply(merchant_message, prior_merchant_msgs)

    if is_auto:
        state.auto_reply_count += 1
        intent = "auto_reply"
    else:
        state.auto_reply_count = 0
        intent = classify_intent(merchant_message)

    state.intent_history.append(intent)

    auto_count = state.auto_reply_count

    # --- Auto-reply state machine ---
    if auto_count == 1:
        return {
            "action": "send",
            "intent": intent,
            "new_state": state.state,  # no state change yet
            "auto_reply_count": auto_count,
            "context": (
                "AUTO-REPLY (count=1): Acknowledge the auto-reply in a friendly way. "
                "Ask the owner/manager to respond directly. Under 20 words. No preamble."
            ),
        }
    if auto_count == 2:
        return {
            "action": "wait",
            "intent": intent,
            "new_state": "waiting",
            "auto_reply_count": auto_count,
            "context": "AUTO-REPLY (count=2): Wait 24 hours for the owner to be available.",
            "wait_seconds": 86400,
        }
    if auto_count >= 3:
        state.state = "ended"
        return {
            "action": "end",
            "intent": intent,
            "new_state": "ended",
            "auto_reply_count": auto_count,
            "context": "AUTO-REPLY 3+: No genuine engagement. Close gracefully.",
        }

    # --- Intent-based routing ---
    if intent == "dismiss":
        state.state = "ended"
        return {
            "action": "end",
            "intent": intent,
            "new_state": "ended",
            "auto_reply_count": 0,
            "context": "Merchant explicitly dismissed. Close gracefully.",
        }

    if intent == "action" and state.state in ("qualifying", "new"):
        state.state = "acting"
        return {
            "action": "send",
            "intent": intent,
            "new_state": "acting",
            "auto_reply_count": 0,
            "context": (
                "INTENT TRANSITION — merchant said yes / let's do it. "
                "SWITCH TO ACTION MODE IMMEDIATELY. Do NOT ask another qualifying question. "
                "Deliver the specific artifact or next concrete step. "
                "Include measurable scope (e.g., '78 lapsed patients', '40 high-risk adults')."
            ),
        }

    if intent == "question":
        return {
            "action": "send",
            "intent": intent,
            "new_state": state.state,
            "auto_reply_count": 0,
            "context": (
                "Merchant asked a specific question. Answer it directly and concisely. "
                "Add one useful follow-on only if it flows naturally."
            ),
        }

    # Generic engagement
    return {
        "action": "send",
        "intent": intent,
        "new_state": state.state,
        "auto_reply_count": 0,
        "context": (
            "Merchant engaged. Continue naturally — add value, maintain momentum, "
            "move toward one concrete outcome."
        ),
    }


# ─── Public API (respond function from challenge-brief.md §7.4) ───────────────

def respond(state_dict: dict, merchant_message: str) -> dict:
    """
    Entry point matching the challenge interface:
        respond(state: ConversationState, merchant_message: str) -> dict

    Accepts state as a dict (serializable form) and returns:
        {
          "action": "send" | "wait" | "end",
          "body": str | None,
          "cta": str | None,
          "rationale": str,
          "updated_state": dict  # serialized ConversationState
        }

    Note: This function handles routing logic only. The actual LLM composition
    is delegated to bot.py's compose_reply() to avoid duplication.
    """
    state = ConversationState.from_dict(state_dict)
    routing = route_conversation(state, merchant_message)

    # Record the incoming turn in state
    state.turns.append({
        "from": "merchant",
        "body": merchant_message,
        "ts": "now",
    })

    if routing["action"] == "wait":
        return {
            "action": "wait",
            "wait_seconds": routing.get("wait_seconds", 86400),
            "body": None,
            "cta": None,
            "rationale": routing["context"],
            "routing_intent": routing["intent"],
            "updated_state": state.to_dict(),
        }

    if routing["action"] == "end":
        state.state = "ended"
        return {
            "action": "end",
            "body": None,
            "cta": None,
            "rationale": routing["context"],
            "routing_intent": routing["intent"],
            "updated_state": state.to_dict(),
        }

    # action == "send" — compose actual body
    state.state = routing["new_state"]

    # Try to delegate to bot.py's full pipeline first (avoids duplication)
    body = None
    try:
        import bot as _bot
        merchant_id = state.merchant_id
        merchant = _bot.get_merchant(merchant_id)
        category_slug = None
        trigger = None
        if state.trigger_id:
            trigger = _bot.get_payload("trigger", state.trigger_id)
        if merchant:
            category_slug = merchant.get("category_slug") or merchant.get("identity", {}).get("category")
        category = _bot.get_category(category_slug) if category_slug else None
        customer_id = state.customer_id
        customer = _bot.get_customer(customer_id) if customer_id else None

        if merchant and category and trigger:
            result = _bot.compose_reply(merchant_message, state.to_dict(), merchant, category, trigger, customer)
            body = result.get("body")
    except Exception as e:
        logger.debug(f"bot.py delegation failed ({e}), using standalone LLM")

    if not body:
        body = _compose_reply_standalone(routing["context"], state.turns)

    state.turns.append({"from": "vera", "body": body, "ts": "now"})

    return {
        "action": "send",
        "body": body,
        "cta": "open_ended",
        "routing_intent": routing["intent"],
        "compose_context": routing["context"],
        "rationale": f"Intent: {routing['intent']}. {routing['context'][:120]}",
        "updated_state": state.to_dict(),
    }


# ─── Replay Test Helpers ──────────────────────────────────────────────────────

def simulate_replay(turns: list[dict], compose_fn) -> list[dict]:
    """
    Simulate a 5-turn replay scenario.

    turns: list of {"from": "judge", "message": str}
    compose_fn: callable(situation_context, turn_history) → {"body": str, "action": str, ...}

    Returns the full conversation with bot responses.
    """
    state = ConversationState(
        conversation_id="replay_sim",
        merchant_id="m_replay",
    )
    conversation = []

    for i, turn in enumerate(turns):
        msg = turn["message"]
        routing_result = respond(state.to_dict(), msg)
        state = ConversationState.from_dict(routing_result["updated_state"])

        conversation.append({
            "turn": i + 1,
            "from": "judge",
            "message": msg,
            "intent_detected": routing_result.get("routing_intent"),
            "action": routing_result["action"],
            "compose_context": routing_result.get("compose_context", ""),
            "bot_response": (
                compose_fn(routing_result.get("compose_context", ""), state.turns)
                if routing_result["action"] == "send"
                else None
            ),
        })

        if routing_result["action"] in ("end", "wait"):
            conversation.append({
                "turn": "final",
                "state": routing_result["action"],
                "wait_seconds": routing_result.get("wait_seconds"),
            })
            break

    return conversation


# ─── Known Replay Scenarios ───────────────────────────────────────────────────

REPLAY_AUTO_REPLY_HELL = [
    {"message": "Thank you for contacting Dr. Meera's Dental Clinic! Our team will respond shortly."},
    {"message": "Thank you for contacting Dr. Meera's Dental Clinic! Our team will respond shortly."},
    {"message": "Thank you for contacting Dr. Meera's Dental Clinic! Our team will respond shortly."},
    {"message": "Thank you for contacting Dr. Meera's Dental Clinic! Our team will respond shortly."},
]

REPLAY_INTENT_TRANSITION = [
    {"message": "How does this work exactly?"},  # qualifying turn
    {"message": "And it won't cost extra?"},      # still qualifying
    {"message": "Ok let's do it. What's next?"},  # ACTION — must switch immediately
]

REPLAY_HOSTILE = [
    {"message": "Why are you bothering me. This is useless. Stop sending these."},
]

REPLAY_CURVEBALL = [
    {"message": "Can you also help me file my GST this month?"},
]


if __name__ == "__main__":
    # Quick test of the routing logic
    state = ConversationState("test_conv", "m_001", "trg_001")
    state.state = "qualifying"
    state.turns = [{"from": "vera", "body": "Dr. Meera, JIDA's Oct issue...", "ts": "10:00"}]

    tests = [
        "Thank you for contacting Dr. Meera's Dental Clinic! Our team will respond shortly.",
        "Yes please send the abstract",
        "Not interested. Stop messaging me.",
        "Ok let's do it",
        "What does this cost?",
    ]

    for t in tests:
        state_before = state.state
        result = respond(state.to_dict(), t)
        state = ConversationState.from_dict(result["updated_state"])
        print(f"  [{state_before}] '{t[:40]}...' → {result['action']} (intent: {result.get('routing_intent')})")
