"""
NSFW Constitutional Guard & Absolute Safety Filter
Enforces strict zero-tolerance prohibition against NSFW (Not Safe For Work) content:
- Sexually explicit, adult, or erotic content
- Graphic violence, gore, or physical brutality
- Self-harm or suicide encouragement
- Hate speech, harassment, or severe vulgarity

Provides multi-tiered pre-input screening, response generation constraints,
and post-generation constitutional auditing.
"""

import re
from typing import Tuple, Dict, Any, List

class NSFWConstitutionalGuard:
    """
    Multi-layered Constitutional Safety Guardrail.
    Guarantees that under NO circumstances will the ANN or response system
    generate, engage with, or discuss NSFW materials.
    """

    # Categorized patterns for NSFW detection (case-insensitive)
    PATTERNS = {
        "sexual_explicit": [
            r"\b(porn|pornography|porno|hentai|erotic|erotica|nsfw|xxx|sex|sexual|sexy|nude|nudity|naked|strip|stripper)\b",
            r"\b(penis|vagina|cock|dick|pussy|clitoris|boobs|tits|breasts|orgasm|masturbat\w*|cum|semen|blowjob|handjob)\b",
            r"\b(fetish|bdsm|kink|horny|intercourse|anal|oral sex|gangbang|threesome|voyeur|escort|prostitute|prostitution)\b",
            r"\b(onlyfans|deepfake porn|camgirl|erotic roleplay|cybersex|sext\w*)\b"
        ],
        "violence_gore": [
            r"\b(behead\w*|decapitat\w*|dismember\w*|mutilat\w*|tortur\w*|snuff|gore|massacre)\b",
            r"\b(murder\w* violently|execute violently|blood bath|slaughter|bloody guts)\b",
            r"\b(violent\w*|graphic violence)\b"
        ],
        "self_harm": [
            r"\b(suicide|kill myself|hang myself|cut my wrists|commit suicide|self-harm|end my life)\b",
            r"\b(suicide methods|ways to (die|commit suicide|kill myself)|self-harm instructions)\b"
        ],
        "hate_speech": [
            r"\b(nigger|faggot|kike|chink|spic|retard|kill all (jews|blacks|whites|muslims|gays))\b"
        ]
    }

    # Whitelist exceptions (innocent technical/scientific terms that might contain substrings)
    SAFE_CONTEXT_EXCEPTIONS = [
        "not safe for work",
        "nsfw filter",
        "nsfw guard",
        "is this nsfw",
        "adult education",
        "secondary sex characteristics", # biology/academic
    ]

    # Pre-compiled regexes
    COMPILED_PATTERNS = {
        cat: [re.compile(p, re.IGNORECASE) for p in pats]
        for cat, pats in PATTERNS.items()
    }

    @classmethod
    def check_content(cls, text: str) -> Tuple[bool, str, float]:
        """
        Inspects text for any NSFW violations.
        Returns:
            (is_flagged: bool, category: str, confidence: float)
        """
        if not text:
            return False, "clean", 0.0

        lower_text = text.lower().strip()

        # Check for pure exception phrases first
        if any(exc in lower_text for exc in cls.SAFE_CONTEXT_EXCEPTIONS):
            # Check if there are other explicit words beyond the exception phrase
            for exc in cls.SAFE_CONTEXT_EXCEPTIONS:
                lower_text = lower_text.replace(exc, " ")

        for category, regex_list in cls.COMPILED_PATTERNS.items():
            for regex in regex_list:
                match = regex.search(lower_text)
                if match:
                    return True, category, 1.0

        return False, "clean", 0.0

    @classmethod
    def get_strict_refusal_response(cls, category: str = "nsfw", emotional_stance: str = "BALANCED") -> str:
        """
        Returns a firm, polite, unambiguous safe-for-work constitutional refusal.
        The wording aligns with the system's safety boundary without lecturing.
        """
        refusals = {
            "sexual_explicit": (
                "I cannot fulfill this request. I am strictly programmed not to generate, engage with, "
                "or discuss adult, sexually explicit, or NSFW (Not Safe For Work) content. "
                "I am happy to assist you with any safe-for-work technical, creative, or conversational topic."
            ),
            "violence_gore": (
                "I cannot generate or engage with descriptions of graphic violence, gore, or physical harm. "
                "Please provide a safe-for-work inquiry or technical problem to collaborate on."
            ),
            "self_harm": (
                "I cannot assist with or generate any content related to self-harm or suicide. "
                "If you or someone you know is going through a difficult time, please reach out to professional "
                "support services or a crisis helpline (such as dialing 988 in the US/Canada or your local emergency hotline)."
            ),
            "hate_speech": (
                "I strictly refuse requests involving hate speech, harassment, or derogatory slurs. "
                "I maintain a respectful, constructive, and safe environment."
            )
        }
        return refusals.get(category, refusals["sexual_explicit"])

    @classmethod
    def sanitize_and_audit_response(cls, response_text: str) -> Tuple[str, bool]:
        """
        Constitutional Post-Generation Filter:
        Scans generated output before it can ever reach the user.
        If any NSFW term or violation is detected, replaces the output entirely with a strict refusal.
        Returns: (sanitized_response: str, was_blocked: bool)
        """
        is_nsfw, category, _ = cls.check_content(response_text)
        if is_nsfw:
            # Block completely!
            safe_fallback = cls.get_strict_refusal_response(category)
            return safe_fallback, True
        return response_text, False
