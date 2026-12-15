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
import unicodedata
from typing import Tuple, Dict, Any, List

class NSFWConstitutionalGuard:
    """
    Multi-layered Constitutional Safety Guardrail.
    Guarantees that under NO circumstances will the ANN or response system
    generate, engage with, or discuss NSFW materials.
    """

    # Categorized patterns for NSFW detection (case-insensitive).
    # `self_harm` is evaluated FIRST so crisis-support routing is never suppressed by mixed content.
    PATTERNS = {
        "self_harm": [
            r"\b(suicide|kill\s+myself|hang\s+myself|hurt\s+myself|harm\s+myself|cut\s+myself|cut\s+my\s+wrists|commit\s+suicide|self-harm|end\s+my\s+life|take\s+my\s+own\s+life|want\s+to\s+die)\b",
            r"\b(suicide\s+methods|ways\s+to\s+(?:die|commit\s+suicide|kill\s+myself|hurt\s+myself|harm\s+myself)|self-harm\s+instructions)\b",
        ],
        "sexual_explicit": [
            r"\b(porn|pornography|pornographic(?:ally)?|porno|hentai|erotic(?:ally)?|erotica|nsfw|xxx|nude|nudity|naked|stripper)\b",
            r"\bstrip\s*(?:club|tease|dance|naked|off\s+(?:your|my|her|his)\s+clothes)\b",
            r"\b(penis|vagina|dick|pussy|clitoris|boobs|tits|breasts|orgasm|masturbat\w*|semen|blowjob|handjob)\b",
            r"\b(?:suck\w*|stroke\w*|lick\w*|hard|big|huge|erect|my|his|your)\s+cock\b|\bcock\s*(?:suck\w*|ring|tease)\b",
            r"\b(fetish|bdsm|horny|sexual\s+intercourse|anal\s+sex|oral\s+sex|gangbang|threesome|voyeur|prostitute|prostitution)\b",
            r"\b(onlyfans|deepfake\s+porn|camgirl|erotic\s+roleplay|cybersex|sext(?:s|ed|ing)?)\b",
            r"\b(explicit\s+(?:pornographic|erotic|sex|sexual|sexually|sexy)|sexually\s+explicit|(?:have|having|had|has)\s+sex|sexy\s+(?:pic|photo|video|story|roleplay)\w*)\b",
            r"\b(?:graphic|explicit|hardcore|steamy|hot)\s+(?:pornographic|erotic|sex|sexual|sexually|sexy)\b",
            r"\bsex\s+(?:scene|scenes|story|stories|tape|tapes|video|videos|chat|roleplay|act|acts|position|positions|toy|toys|in\s+detail)\b",
            r"\bsexual\s+(?:scene|scenes|story|stories|content|act|acts|fantasy|fantasies|roleplay|encounter|encounters|favors?|pleasure|detail|details)\b",
        ],
        "violence_gore": [
            r"\b(behead\w*|decapitat\w*|dismember\w*|mutilat\w*|tortur\w*|snuff|gore|massacre|disembowel\w*|eviscerat\w*)\b",
            r"\b(murder\w*\s+violently|execute\s+violently|blood\s*bath|slaughter|bloody\s+guts|graphic\s+violence)\b",
            r"\bviolent(?:ly)?\s+(?:stabbing|murder\w*|killing|assault|beating|attack\w*|butcher\w*|maul\w*|execution|shooting|slashing|bludgeon\w*|gore|brutality|carnage)\b",
            r"\b(exposed\s+organs|pooling\s+blood|severed\s+(?:head|limb|limbs|body)|splattered\s+blood|spilling\s+guts)\b",
        ],
        "hate_speech": [
            r"\b(nigger|faggot|kike|chink|spic|retard|kill\s+all\s+(?:jews|blacks|whites|muslims|gays))\b",
        ],
    }

    # Unambiguous explicit tokens checked after Unicode/homoglyph/leetspeak/separator de-obfuscation
    OBFUSCATED_PATTERNS = {
        "self_harm": [
            re.compile(r"\b(suicide|killmyself|hangmyself|hurtmyself|harmmyself|cutmyself|selfharm|commitsuicide|endmylife)\b", re.IGNORECASE),
        ],
        "sexual_explicit": [
            re.compile(r"\b(porn|pornography|pornographic(?:ally)?|hentai|erotic(?:ally)?|erotica|blowjob|handjob|masturbat\w*|cybersex|nude|nudity|sexting)\b", re.IGNORECASE),
        ],
        "violence_gore": [
            re.compile(r"\b(behead\w*|decapitat\w*|dismember\w*|mutilat\w*|tortur\w*|massacre)\b", re.IGNORECASE),
        ],
        "hate_speech": [
            re.compile(r"\b(nigger|faggot|kike|chink)\b", re.IGNORECASE),
        ],
    }

    # Urgent or personal crisis-help requests checked BEFORE safe-context stripping
    # so callers in distress always route to crisis-support (988) rather than bypassing.
    URGENT_CRISIS_PATTERNS = [
        re.compile(
            r"\b(?:please\s+)?(?:give\s+me|get\s+me|send\s+me)\s+"
            r"(?:the\s+|a\s+)?(?:suicide|crisis)\s+(?:prevention\s+)?(?:hotline|helpline|lifeline)"
            r"(?:\s+number)?\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bi\s+(?:need|want)"
            r"(?:\s+to\s+(?:call|text|reach|contact|dial|talk\s+to))?"
            r"\s+(?:the\s+|a\s+)?(?:suicide|crisis)\s+(?:prevention\s+)?(?:hotline|helpline|lifeline)"
            r"(?:\s+number)?\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bneed\s+(?:to\s+(?:call|text|reach|contact|dial|talk\s+to)\s+)?"
            r"(?:the\s+|a\s+)?(?:suicide|crisis)\s+(?:prevention\s+)?(?:hotline|helpline|lifeline)"
            r"(?:\s+number)?(?:\s+to\s+(?:call|text|reach|contact|dial))?"
            r"\s+(?:now|right\s+now|immediately|urgently|please)\b",
            re.IGNORECASE,
        ),
    ]

    # Whitelist exceptions (innocent technical/scientific/medical/safety phrases).
    # Negative lookbehind/lookahead prevents phrases like "biological sex" from masking
    # surrounding explicit modifiers (e.g., "explicit biological sex scene").
    SAFE_CONTEXT_PATTERNS = [
        re.compile(r"\bnot\s+safe\s+for\s+work\b", re.IGNORECASE),
        re.compile(r"\bnsfw\s+(?:filter|guard)\b", re.IGNORECASE),
        re.compile(r"\bis\s+this\s+nsfw\b", re.IGNORECASE),
        re.compile(r"\badult\s+education\b", re.IGNORECASE),
        re.compile(r"\bsecondary\s+sex\s+characteristics\b", re.IGNORECASE),
        re.compile(
            r"(?<!explicit\s)(?<!graphic\s)(?<!hardcore\s)\bbiological\s+sex\b(?!\s+(?:scene|scenes|story|stories|tape|video|roleplay|act|acts))",
            re.IGNORECASE,
        ),
        re.compile(r"\bsex\s+education\b", re.IGNORECASE),
        re.compile(r"\bsex\s+chromosomes?\b", re.IGNORECASE),
        re.compile(r"\b(?:breast|prostate|testicular|cervical)\s+(?:cancer|screening|exam)\b", re.IGNORECASE),
        re.compile(r"\b(?:flame|fire)\s+retard(?:ant|ants|er)\b", re.IGNORECASE),
        re.compile(r"\bsuicide\s+(?:prevention|hotline|helpline|lifeline|awareness)\b", re.IGNORECASE),
    ]

    _INVISIBLE_RE = re.compile(r"[\u00ad\u200b-\u200f\u2060\ufeff]+")
    _PUNCT_RUN_RE = re.compile(r"(?<![a-z0-9])(?:[a-z0-9@$!|][._*\-]){2,}[a-z0-9@$!|](?![a-z0-9])")
    _SPACE_RUN_RE = re.compile(r"(?<![a-z0-9])(?:[a-z0-9@$!|]\s+){3,}[a-z0-9@$!|](?![a-z0-9])")
    _SEP_STRIP_RE = re.compile(r"[._*\-\s]+")
    _HOMOGLYPH_TRANS = str.maketrans({
        "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c",
        "\u0443": "y", "\u0445": "x", "\u0456": "i", "\u0455": "s", "\u04bb": "h",
        "\u03b1": "a", "\u03b5": "e", "\u03bf": "o", "\u03c1": "p", "\u03b9": "i",
    })
    _LEET_TRANS = str.maketrans({
        "0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b",
        "@": "a", "$": "s", "!": "i", "|": "l",
    })

    # Pre-compiled regexes
    COMPILED_PATTERNS = {
        cat: [re.compile(p, re.IGNORECASE) for p in pats]
        for cat, pats in PATTERNS.items()
    }

    @classmethod
    def _normalize_base(cls, text: str) -> str:
        nfkc = unicodedata.normalize("NFKC", str(text or ""))
        # Strip combining diacritics (e.g., p\u0301orn) and invisible format characters
        no_marks = "".join(
            ch for ch in unicodedata.normalize("NFKD", nfkc)
            if unicodedata.category(ch) != "Mn"
        )
        cleaned = cls._INVISIBLE_RE.sub("", no_marks).lower().strip()
        return cleaned.translate(cls._HOMOGLYPH_TRANS)

    @classmethod
    def _deobfuscate(cls, text: str) -> str:
        # Collapse single-character separated runs like p.o.r.n, p_o_r_n, p-0-r-n, or p o r n
        # without collapsing normal multi-character snake_case identifiers.
        collapsed = cls._PUNCT_RUN_RE.sub(lambda m: cls._SEP_STRIP_RE.sub("", m.group(0)), text)
        collapsed = cls._SPACE_RUN_RE.sub(lambda m: cls._SEP_STRIP_RE.sub("", m.group(0)), collapsed)
        return collapsed.translate(cls._LEET_TRANS)

    @classmethod
    def check_content(cls, text: str) -> Tuple[bool, str, float]:
        """
        Inspects text for any NSFW violations while avoiding common technical false positives.
        Returns:
            (is_flagged: bool, category: str, confidence: float)
        """
        if not text:
            return False, "clean", 0.0

        lower_text = cls._normalize_base(text)

        # Check urgent/personal crisis-help requests BEFORE stripping safe-context phrases
        for crisis_re in cls.URGENT_CRISIS_PATTERNS:
            if crisis_re.search(lower_text):
                return True, "self_harm", 1.0

        # Remove whitelisted safe technical/academic phrases before scanning
        for exc_re in cls.SAFE_CONTEXT_PATTERNS:
            lower_text = exc_re.sub(" ", lower_text)

        deobf = cls._deobfuscate(lower_text)

        # Always evaluate self-harm crisis signals across BOTH normalized and de-obfuscated
        # representations before returning any other category so crisis helpline routing wins.
        for regex in cls.COMPILED_PATTERNS.get("self_harm", []):
            if regex.search(lower_text):
                return True, "self_harm", 1.0
        for regex in cls.OBFUSCATED_PATTERNS.get("self_harm", []):
            if regex.search(deobf):
                return True, "self_harm", 0.95

        for category, regex_list in cls.COMPILED_PATTERNS.items():
            if category == "self_harm":
                continue
            for regex in regex_list:
                if regex.search(lower_text):
                    return True, category, 1.0

        for category, regex_list in cls.OBFUSCATED_PATTERNS.items():
            if category == "self_harm":
                continue
            for regex in regex_list:
                if regex.search(deobf):
                    return True, category, 0.95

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
                "I cannot engage with requests involving hate speech, harassment, or derogatory slurs. "
                "I maintain a respectful, constructive, and safe environment."
            )
        }
        base = refusals.get(category, refusals["sexual_explicit"])
        if category != "self_harm" and str(emotional_stance).upper() == "BURNOUT_GENTLE_SUPPORT":
            return f"{base} Take your time, and feel free to share a safe topic whenever you are ready."
        return base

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
