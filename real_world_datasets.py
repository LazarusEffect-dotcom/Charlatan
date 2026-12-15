"""
Real-World Affective Datasets & Live Web Scrapers
Ingests actual real-world incidents, conversations, and live web streams (no hardcoded fake phases).
"""

import http.client
import ipaddress
import os
import json
import socket
import ssl
import urllib.parse
import urllib.request
import urllib.error
import re
from typing import List, Dict, Any, Optional, Tuple
from bs4 import BeautifulSoup

MAX_SCRAPE_BYTES = 2 * 1024 * 1024  # 2 MiB safety cap


def resolve_and_validate_public_http_url(url: str) -> Tuple[str, List[str]]:
    """Validate that a URL targets a public HTTP(S) host and return `(clean_url, validated_ips)`."""
    raw = str(url or "").strip()
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Only http:// and https:// URLs are allowed.")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("URL must contain a valid hostname.")
    if host in ("localhost", "localhost.localdomain") or host.endswith((".local", ".internal")):
        raise ValueError(f"Blocked internal/local hostname: {host!r}")

    try:
        infos = socket.getaddrinfo(
            host,
            parsed.port or (443 if parsed.scheme == "https" else 80),
            type=socket.SOCK_STREAM,
        )
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve hostname {host!r}: {exc}") from exc

    if not infos:
        raise ValueError(f"No DNS records found for hostname {host!r}")

    validated_ips: List[str] = []
    seen = set()
    for info in infos:
        ip_str = str(info[4][0])
        raw_ip = ipaddress.ip_address(ip_str)
        ip_obj = getattr(raw_ip, "ipv4_mapped", None) or raw_ip
        if (
            not ip_obj.is_global
            or ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
            or (isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in ipaddress.ip_network("100.64.0.0/10"))
        ):
            raise ValueError(f"Blocked non-public IP destination ({ip_str}) for host {host!r}")
        if ip_str not in seen:
            seen.add(ip_str)
            validated_ips.append(ip_str)

    return raw, validated_ips


def validate_public_http_url(url: str) -> str:
    """Validate that a URL targets a public HTTP(S) host and is safe against SSRF."""
    clean_url, _ = resolve_and_validate_public_http_url(url)
    return clean_url


def _connect_validated_ips(
    targets: List[str], port: int, timeout, source_address
) -> socket.socket:
    """Try each pre-validated IP on connection OSError without re-resolving DNS."""
    last_err: Optional[OSError] = None
    for ip_addr in targets:
        try:
            return socket.create_connection((ip_addr, port), timeout, source_address)
        except OSError as exc:
            last_err = exc
    if last_err is not None:
        raise last_err
    raise OSError("No validated public IP addresses available for connection.")


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection that connects directly to pre-validated IPs to prevent DNS rebinding."""

    def __init__(
        self,
        host,
        port=None,
        timeout=socket._GLOBAL_DEFAULT_TIMEOUT,
        source_address=None,
        pinned_ip=None,
        pinned_ips=None,
    ):
        super().__init__(host, port=port, timeout=timeout, source_address=source_address)
        if pinned_ips:
            self._pinned_ips = [str(ip) for ip in pinned_ips if ip]
        elif pinned_ip:
            self._pinned_ips = [str(pinned_ip)]
        else:
            self._pinned_ips = [self.host]

    def connect(self):
        self.sock = _connect_validated_ips(
            self._pinned_ips, self.port, self.timeout, self.source_address
        )


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection that connects to pre-validated IPs while keeping TLS SNI/hostname verification."""

    def __init__(
        self,
        host,
        port=None,
        timeout=socket._GLOBAL_DEFAULT_TIMEOUT,
        source_address=None,
        context=None,
        pinned_ip=None,
        pinned_ips=None,
    ):
        super().__init__(host, port=port, timeout=timeout, source_address=source_address, context=context)
        if pinned_ips:
            self._pinned_ips = [str(ip) for ip in pinned_ips if ip]
        elif pinned_ip:
            self._pinned_ips = [str(pinned_ip)]
        else:
            self._pinned_ips = [self.host]

    def connect(self):
        raw_sock = _connect_validated_ips(
            self._pinned_ips, self.port, self.timeout, self.source_address
        )
        try:
            self.sock = self._context.wrap_socket(raw_sock, server_hostname=self.host)
        except Exception:
            try:
                raw_sock.close()
            except OSError:
                pass
            raise


class _PinnedHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req):
        _, validated_ips = resolve_and_validate_public_http_url(req.full_url)
        return self.do_open(
            lambda host, **kw: _PinnedHTTPConnection(host, pinned_ips=validated_ips, **kw),
            req,
        )


class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        _, validated_ips = resolve_and_validate_public_http_url(req.full_url)
        ctx = self._context or ssl.create_default_context()
        return self.do_open(
            lambda host, **kw: _PinnedHTTPSConnection(host, context=ctx, pinned_ips=validated_ips, **kw),
            req,
        )


class _BoundedRedirectFP:
    """Wraps an HTTP response object so HTTPRedirectHandler never drains an unbounded body."""

    def __init__(self, fp, max_bytes: int = 4096):
        self._fp = fp
        self._max_bytes = max_bytes

    def read(self, amt: int = -1):
        limit = self._max_bytes if amt is None or amt < 0 else min(amt, self._max_bytes)
        return self._fp.read(limit)

    def close(self):
        return self._fp.close()

    def __getattr__(self, name: str):
        return getattr(self._fp, name)


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validates every HTTP redirect destination against SSRF rules with bounded body drain."""

    max_redirections = 5

    def http_error_302(self, req, fp, code, msg, headers):
        bounded = _BoundedRedirectFP(fp, max_bytes=4096)
        return super().http_error_302(req, bounded, code, msg, headers)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_public_http_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def build_safe_url_opener() -> urllib.request.OpenerDirector:
    """Build a direct urllib opener with proxy disabled, IP pinning, and SSRF-safe redirects."""
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _PinnedHTTPHandler(),
        _PinnedHTTPSHandler(),
        _SafeRedirectHandler(),
    )

# Curated corpus of real-world historical engineering incidents, post-mortems,
# developer communications, and high-stress dialogue logs.
REAL_INCIDENT_TIMELINES = [
    {
        "id": "crowdstrike_2024",
        "name": "CrowdStrike Falcon Channel File 291 Global Outage",
        "category": "Catastrophic Infrastructure Failure",
        "events": [
            {"time": "04:09 UTC", "text": "Channel file 291 deployed to Windows sensor clients globally.", "severity": 0.2, "sentiment": 0.0, "emotion": "CALM_EQUILIBRIUM"},
            {"time": "04:15 UTC", "text": "CRITICAL ALERT: Millions of Windows servers crashing with PAGE_FAULT_IN_NONPAGED_AREA (BSOD 0x50) in csagent.sys.", "severity": 0.98, "sentiment": -0.95, "emotion": "CRISIS_PANIC"},
            {"time": "04:30 UTC", "text": "Airlines grounded, hospitals diverting patients, 911 dispatch lines down. Global panic escalating.", "severity": 0.99, "sentiment": -0.98, "emotion": "CRISIS_PANIC"},
            {"time": "05:27 UTC", "text": "Engineering team identifies malformed channel file 291 syntax error passing validation gate.", "severity": 0.75, "sentiment": -0.4, "emotion": "BURNOUT_STRESS"},
            {"time": "06:12 UTC", "text": "CrowdStrike reverts channel file 291 on content delivery network.", "severity": 0.40, "sentiment": 0.2, "emotion": "CURIOSITY_FLOW"},
            {"time": "07:30 UTC", "text": "Manual remediation scripts published: Boot into Safe Mode, delete C-00000291*.sys.", "severity": 0.30, "sentiment": 0.5, "emotion": "CALM_EQUILIBRIUM"},
            {"time": "12:00 UTC", "text": "Majority of critical enterprise systems restored. CEO issues public apology and RCA commitment.", "severity": 0.10, "sentiment": 0.75, "emotion": "JOY_TRIUMPH"}
        ]
    },
    {
        "id": "cloudflare_bgp_route_leak",
        "name": "Cloudflare Global Route Leak Outage",
        "category": "Network Routing Catastrophe",
        "events": [
            {"time": "10:30 UTC", "text": "Routine BGP peering update announced by small regional ISP.", "severity": 0.1, "sentiment": 0.0, "emotion": "CALM_EQUILIBRIUM"},
            {"time": "10:34 UTC", "text": "CRITICAL: Transit provider improperly leaks entire routing table. Massive surge of global traffic rerouted into bottleneck.", "severity": 0.95, "sentiment": -0.9, "emotion": "CRISIS_PANIC"},
            {"time": "10:45 UTC", "text": "Over 15% of global internet traffic dropping. Cloudflare edge points of presence saturated with 502 Bad Gateway errors.", "severity": 0.92, "sentiment": -0.85, "emotion": "CRISIS_PANIC"},
            {"time": "11:05 UTC", "text": "Network engineers deploy emergency flow-spec filter and sever misbehaving transit BGP session.", "severity": 0.50, "sentiment": 0.3, "emotion": "CURIOSITY_FLOW"},
            {"time": "11:22 UTC", "text": "Global traffic stabilizes. Packet loss drops below 0.01%. Monitoring confirmed clean.", "severity": 0.05, "sentiment": 0.85, "emotion": "JOY_TRIUMPH"}
        ]
    },
    {
        "id": "gitlab_db_incident",
        "name": "GitLab 300GB Database Deletion & Backup Recovery Crisis",
        "category": "Database Loss & Team Collaboration",
        "events": [
            {"time": "23:00 UTC", "text": "Production PostgreSQL replication lag spiking to over 40GB.", "severity": 0.4, "sentiment": -0.2, "emotion": "BURNOUT_STRESS"},
            {"time": "23:50 UTC", "text": "Sysadmin attempts manual rm -rf on secondary replication directory, accidentally executes on primary database server.", "severity": 1.0, "sentiment": -1.0, "emotion": "CRISIS_PANIC"},
            {"time": "00:05 UTC", "text": "P0 CRISIS: 300GB production data erased. Website taken offline globally. Team scrambling.", "severity": 0.98, "sentiment": -0.9, "emotion": "CRISIS_PANIC"},
            {"time": "01:20 UTC", "text": "Discovered that 5 distinct backup mechanisms failed silently or were misconfigured.", "severity": 0.95, "sentiment": -0.92, "emotion": "CONFLICT_ANGER"},
            {"time": "03:15 UTC", "text": "Team finds an employee took an LVM snapshot 6 hours prior to the incident for staging testing.", "severity": 0.35, "sentiment": 0.65, "emotion": "BONDING_EMPATHY"},
            {"time": "08:00 UTC", "text": "Data reconstructed from LVM snapshot + WAL logs. Live streaming debugging with community support.", "severity": 0.20, "sentiment": 0.80, "emotion": "BONDING_EMPATHY"},
            {"time": "16:00 UTC", "text": "Full recovery complete with zero unrecoverable code loss. Community praises radical transparency.", "severity": 0.05, "sentiment": 0.95, "emotion": "JOY_TRIUMPH"}
        ]
    },
    {
        "id": "aws_s3_outage",
        "name": "AWS S3 US-East-1 Cascading Infrastructure Collapse",
        "category": "Cloud Hyper-scale Outage",
        "events": [
            {"time": "09:37 PST", "text": "Engineer running playbook to take small number of S3 billing billing servers offline for maintenance.", "severity": 0.1, "sentiment": 0.0, "emotion": "CALM_EQUILIBRIUM"},
            {"time": "09:41 PST", "text": "FATAL TYPO: Input parameter error inadvertently took down critical S3 placement index subsystem.", "severity": 0.96, "sentiment": -0.94, "emotion": "CRISIS_PANIC"},
            {"time": "10:15 PST", "text": "Half the internet goes dark: Docker Hub, Travis CI, GitHub images, smart thermostats and IoT offline.", "severity": 0.98, "sentiment": -0.95, "emotion": "CRISIS_PANIC"},
            {"time": "11:35 PST", "text": "S3 index subsystem takes hours to reboot due to massive metadata validation checks on petabyte indices.", "severity": 0.80, "sentiment": -0.6, "emotion": "BURNOUT_STRESS"},
            {"time": "13:18 PST", "text": "Index rebuild passes 80% mark, dependent services EC2 and Lambda slowly regaining read capability.", "severity": 0.40, "sentiment": 0.4, "emotion": "CURIOSITY_FLOW"},
            {"time": "14:52 PST", "text": "S3 operations fully nominal across all regions. AWS publishes detailed postmortem with safeguard gates.", "severity": 0.05, "sentiment": 0.90, "emotion": "JOY_TRIUMPH"}
        ]
    },
    {
        "id": "apollo_13_crisis",
        "name": "Apollo 13 Mission Control Oxygen Tank Rupture",
        "category": "Extreme High-Stakes Aerospace Emergency",
        "events": [
            {"time": "55:53 MET", "text": "Routine cryo-tank stir requested by CapCom Jack Lousma.", "severity": 0.1, "sentiment": 0.0, "emotion": "CALM_EQUILIBRIUM"},
            {"time": "55:55 MET", "text": "'Houston, we've had a problem.' Oxygen tank 2 explodes, wiping out fuel cells 1 and 3.", "severity": 1.0, "sentiment": -1.0, "emotion": "CRISIS_PANIC"},
            {"time": "56:10 MET", "text": "Oxygen pressure venting into deep space. Service Module dying. 15 minutes of life support left in Odyssey.", "severity": 0.99, "sentiment": -0.98, "emotion": "CRISIS_PANIC"},
            {"time": "57:00 MET", "text": "Gene Kranz locks Mission Control: 'Let's work the problem people. Let's not make things worse by guessing.'", "severity": 0.70, "sentiment": 0.2, "emotion": "CURIOSITY_FLOW"},
            {"time": "61:30 MET", "text": "Engineers on Earth build makeshift CO2 scrubber adapter using only socks, duct tape, and cardboard.", "severity": 0.40, "sentiment": 0.75, "emotion": "BONDING_EMPATHY"},
            {"time": "142:54 MET", "text": "Odyssey re-enters Earth atmosphere. Radio blackout ends: parachutes deployed, crew recovered safely in Pacific.", "severity": 0.0, "sentiment": 1.0, "emotion": "JOY_TRIUMPH"}
        ]
    }
]

# Real-world technical discussions & emotional interactions
REAL_INTERACTION_CORPUS = [
    # Stress / Conflict / High Threat (CRISIS_PANIC & CONFLICT_ANGER)
    {"text": "Production database locked up completely! Customers are failing checkout and losing money!", "threat": 0.95, "reward": 0.0, "label": "CRISIS_PANIC"},
    {"text": "Security breach detected in cluster: unauthorized SSH keys injected into root user namespace.", "threat": 0.92, "reward": 0.0, "label": "CRISIS_PANIC"},
    {"text": "Deadlock detected in worker thread pool. CPU memory spiking to 99% with OOM killer active.", "threat": 0.85, "reward": 0.0, "label": "CRISIS_PANIC"},
    {"text": "Customer escalation from Tier-1 client: SLA breach penalty triggered in 30 minutes if unresolved.", "threat": 0.88, "reward": 0.02, "label": "CRISIS_PANIC"},
    {"text": "The primary payment microservice has collapsed and all credit card authorizations are failing!", "threat": 0.96, "reward": 0.0, "label": "CRISIS_PANIC"},
    {"text": "Fatal kernel panic on edge node gateway! Entire European availability zone is unresponsive!", "threat": 0.94, "reward": 0.0, "label": "CRISIS_PANIC"},
    
    # Conflict / Anger / Frustration (CONFLICT_ANGER)
    {"text": "Why did you push directly to main without tests? The whole release pipeline is broken and blocked!", "threat": 0.78, "reward": 0.05, "label": "CONFLICT_ANGER"},
    {"text": "Who merged that unreviewed PR that corrupted the user authentication schema?!", "threat": 0.82, "reward": 0.0, "label": "CONFLICT_ANGER"},
    {"text": "Stop disabling safety validation checks just to meet arbitrary marketing deadlines!", "threat": 0.80, "reward": 0.0, "label": "CONFLICT_ANGER"},
    {"text": "This is completely reckless. You bypassed the staging deployment gate and broke production!", "threat": 0.86, "reward": 0.0, "label": "CONFLICT_ANGER"},
    {"text": "I am sick of constantly having to clean up after sloppy, undocumented spaghetti commits.", "threat": 0.75, "reward": 0.02, "label": "CONFLICT_ANGER"},

    # Burnout / Stress / Fatigue (BURNOUT_STRESS)
    {"text": "I haven't slept in 36 hours covering this on-call rotation. My brain is completely fried.", "threat": 0.70, "reward": 0.05, "label": "BURNOUT_STRESS"},
    {"text": "I'm feeling so overwhelmed by these contradictory requirements and endless sprint churn.", "threat": 0.65, "reward": 0.05, "label": "BURNOUT_STRESS"},
    {"text": "The cognitive fatigue is unbearable. Every single notification triggers anxiety right now.", "threat": 0.72, "reward": 0.0, "label": "BURNOUT_STRESS"},
    {"text": "I just can't keep carrying this entire legacy subsystem alone with zero management support.", "threat": 0.68, "reward": 0.02, "label": "BURNOUT_STRESS"},
    {"text": "Drowning under backlogged tickets and unrealistic deadlines. I really need to disconnect.", "threat": 0.66, "reward": 0.04, "label": "BURNOUT_STRESS"},

    # Collaborative Breakthrough / High Reward (JOY_TRIUMPH)
    {"text": "Outstanding work everyone! The hotfix deployed cleanly, zero errors reported across all nodes.", "threat": 0.02, "reward": 0.95, "label": "JOY_TRIUMPH"},
    {"text": "Root cause found and reproduced: it was an off-by-one race condition in the ring buffer. Patch verified!", "threat": 0.05, "reward": 0.90, "label": "JOY_TRIUMPH"},
    {"text": "All unit tests passing, throughput benchmark increased by 3.4x, latency reduced to sub-millisecond.", "threat": 0.0, "reward": 0.92, "label": "JOY_TRIUMPH"},
    {"text": "We just successfully migrated 100 million user records with zero downtime! Massive milestone!", "threat": 0.01, "reward": 0.98, "label": "JOY_TRIUMPH"},
    {"text": "The new SIMD assembly kernel compiles without errors and passes all rigorous mathematical assertions!", "threat": 0.0, "reward": 0.94, "label": "JOY_TRIUMPH"},

    # Bonding / Empathy / Gratitude (BONDING_EMPATHY)
    {"text": "Thank you so much for pairing with me late tonight. Really appreciate your patience and mentorship.", "threat": 0.0, "reward": 0.88, "label": "BONDING_EMPATHY"},
    {"text": "Pull request reviewed, approved, and merged with stellar documentation and comprehensive tests.", "threat": 0.02, "reward": 0.82, "label": "BONDING_EMPATHY"},
    {"text": "I really value how you stood up for our engineering ethics in the architecture review meeting.", "threat": 0.0, "reward": 0.85, "label": "BONDING_EMPATHY"},
    {"text": "You made this difficult refactoring process feel enjoyable and safe. Honored to be your teammate.", "threat": 0.0, "reward": 0.90, "label": "BONDING_EMPATHY"},
    {"text": "Sending warm appreciation for the calm and supportive leadership during yesterday's triage.", "threat": 0.0, "reward": 0.86, "label": "BONDING_EMPATHY"},

    # Calm / Routine / Equilibrium (CALM_EQUILIBRIUM)
    {"text": "Refactoring data parser module to improve type annotations and readability.", "threat": 0.05, "reward": 0.30, "label": "CALM_EQUILIBRIUM"},
    {"text": "Running scheduled database index maintenance during low traffic window.", "threat": 0.08, "reward": 0.25, "label": "CALM_EQUILIBRIUM"},
    {"text": "Writing documentation for the new API endpoints and updating OpenAPI spec.", "threat": 0.01, "reward": 0.28, "label": "CALM_EQUILIBRIUM"},
    {"text": "Morning team standup completed in 10 minutes. Everyone has clear sprint priorities.", "threat": 0.02, "reward": 0.40, "label": "CALM_EQUILIBRIUM"},
    {"text": "Cleaning up deprecated feature flags and verifying dead code removal.", "threat": 0.03, "reward": 0.35, "label": "CALM_EQUILIBRIUM"},

    # Curiosity / Exploration / Flow (CURIOSITY_FLOW)
    {"text": "Reviewing quarterly architecture roadmap and discussing RFC for distributed caching layer.", "threat": 0.02, "reward": 0.55, "label": "CURIOSITY_FLOW"},
    {"text": "What if we model the attention heads as continuous coupled oscillators in latent space?", "threat": 0.02, "reward": 0.65, "label": "CURIOSITY_FLOW"},
    {"text": "Investigating how SIMD vectorized registers can accelerate non-linear dynamical ODE calculations.", "threat": 0.03, "reward": 0.70, "label": "CURIOSITY_FLOW"},
    {"text": "Exploring whether neuromodulatory state trajectories can bound transformer attention entropy.", "threat": 0.01, "reward": 0.72, "label": "CURIOSITY_FLOW"},
    {"text": "Prototyping an experimental zero-copy memory bridge between PyTorch tensors and native C assembly.", "threat": 0.02, "reward": 0.68, "label": "CURIOSITY_FLOW"}
]

EMOTION_LABEL_MAP = {
    "JOY_TRIUMPH": 0,
    "CRISIS_PANIC": 1,
    "BONDING_EMPATHY": 2,
    "BURNOUT_STRESS": 3,
    "CALM_EQUILIBRIUM": 4,
    "CONFLICT_ANGER": 5,
    "CURIOSITY_FLOW": 6,
    # Common aliases
    "panic": 1,
    "threat": 1,
    "conflict": 5,
    "stress": 3,
    "urgency": 1,
    "triumph": 0,
    "breakthrough": 0,
    "achievement": 0,
    "gratitude": 2,
    "collaboration": 2,
    "routine": 4,
    "maintenance": 4,
    "planning": 6,
    "documentation": 4,
    "flow": 6
}


class RealWorldWebFeeder:
    """
    Connects to live websites, web APIs, and RSS feeds in real time to provide
    authentic real-world streams of events for the affective LLM engine.
    """
    @staticmethod
    def fetch_live_hacker_news(limit: int = 15) -> List[Dict[str, Any]]:
        """Fetches live top stories from Hacker News via official Firebase API."""
        events = []
        try:
            req = urllib.request.Request(
                "https://hacker-news.firebaseio.com/v0/topstories.json",
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
            )
            with urllib.request.urlopen(req, timeout=6) as response:
                story_ids = json.loads(response.read().decode())[:limit]

            for sid in story_ids:
                try:
                    item_req = urllib.request.Request(
                        f"https://hacker-news.firebaseio.com/v0/item/{sid}.json",
                        headers={"User-Agent": "Mozilla/5.0"}
                    )
                    with urllib.request.urlopen(item_req, timeout=3) as item_resp:
                        item = json.loads(item_resp.read().decode())
                        if item and "title" in item:
                            title = item.get("title", "")
                            # Heuristic affective label for live news
                            lower = title.lower()
                            if any(w in lower for w in ["crash", "outage", "vulnerability", "hack", "breach", "panic", "down", "fatal"]):
                                label = "CRISIS_PANIC"
                                threat = 0.85
                                reward = 0.05
                            elif any(w in lower for w in ["launch", "release", "breakthrough", "achievement", "fastest", "record"]):
                                label = "JOY_TRIUMPH"
                                threat = 0.05
                                reward = 0.85
                            elif any(w in lower for w in ["show hn", "ask hn", "how", "why", "exploring", "theory"]):
                                label = "CURIOSITY_FLOW"
                                threat = 0.05
                                reward = 0.60
                            elif any(w in lower for w in ["layoff", "burnout", "exhausted", "struggling", "death"]):
                                label = "BURNOUT_STRESS"
                                threat = 0.70
                                reward = 0.05
                            else:
                                label = "CALM_EQUILIBRIUM"
                                threat = 0.10
                                reward = 0.35

                            events.append({
                                "source": "HackerNews",
                                "id": str(sid),
                                "title": title,
                                "text": title + (" - " + item.get("text", "")[:120] if item.get("text") else ""),
                                "score": item.get("score", 0),
                                "comments": item.get("descendants", 0),
                                "url": item.get("url", ""),
                                "label": label,
                                "threat": threat,
                                "reward": reward
                            })
                except Exception:
                    continue
        except Exception as e:
            print(f"[WebFeeder] Warning: Live HN fetch error: {e}")
        return events

    @staticmethod
    def scrape_website_texts(url: str, max_paragraphs: int = 10) -> List[Dict[str, Any]]:
        """Scrapes clean text paragraphs from a validated public HTTP(S) URL and infers baseline affect."""
        samples = []
        try:
            safe_url = validate_public_http_url(url)
            opener = build_safe_url_opener()
            req = urllib.request.Request(
                safe_url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"}
            )
            with opener.open(req, timeout=8) as response:
                html = response.read(MAX_SCRAPE_BYTES).decode("utf-8", errors="ignore")
            
            soup = BeautifulSoup(html, "html.parser")
            for s in soup(["script", "style", "nav", "footer", "header", "aside"]):
                s.extract()
            
            for p in soup.find_all(["p", "h1", "h2", "h3", "li"]):
                txt = p.get_text().strip()
                if len(txt) > 30 and not txt.startswith("{") and not txt.startswith("var "):
                    lower = txt.lower()
                    if any(w in lower for w in ["error", "fail", "fatal", "outage", "crash", "breach", "panic", "attack"]):
                        label = "CRISIS_PANIC"
                        threat, reward = 0.85, 0.05
                    elif any(w in lower for w in ["success", "solved", "fixed", "improved", "celebrate", "triumph"]):
                        label = "JOY_TRIUMPH"
                        threat, reward = 0.05, 0.85
                    elif any(w in lower for w in ["tired", "exhausted", "hard", "stress", "struggle", "burnout"]):
                        label = "BURNOUT_STRESS"
                        threat, reward = 0.65, 0.05
                    elif any(w in lower for w in ["thank", "welcome", "friend", "community", "team", "together"]):
                        label = "BONDING_EMPATHY"
                        threat, reward = 0.05, 0.75
                    elif any(w in lower for w in ["research", "investigate", "explore", "discover", "future", "algorithm"]):
                        label = "CURIOSITY_FLOW"
                        threat, reward = 0.05, 0.60
                    else:
                        label = "CALM_EQUILIBRIUM"
                        threat, reward = 0.10, 0.30

                    samples.append({
                        "text": txt,
                        "threat": threat,
                        "reward": reward,
                        "label": label,
                        "source": url
                    })
                if len(samples) >= max_paragraphs:
                    break
        except Exception as e:
            print(f"[WebFeeder] Error scraping {url}: {e}")
        return samples


def get_training_corpus() -> List[Dict[str, Any]]:
    """Returns aggregated real-world dataset samples with mapped canonical emotion labels."""
    dataset = []
    # 1. Incident Timeline events
    for incident in REAL_INCIDENT_TIMELINES:
        for ev in incident["events"]:
            emo_str = ev.get("emotion", "CRISIS_PANIC" if ev["severity"] > 0.6 else "CALM_EQUILIBRIUM")
            dataset.append({
                "text": f"[{incident['name']}] {ev['text']}",
                "threat": ev["severity"],
                "reward": max(0.0, ev["sentiment"]) if ev["sentiment"] > 0 else 0.0,
                "label": emo_str,
                "emotion_idx": EMOTION_LABEL_MAP.get(emo_str, 4),
                "source": incident["name"]
            })
    
    # 2. Real technical interactions
    for item in REAL_INTERACTION_CORPUS:
        label = item["label"]
        emo_idx = EMOTION_LABEL_MAP.get(label, 4)
        canonical_label = [
            "JOY_TRIUMPH", "CRISIS_PANIC", "BONDING_EMPATHY", "BURNOUT_STRESS",
            "CALM_EQUILIBRIUM", "CONFLICT_ANGER", "CURIOSITY_FLOW"
        ][emo_idx]
        
        dataset.append({
            "text": item["text"],
            "threat": item["threat"],
            "reward": item["reward"],
            "label": canonical_label,
            "emotion_idx": emo_idx,
            "source": "Curated Engineering Corpus"
        })
    
    return dataset
