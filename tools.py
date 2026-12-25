"""
tools.py — The hands of the agent.

Every function here is one thing the agent can DO in the real world.
The agent (agent.py) never touches the internet or the disk directly;
it asks these tools, and the tools answer with plain text.

Safety rules built in:
- Files can only be written/read inside the agent_output folder.
- No shell commands, no deletes, nothing outside this folder.
- Every web request has a timeout, so the agent can never hang forever.

Only Python's standard library is used. Nothing to install.
"""

import ast
import html
import os
import re
import urllib.parse
import urllib.request
from datetime import datetime
from zoneinfo import ZoneInfo

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "agent_output")

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)


def _ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def _safe_path(name):
    """Turn a file name from the agent into a safe path inside agent_output."""
    _ensure_output_dir()
    name = os.path.basename(str(name)).strip()
    if not name:
        name = "output.txt"
    if "." not in name:
        name += ".md"
    return os.path.join(OUTPUT_DIR, name)


def _http_get(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        charset = resp.headers.get_content_charset() or "utf-8"
    return raw.decode(charset, errors="replace")


def _strip_html(page):
    """Very small HTML-to-text: drop scripts/styles/tags, keep the words."""
    page = re.sub(r"(?is)<(script|style|noscript).*?>.*?</\1>", " ", page)
    page = re.sub(r"(?s)<[^>]+>", " ", page)
    page = html.unescape(page)
    page = re.sub(r"[ \t]+", " ", page)
    page = re.sub(r"\n\s*\n+", "\n\n", page)
    return page.strip()


# ---------------------------------------------------------------- tools ---

def _bing_unwrap(href):
    """Bing wraps result URLs; the real one is base64 inside the 'u' param."""
    try:
        parsed = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
        u = parsed.get("u", [""])[0]
        if u.startswith("a1"):
            import base64

            padded = u[2:] + "=" * (-len(u[2:]) % 4)
            return base64.urlsafe_b64decode(padded).decode("utf-8", errors="replace")
    except Exception:
        pass
    return href


def _search_bing(query, max_results):
    url = "https://www.bing.com/search?q=" + urllib.parse.quote_plus(str(query))
    page = _http_get(url)
    results = []
    for block in page.split('class="b_algo"')[1:]:
        m = re.search(r'<h2[^>]*><a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', block, flags=re.S)
        if not m:
            continue
        s = re.search(r"<p[^>]*>(.*?)</p>", block, flags=re.S)
        results.append(
            {
                "title": _strip_html(m.group(2)),
                "url": _bing_unwrap(m.group(1)),
                "snippet": _strip_html(s.group(1)) if s else "",
            }
        )
        if len(results) >= int(max_results):
            break
    return results


def _search_duckduckgo(query, max_results):
    url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote_plus(str(query))
    page = _http_get(url)
    results = []
    blocks = re.findall(
        r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?'
        r'class="result__snippet"[^>]*>(.*?)</a>',
        page, flags=re.S,
    )
    for href, title, snippet in blocks[: int(max_results)]:
        parsed = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
        real_url = parsed.get("uddg", [href])[0]
        results.append(
            {"title": _strip_html(title), "url": real_url, "snippet": _strip_html(snippet)}
        )
    return results


def web_search(query, max_results=5):
    """Search the web (free, no API key). Bing first, DuckDuckGo as backup."""
    results = []
    for engine in (_search_bing, _search_duckduckgo):
        try:
            results = engine(query, max_results)
        except Exception:
            results = []
        if results:
            break
    if not results:
        return "Search returned no results. Try different words."
    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"{i}. {r['title']}\n   {r['url']}\n   {r['snippet']}")
    return "\n".join(lines)


def fetch_page(url, max_chars=6000):
    """Open a web page and return its readable text."""
    try:
        page = _http_get(str(url))
    except Exception as e:
        return f"Could not open the page: {e}"
    text = _strip_html(page)
    if len(text) > int(max_chars):
        text = text[: int(max_chars)] + "\n...[page cut short]"
    return text or "The page had no readable text."


def write_file(name, content):
    """Write text into a file inside agent_output. Returns the saved path."""
    path = _safe_path(name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(str(content))
    return f"Saved: {path} ({len(str(content))} characters)"


def read_file(name):
    """Read a file the agent saved earlier in agent_output."""
    path = _safe_path(name)
    if not os.path.exists(path):
        return f"No such file in agent_output: {name}"
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def list_files():
    """List what is currently inside agent_output."""
    _ensure_output_dir()
    names = sorted(os.listdir(OUTPUT_DIR))
    return "\n".join(names) if names else "agent_output is empty."


def calculator(expression):
    """Safe maths: only numbers and + - * / ( ) . % are allowed."""
    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Num, ast.Constant,
               ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
               ast.Pow, ast.USub, ast.UAdd, ast.Load)
    try:
        tree = ast.parse(str(expression), mode="eval")
        for node in ast.walk(tree):
            if not isinstance(node, allowed):
                return "That expression is not allowed."
        return str(eval(compile(tree, "<calc>", "eval"), {"__builtins__": {}}))
    except Exception as e:
        return f"Could not calculate: {e}"


def current_datetime():
    """Current date and time in Pakistan (Asia/Karachi)."""
    now = datetime.now(ZoneInfo("Asia/Karachi"))
    return now.strftime("%A, %d %B %Y, %I:%M %p (Pakistan time)")


# Registry: name -> (function, description for the brain)
TOOLS = {
    "web_search": (
        web_search,
        "Search the web. Args: query (string), max_results (number, optional).",
    ),
    "fetch_page": (
        fetch_page,
        "Open a URL and read its text. Args: url (string).",
    ),
    "write_file": (
        write_file,
        "Save text into a file in the agent_output folder. "
        "Args: name (string), content (string).",
    ),
    "read_file": (
        read_file,
        "Read a file from the agent_output folder. Args: name (string).",
    ),
    "list_files": (
        list_files,
        "List files in the agent_output folder. No args.",
    ),
    "calculator": (
        calculator,
        "Do exact maths. Args: expression (string), e.g. '1250 * 0.16'.",
    ),
    "current_datetime": (
        current_datetime,
        "Get the current date and time in Pakistan. No args.",
    ),
}


def run_tool(name, args):
    """Run one tool by name with a dict of args. Always returns text."""
    if name not in TOOLS:
        return f"Unknown tool: {name}. Available: {', '.join(TOOLS)}"
    func, _ = TOOLS[name]
    try:
        return str(func(**(args or {})))
    except TypeError as e:
        return f"Wrong arguments for {name}: {e}"
    except Exception as e:
        return f"Tool {name} failed: {e}"
