"""
Collecteur Agent: Ingests an article from a URL.

Responsibilities:
- Fetch the page
- Extract clean article text
- Extract metadata (title, author, date)
- Detect language
- Handle errors gracefully (404, paywall, JS-rendered)
"""
import time
from typing import Dict, Any
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from newspaper import Article

from state import PipelineState, Metadata


USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)


def detect_language_simple(text: str) -> str:
    """Very rough language detection based on common stopwords."""
    text_lower = text.lower()[:2000]
    fr_words = sum(1 for w in [" le ", " la ", " les ", " et ", " est ", " une ", " des "] if w in text_lower)
    tr_words = sum(1 for w in [" ve ", " bir ", " bu ", " için ", " olan ", " ile "] if w in text_lower)
    en_words = sum(1 for w in [" the ", " and ", " is ", " of ", " to ", " in ", " a "] if w in text_lower)

    counts = {"fr": fr_words, "tr": tr_words, "en": en_words}
    return max(counts, key=counts.get)


def fetch_with_newspaper(url: str) -> Dict[str, Any]:
    """Try fetching via newspaper3k (handles most news sites well)."""
    article = Article(url)
    article.download()
    article.parse()
    return {
        "text": article.text,
        "title": article.title or "",
        "authors": article.authors or [],
        "publish_date": str(article.publish_date) if article.publish_date else None,
    }


def fetch_with_bs4(url: str) -> Dict[str, Any]:
    """Fallback: simple HTML scraping with BeautifulSoup."""
    headers = {"User-Agent": USER_AGENT}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.content, "lxml")

    # Remove non-content tags
    for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
        tag.decompose()

    title = soup.title.string if soup.title else ""

    # Try to find article body, otherwise grab all <p> tags
    article_body = soup.find("article") or soup.find("main") or soup.body
    paragraphs = article_body.find_all("p") if article_body else []
    text = "\n".join(p.get_text(strip=True) for p in paragraphs if p.get_text(strip=True))

    return {
        "text": text,
        "title": title.strip() if title else "",
        "authors": [],
        "publish_date": None,
    }


def collecteur(state: PipelineState) -> PipelineState:
    """Main Collecteur node function."""
    start = time.time()

    # Skip Collecteur if input is direct claim text (Snopes claims)
    if state.get("input_type") == "claim_text":
        claim_text = state.get("claim_text", "")
        return {
            **state,
            "article_text": claim_text,
            "metadata": Metadata(
                title="Direct claim input",
                authors=[],
                publish_date=None,
                source_domain="direct_input",
                language=detect_language_simple(claim_text),
            ),
            "timings": {**state.get("timings", {}), "collecteur": time.time() - start},
        }

    url = state.get("url", "")
    errors = list(state.get("errors", []))

    print(f"  [Collecteur] Fetching: {url}")

    fetched = None
    try:
        fetched = fetch_with_newspaper(url)
        if not fetched["text"] or len(fetched["text"]) < 100:
            raise ValueError("newspaper3k returned too little text")
    except Exception as e:
        print(f"  [Collecteur] newspaper3k failed: {e}. Trying BS4 fallback...")
        try:
            fetched = fetch_with_bs4(url)
            if not fetched["text"] or len(fetched["text"]) < 100:
                raise ValueError("BS4 fallback also returned too little text")
        except Exception as e2:
            errors.append(f"Collecteur failed: {e2}")
            return {
                **state,
                "article_text": "",
                "errors": errors,
                "timings": {**state.get("timings", {}), "collecteur": time.time() - start},
            }

    domain = urlparse(url).netloc.replace("www.", "")
    language = detect_language_simple(fetched["text"])

    metadata = Metadata(
        title=fetched["title"],
        authors=fetched["authors"],
        publish_date=fetched["publish_date"],
        source_domain=domain,
        language=language,
    )

    print(f"  [Collecteur] OK. Title: {metadata['title'][:60]}... | Length: {len(fetched['text'])} chars | Lang: {language}")

    return {
        **state,
        "article_text": fetched["text"],
        "metadata": metadata,
        "errors": errors,
        "timings": {**state.get("timings", {}), "collecteur": time.time() - start},
    }


# Manual test runner
if __name__ == "__main__":
    test_urls = [
        "https://www.bbc.com/news/articles/cqlpvl3wx4qo",
        "https://apnews.com/article/nba-playoffs-timberwolves-536321c4c559d32c75011398db096d65",
        "https://theonion.com/pentagon-develops-tactical-zoot-suit/",
    ]

    for url in test_urls:
        print(f"\n{'='*70}")
        print(f"Testing: {url}")
        print('='*70)
        state: PipelineState = {"input_type": "url", "url": url}
        result = collecteur(state)
        if result.get("article_text"):
            print(f"  Preview: {result['article_text'][:300]}...")
        if result.get("errors"):
            print(f"  ERRORS: {result['errors']}")