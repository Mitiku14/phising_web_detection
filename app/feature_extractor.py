"""
feature_extractor.py

Takes a raw URL string and computes a fixed set of numeric features,
the same features the deployment model was trained on (see notebooks/analysis.ipynb,
step 9 -- "Final Feature Subset"). The order and exact names here MUST match
models/feature_names.pkl, or predictions will be silently wrong (scikit-learn
does not check column names -- it trusts column order).

If you change `selected_features` in the notebook, update FEATURE_ORDER below
to match exactly, and update the computation logic accordingly.
"""

import re
import requests
import tldextract
from bs4 import BeautifulSoup

# IMPORTANT: this list must exactly match the order/names saved in models/feature_names.pkl.
# After running the notebook, open feature_names.pkl (or print it) and paste the real list here.
FEATURE_ORDER = [
    "URLLength",
    "NoOfSubDomain",
    "IsHTTPS",
    "NoOfDots",
    "NoOfObfuscatedChar",
    "HasObfuscation",
    "NoOfEqual",
    "NoOfQmark",
    "NoOfDigits",
    "TLDLegitimateProb",
    "URLTitleMatchScore",
    "NoOfForm",
    "NoOfLetters",
    "NoOfSelfRef",
    "HasTitle",
]

# A short, illustrative list of generally trusted TLDs used only as a simple heuristic
# for TLDLegitimateProb when we cannot look up a real probability table.
# This is intentionally simple -- replace with a more rigorous score if your notebook
# computed TLDLegitimateProb differently.
COMMON_LEGITIMATE_TLDS = {"com", "org", "net", "edu", "gov", "io", "co"}


def _safe_default_features():
    """Returns a dict of safe, neutral default values for every expected feature.
    Used when the live HTTP request fails, so the app can still attempt a
    URL-only-based prediction rather than crashing.
    """
    return {name: 0 for name in FEATURE_ORDER}


def extract_features(url: str) -> dict:
    """
    Computes the deployment feature set for a single URL.

    Returns a dict with keys exactly matching FEATURE_ORDER (and therefore
    models/feature_names.pkl). If the page could not be fetched, the dict
    will also contain an "error" key with a human-readable message, and the
    HTML-dependent features will be filled with safe defaults (URL-only
    features are still computed normally).
    """
    features = {}

    # ---- Part 1: URL-string-only features (no network call needed) ----
    url = url.strip()
    extracted = tldextract.extract(url)

    features["URLLength"] = len(url)
    features["NoOfSubDomain"] = len(extracted.subdomain.split(".")) if extracted.subdomain else 0
    features["IsHTTPS"] = 1 if url.lower().startswith("https://") else 0
    features["NoOfDots"] = url.count(".")
    features["NoOfEqual"] = url.count("=")
    features["NoOfQmark"] = url.count("?")
    features["NoOfDigits"] = sum(c.isdigit() for c in url)

    # Obfuscation heuristics: percent-encoded characters, unusual symbols
    obfuscated_chars = re.findall(r"%[0-9A-Fa-f]{2}", url)
    features["NoOfObfuscatedChar"] = len(obfuscated_chars)
    features["HasObfuscation"] = 1 if len(obfuscated_chars) > 0 else 0

    # TLD legitimacy heuristic (simple membership check -- see note above)
    tld = extracted.suffix.lower() if extracted.suffix else ""
    features["TLDLegitimateProb"] = 1.0 if tld in COMMON_LEGITIMATE_TLDS else 0.3

    # Letter count in the URL
    features["NoOfLetters"] = sum(c.isalpha() for c in url)

    # ---- Part 2: HTML-dependent features (require one HTTP GET request) ----
    try:
        response = requests.get(url, timeout=5, headers={"User-Agent": "Mozilla/5.0"})
        html = response.text
        soup = BeautifulSoup(html, "html.parser")

        # Title match: does the domain name appear in the page title?
        title_tag = soup.find("title")
        if title_tag and title_tag.text.strip():
            features["HasTitle"] = 1
            title_text = title_tag.text.lower()
            domain_name = extracted.domain.lower()
            features["URLTitleMatchScore"] = 1.0 if domain_name in title_text else 0.0
        else:
            features["HasTitle"] = 0
            features["URLTitleMatchScore"] = 0.0

        # Number of forms on the page (phishing pages often have login/credential forms)
        features["NoOfForm"] = len(soup.find_all("form"))

        # Number of self-referencing links (links pointing back to the same domain)
        domain_full = f"{extracted.domain}.{extracted.suffix}"
        links = soup.find_all("a", href=True)
        self_ref_count = sum(1 for link in links if domain_full in link["href"])
        features["NoOfSelfRef"] = self_ref_count

    except requests.exceptions.RequestException as e:
        # Site unreachable, timed out, SSL error, etc.
        # Fill HTML-dependent features with safe defaults; keep URL-only features as computed above.
        html_dependent = ["HasTitle", "URLTitleMatchScore", "NoOfForm", "NoOfSelfRef"]
        for key in html_dependent:
            features[key] = 0
        features["error"] = f"Could not reach the website: {str(e)}"

    # Ensure every expected feature key exists, even if something above was skipped
    for name in FEATURE_ORDER:
        if name not in features:
            features[name] = 0

    # Return features in the exact order expected by the model, plus "error" if present
    ordered_result = {name: features[name] for name in FEATURE_ORDER}
    if "error" in features:
        ordered_result["error"] = features["error"]

    return ordered_result
