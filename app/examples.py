"""The claims on the check page, one list per input tab.

`expected` is the verdict this button is meant to land on. The page
does not show it. The cache fill compares the pipeline's verdict with
this label and does not change a rule when they differ.

`thread_id` is the stored run the button replays. The assess prompt
includes the day the claim was checked, so the same cached pages hash
to a new key after midnight and a cache-only re-run withholds the
verdict. Replaying this thread shows the run that already landed on
`expected`. A claim typed into the box still goes through the pipeline.

A photo's `input` is the caption. The file named by `image` lives under
data/examples/photos/, which is gitignored with the rest of data/.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHOTO_DIR = ROOT / "data" / "examples" / "photos"

# The forward as Telugu Post quoted it (article 0bf98ba15ad9). The
# wording is the whole message, not a shortened sentence, because a
# shorter text is a different claim.
_XBB = (
    "Singapore News! Everyone is advised to wear a mask because the new "
    "COVID-Omicron XBB variant of the coronavirus is different, deadly and "
    "not easy to detect properly:- Symptoms of the new virus COVID-Omicron "
    "XBB are as follows:- 1. No cough. 2. No fever. There will just be a "
    "lot :- 3. Joint pain. 4. Headache. 5. Neck pain. 6. Upper back pain. "
    "7. Pneumonia. 8. Generally no appetite. Of course, COVID-Omicron XBB "
    "is 5 times more virulent and has a higher death rate than the Delta "
    "variant. The condition takes a shorter time to reach extreme severity, "
    "sometimes without obvious symptoms. Let's be more careful! This type of "
    'virus does not reside in the nasopharyngeal area and directly affects '
    'the lungs, namely the "window", in a relatively short time. Several '
    "patients diagnosed with Covid Omicron XBB were finally classified as "
    "having no fever, no pain, but X-ray results showed mild chest "
    "pneumonia. Nasal swab tests frequently provide negative results for "
    "COVID-Omicron XBB, and cases of nasopharyngeal tests providing false "
    "negative results are increasing. This means that the virus can spread "
    "in the community and directly infect the lungs, causing viral pneumonia "
    "which can cause acute respiratory stress. This explains why "
    "Covid-Omicron XBB is very contagious, very virulent and deadly. Please "
    "note, avoid crowded places, keep a distance of 1.5 m even in open "
    "spaces, wear a two-layer mask, use a suitable mask, and wash your hands "
    "frequently if everyone is asymptomatic (not coughing or sneezing). "
    'Covid Omicron "WAVE" is more deadly than the first wave of Covid-19. '
    "So we have to be very careful and take all kinds of coronavirus "
    "precautions. Also maintain vigilant communication with your friends "
    "and family. Don't keep this information to yourself, share it with as "
    "many other relatives and friends as possible, especially your own "
    "family and friends."
)

TEXT = (
    {
        "title": "Nirmala investment",
        "input": (
            "Finance Minister Nirmala Sitharaman introduced a lucrative "
            "investment platform where an outlay of 21,000 rupees generates "
            "5.5 lakh rupees in a week."
        ),
        "expected": "False",
        "thread_id": "93662c072f664e9fa7bca1226bff13e5",
    },
    {
        "title": "WhatsApp blue ticks",
        "input": (
            "On WhatsApp, three blue ticks indicate that the message was "
            "read by the government, and other ticks indicate government "
            "surveillance and legal action."
        ),
        "expected": "False",
        "thread_id": "685cd66d485c470a9ebe9f3c9ea520df",
    },
    {
        "title": "XBB mask advisory",
        "input": _XBB,
        "expected": "False",
        "thread_id": "11d1cac16c7a41278b4ccb588c6b39c3",
    },
    {
        "title": "Singapore COVID aspirin",
        "input": (
            "The Singapore Government discovered that COVID-19 is caused by "
            "bacteria and treated patients using aspirin and paracetamol."
        ),
        "expected": "False",
        "thread_id": "79e04dac8e3c41fca9cc36ecaf417f8f",
    },
    {
        "title": "RBI established 1935",
        "input": "The Reserve Bank of India was established in 1935.",
        "expected": "True",
        "thread_id": "b1a25646b27d4853b862b43fddb227cd",
    },
)

LINK = (
    {
        "title": "Chandrayaan-3",
        "input": "https://www.isro.gov.in/Chandrayaan3.html",
        "expected": "True",
        "thread_id": "d931fb1351d94856a5a37e5dffb9b958",
    },
)

PHOTO = (
    {
        "title": "Assam floods",
        "input": (
            "Photo shows a man with two children in neck-deep water during "
            "the recent Assam floods."
        ),
        "image": "assam.jpg",
        "expected": "Misleading",
        "thread_id": "2060beac05b34a6c962f4735674a84d9",
    },
    {
        "title": "Punjab floods raft",
        "input": (
            "Photo shows a man wading through floodwaters while pulling a "
            "makeshift raft during recent floods in Punjab."
        ),
        "image": "punjab_raft.jpg",
        "expected": "Misleading",
        "thread_id": "dd6531da6aca4d67a5462eea05610a01",
    },
    {
        "title": "Cyclone Ditwah bridge",
        "input": "Image shows a bridge submerged by Cyclone Ditwah in Sri Lanka.",
        "image": "ditwah_bridge.jpg",
        "expected": "Misleading",
        "thread_id": "99c2e222b4c245809b4bac378eb4c6b9",
    },
    {
        "title": "Crocodile in Patna",
        "input": (
            "Photo shows a crocodile in floodwater on a street in Patna "
            "during the recent heavy rains."
        ),
        "image": "patna_crocodile.jpg",
        "expected": "Misleading",
        "thread_id": "9418d38fd87d4cd2952f535bf958ab1d",
    },
)

# Same claim as the fourth text button. The police free-ride sentence
# was the one this replaced: its live verdict was False, not Misleading.
SPARE_TEXT = {
    "title": "Singapore COVID aspirin",
    "input": (
        "The Singapore Government discovered that COVID-19 is caused by "
        "bacteria and treated patients using aspirin and paracetamol."
    ),
    "expected": "False",
}


def photo_path(name: str) -> Path:
    """The file for one photo button. Missing files are the caller's error."""
    return PHOTO_DIR / name
