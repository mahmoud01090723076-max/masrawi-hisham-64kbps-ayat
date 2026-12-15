"""Quran text data (Shu'bah / KFGQPC) helpers: words, ayah map, page map."""
import json, re, bisect, unicodedata

DATA = "/downloads/pipe/hafs.json"

DIAC = re.compile("[\u064B-\u065F\u0670\u06D6-\u06ED\u08F0-\u08FF\u0640\u0653-\u0655\u06E1-\u06E9\u06DD-\u06DF]")
NORM_MAP = str.maketrans({
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه",
    "ؤ": "و", "ئ": "ي", "ء": "", "ٓ": "", "ۥ": "و", "ۦ": "ي",
})


def norm_ar(s: str) -> str:
    s = DIAC.sub("", s)
    s = s.translate(NORM_MAP)
    s = "".join(ch for ch in s if "\u0600" <= ch <= "\u06FF")
    return s.strip()


class Quran:
    def __init__(self, path=DATA):
        d = json.load(open(path))
        self.W = d["words"]
        self.A = d["ayah_starts"]
        self.P = d["page_starts"]
        self.S = d["surah_starts"]
        self.surahs = d["surahs"]
        self.nwords = len(self.W)
        self.nayahs = len(self.A)
        # ayah index at which each surah starts (0-based), plus a sentinel
        self.SA = [bisect.bisect_right(self.A, w) - 1 for w in self.S] + [self.nayahs]

    def ayah_end(self, i):
        return self.A[i + 1] if i + 1 < len(self.A) else self.nwords

    def surah_of_ayah(self, i):
        return bisect.bisect_right(self.SA, i) - 1 + 1

    def ayah_key(self, i):
        s = self.surah_of_ayah(i)
        return "%03d%03d" % (s, i - self.SA[s - 1] + 1)

    def ayah_text(self, i):
        return " ".join(self.W[self.A[i]:self.ayah_end(i)])

    def ayah_words(self, i):
        return self.W[self.A[i]:self.ayah_end(i)]

    def ayahs_of_surah(self, s):
        return list(range(self.SA[s - 1], self.SA[s]))

    def page_words(self, p):
        w0 = self.P[p - 1]
        w1 = self.P[p] if p < len(self.P) else self.nwords
        return w0, w1

    def ayahs_on_page(self, p):
        w0, w1 = self.page_words(p)
        i = bisect.bisect_right(self.A, w0) - 1
        out = []
        while i < self.nayahs and self.A[i] < w1:
            out.append(i)
            i += 1
        return out

    def pages_of_ayah(self, i):
        s, e = self.A[i], self.ayah_end(i)
        return bisect.bisect_right(self.P, s), bisect.bisect_right(self.P, e - 1)


BASM_RE = re.compile(r"^بسم|^بِسۡم")
BASM_NORM = ["بسم", "الله", "الرحمن", "الرحيم"]


def is_basmalah(norm_words, i):
    """True if the 4 normalized words starting at i are the basmalah."""
    if i + 3 >= len(norm_words):
        return False
    a, b, c, d = norm_words[i:i + 4]
    return a.startswith("بسم") and b.startswith("الله") and "رحمن" in c and "رحيم" in d
