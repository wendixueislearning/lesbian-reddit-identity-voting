"""Regex patterns and reviewed exact matches from the final flair notebook."""

import re

TRANS_NB = re.compile(
    r"trans|"
    r"(?<!\w)(?:"
    r"enbylesbian|enbylesby|lesbienby|lesboys?|"
    r"mtf|hrt|ftm|ftx|mtx|m2f|f2m|m2x|f2x|tfem(?:me)?|tmasc|t[- ]?girl|"
    r"nb|nblw|n\.b\.?|non[- ]?binary|enby|enboy|"
    r"gender[- ]?(?:queer|fluid|flux|void)|"
    r"agender(?:ian)?|bigender|pangender|neutrois|"
    r"demi[- ]?(?:gender|girl|gorl|boy|woman|man)|"
    r"xenogender|girlflux|boyflux|fluidflux|paragender|neoboy|"
    r"maverique|androgyne|aporagender|"
    r"acepanenby|aroacedemiboy|enbynonsense|genddeerrqueerrr|"
    r"she\s*/\s*her|he\s*/\s*him"
    r")(?!\w)|"
    r"(?:🏳\ufe0f?\u200d)?⚧\ufe0f?"
)

LESBIAN_CULTURE = re.compile(
    r"lesbian|dyke|"
    r"(?<!\w)(?:"
    r"transbian|trans[- ]?dykes?|pantransdyke|transdyke2thextreme|"
    r"enbylesby|lesbienby|lesboys?|"
    r"lesbi+a+n+s?|lesbos?|le[sz][- ]?beans?|lesby|"
    r"lesbienne|lesbiana|lesbica|dykes?|dykey|"
    r"(?:soft[- ]?|stone[- ]?)?butchy?|"
    r"(?:hard[- ]?|stone[- ]?|high[- ]?)?femme|"
    r"futch|studs?|stems?|bulldaggers?|(?:bull|diesel)[- ]?dykes?|"
    r"(?:demi[- ]?)?sapphic|sapphoromantic|wlw|wuh[- ]luh[- ]wuh|"
    r"women[- ]loving[- ]women|girl[- ]?kissers?|"
    r"lavender[- ]menace|sappho|sapph fragments|sapphisticated|sappholopod|"
    r"lesbain|lesbiab|lesbiam|lebisan|less[- ](?:bien|bean)|lesbe+ian|"
    r"lesbihonest|nerdbians?|charmsbian|lesbiace|"
    r"lesbrarian|troglodyke|lumberdyke|cyberdyke|"
    r"dykea?saurus|dyketastic|"
    r"lezbeeun|lesbleb|lesbient|acebian|ledollabean"
    r")(?!\w)"
)

BI_PAN_ACE_TERMS = (
    "bi+",
    "bi",
    "bisexual",
    "bisexy",
    "polypan",
    "pan",
    "ace",
    "acebian",
    "demisexual",
    "asexual",
)

BI_PAN_ACE = re.compile(
    r"(?<!\w)(?:"
    + "|".join(re.escape(term) for term in BI_PAN_ACE_TERMS)
    + r")(?!\w)"
)

GAY_QUEER = re.compile(
    r"gay|ga{2,}y|"
    r"(?<!gender)(?<!gender )(?<!gender-)queer|"
    r"(?<!\w)(?:homo|homoromantic)(?!\w)|"
    r"🏳\ufe0f?\u200d🌈|🌈"
)

MANUAL_CORRECTIONS = {
    "lesbian_culture": [
        "les-beinmyroom",
        "le dollar bean",
        "tomboyish lesbanese",
        "theatretechlesbo",
        "lesbiawesome",
        "bronze star lesbia",
        "lesbiotch",
        "is a les-being",
        "sad lesbiasian",
        "𝓵𝓮𝓼𝓫𝓲𝓪𝓷 𝓼𝓾𝓹𝓮𝓻𝓿𝓲𝓵𝓵𝓲𝓪𝓷",
        "chapsticklezzy",
        "chapsticklez",
        "les-bee-an",
        "enbiesbian",
        "enbybian",
    ],
    "gay_queer": [
        "homosexual female lol",
        "helplessly homosexual",
        "exclusively homosexual",
        "humongous homosexual",
        "homosexual",
        "a homosexual",
        "\"i'm a homosexual!\"",
        "certified homosexual",
        "homosexual woman",
        "panromantic homosexual",
        "queeeeeeer",
        "queeeerrrr! get ya queeeeeer here!",
        "g a y",
        "~ ｒ ｅ ｔ ｒ ｏ ｇ ａ ｙ ~",
        "ｒ ｅ ｔ ｒ ｏ ｇ ａ ｙ",
        "tran biromantic homosexual",
    ],
    "bi_pan_ace": [
        "oriented aroace",
        "aroace",
        "aroace but appreciative of the fellow w o m e n",
        "♤aroace♤ (just visiting this sub. some girls are pretty though)",
        "greysexual",
        "demigraysexual - i need a gf",
        "actualbisexual",
        "one of those darn greedy bisexuals",
        "panromantic, questioning grey-pansexual",
    ],
    "trans_nb": [
        "non-binarian",
        "genderqueerdo",
        "enbiesbian",
        "enbybian",
    ],
    "question": [
        "questioning",
        "questioning...still",
        "(questioning)^2",
        "questioning girl",
        "questioning gender though..",
        "panromantic, questioning grey-pansexual",
        "questioning but i really like girls 😩🧡",
        "questioning ig",
    ],
}
