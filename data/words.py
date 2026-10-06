SUBJECTS: list[tuple[str, str]] = [
    ("key", "keys"), ("book", "books"), ("door", "doors"), ("letter", "letters"),
    ("bottle", "bottles"), ("chair", "chairs"), ("window", "windows"), ("car", "cars"),
    ("picture", "pictures"), ("report", "reports"), ("file", "files"), ("painting", "paintings"),
    ("map", "maps"), ("ticket", "tickets"), ("cup", "cups"), ("lamp", "lamps"),
    ("bag", "bags"), ("coat", "coats"), ("author", "authors"), ("teacher", "teachers"),
    ("doctor", "doctors"), ("student", "students"), ("manager", "managers"), ("pilot", "pilots"),
    ("farmer", "farmers"), ("singer", "singers"), ("lawyer", "lawyers"), ("officer", "officers"),
    ("child", "children"), ("man", "men"), ("woman", "women"), ("box", "boxes"),
]

# Nouns inside the PP. Disjoint from SUBJECTS so "the key to the keys" never occurs.
PP_NOUNS: list[tuple[str, str]] = [
    ("cabinet", "cabinets"), ("office", "offices"), ("house", "houses"), ("room", "rooms"),
    ("building", "buildings"), ("garden", "gardens"), ("school", "schools"),
    ("company", "companies"), ("city", "cities"), ("village", "villages"),
    ("museum", "museums"), ("library", "libraries"), ("store", "stores"), ("hotel", "hotels"),
    ("kitchen", "kitchens"), ("desk", "desks"), ("drawer", "drawers"), ("church", "churches"),
]

PREPOSITIONS: list[str] = ["to", "of", "near", "behind", "in", "from", "for", "beside"]

# Embedded subjects of the object relative clause. Animate, disjoint from SUBJECTS.
RC_NOUNS: list[tuple[str, str]] = [
    ("critic", "critics"), ("neighbor", "neighbors"), ("editor", "editors"), ("guard", "guards"),
    ("nurse", "nurses"), ("judge", "judges"), ("visitor", "visitors"), ("customer", "customers"),
    ("reporter", "reporters"), ("actor", "actors"), ("parent", "parents"), ("friend", "friends"),
    ("owner", "owners"), ("client", "clients"),
]

# (base, 3rd-singular) transitive verbs for the RC; the embedded verb agrees with the RC noun.
RC_VERBS: list[tuple[str, str]] = [
    ("admire", "admires"), ("like", "likes"), ("need", "needs"), ("want", "wants"),
    ("hate", "hates"), ("love", "loves"), ("mention", "mentions"), ("describe", "describes"),
    ("prefer", "prefers"), ("remember", "remembers"), ("use", "uses"), ("sell", "sells"),
    ("choose", "chooses"), ("bring", "brings"),
]

ADJECTIVES: list[str] = [
    "old", "new", "small", "large", "red", "blue", "green", "broken", "heavy", "first",
    "second", "last", "white", "black", "famous", "young", "strange", "main", "local", "other",
]

# Padding for the long-distance condition: sentence adverbs and degree words only. No nouns and
# no pronouns, since either would carry number and turn padding into an attractor.
PAD_ADVERBS: list[str] = [
    "frankly", "honestly", "clearly", "certainly", "apparently", "obviously", "evidently",
    "surely", "probably", "perhaps", "unfortunately", "fortunately", "admittedly", "presumably",
]
PAD_DEGREE: list[str] = ["quite", "rather", "very", "fairly"]
