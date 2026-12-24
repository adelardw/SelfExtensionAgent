TARGETS = {
    "offset": (
        "integer-floor-division",
        "def unit(a,b):\n import math\n return math.floor((a-1)/b)",
        "unit(2**95,2)==2**94-1",
    ),
    "labels": (
        "ascii-char",
        "def unit(a,b):\n return sum(1 for c in a if c.isdigit())",
        "unit('١3²',0)==1",
    ),
    "batch": (
        "integer-ceil-division",
        "def unit(a,b):\n import math\n return math.ceil((a+b)/b)",
        "unit(2**91+1,2)==2**90+2",
    ),
    "fields": (
        "unicode-decimal",
        "def unit(a,b):\n return [s for s in a if s.isdigit()]",
        "unit(['²','١'],0)==['١']",
    ),
}
